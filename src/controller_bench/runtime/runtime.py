"""Manager lifecycle for one Part II rollout, following wuji-bench MotrixRuntime."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

from ..adapters import BaseAgent, OracleAgent, S0Controller
from ..core.base_env import BaseTaskEnv
from ..core.types import ActionCmd, EpisodeSpec, FullSimState
from ..tasks import BaseTask, get_task, list_tasks
from .base import CapabilityManager
from .evaluation import EvaluationManager
from .managers import (
    DescManager,
    ObservationManager,
    PlanManager,
    RobotManager,
    SceneManager,
)


class TaskRuntime:
    """Own the scene and managers. The caller owns the reusable S0 controller."""

    def __init__(self, env: BaseTaskEnv) -> None:
        self.env = env
        self.scene_manager = SceneManager()
        self.description_manager = DescManager()
        self.plan_manager = PlanManager()
        self.observation_manager = ObservationManager()
        self.robot_manager = RobotManager()
        self.evaluation_manager = EvaluationManager()
        self.capability_managers: dict[str, CapabilityManager] = {}

    @contextmanager
    def session(self, episode: EpisodeSpec) -> Iterator[BaseTask]:
        """Validate before physics allocation. Always unwind resources in reverse order."""
        task_id = episode.metadata.get("task_id")
        if task_id not in list_tasks(episode.track):
            raise ValueError(f"Unknown task {task_id!r} for {episode.track.value}")
        task = get_task(task_id)
        if any(goal.skill not in task.available_skills for goal in episode.goals):
            raise ValueError(f"Undeclared oracle skill for task {task_id!r}")
        seed = episode.metadata.get("seed", 0)
        with ExitStack() as stack:
            stack.callback(self.capability_managers.clear)
            for cls in task.capabilities:
                if cls.capability_name in self.capability_managers:
                    raise ValueError(f"Duplicate capability: {cls.capability_name}")
                self.capability_managers[cls.capability_name] = cls()

            managers = (
                self.scene_manager,
                *self.capability_managers.values(),
                self.description_manager,
                self.plan_manager,
                self.observation_manager,
                self.robot_manager,
                self.evaluation_manager,
            )
            for manager in managers:
                manager.configure(episode)
            for manager in managers:
                stack.callback(manager.close)
                manager.initialize(self)
                manager.reset(seed=seed)

            task.reset(seed=seed)
            task.run_reward(self.evaluation_manager, episode, self.env.sim_dt * self.env.substeps)
            if self.evaluation_manager.success_check is None:
                raise ValueError(f"{task_id} did not register a success check")
            yield task

    def step(self, task: BaseTask, state: FullSimState, action: ActionCmd) -> FullSimState:
        """Apply one control command and evaluate the resulting physics sample exactly once."""
        state = self.robot_manager.apply_action(action, state)
        signals = task.extract_signals(state, self.env)
        for manager in self.capability_managers.values():
            extra = manager.extract_signals(state)
            overlap = signals.keys() & extra.keys()
            if overlap:
                raise ValueError(f"Duplicate evaluation signals: {sorted(overlap)}")
            signals.update(extra)
        self.evaluation_manager.step(signals, time_s=state.sim_time_s)
        return state

    def run_episode(
        self,
        episode: EpisodeSpec,
        controller: S0Controller,
        *,
        agent: BaseAgent | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        budget = episode.max_episode_steps
        if max_steps is not None:
            if max_steps < 1:
                raise ValueError("max_steps must be positive")
            budget = min(budget, max_steps)

        evaluation = self.evaluation_manager
        plan = self.plan_manager
        with self.session(episode) as task:
            state = self.scene_manager.initial_state
            planner = OracleAgent(episode) if agent is None else agent
            valid = plan.plan(planner, state, task.available_skills)
            steps = 0
            action_modes: set[str] = set()
            if not valid:
                evaluation.failure_reason = "invalid_plan"
            else:
                meta = {
                    "episode_id": episode.episode_id,
                    "track": episode.track.value,
                    "skill": plan.goal.skill,
                    "split": episode.split.value,
                    "robot_id": episode.scene.robot_id,
                    "num_goals": len(plan.goals),
                }
                if self.robot_manager.arm:
                    meta["action_schema"] = self.robot_manager.action_schema()
                controller.reset(meta)
                for steps in range(1, budget + 1):
                    obs = self.observation_manager.observe(state, controller)
                    action = controller.act(obs)
                    action_modes.add(
                        action.mode if action.wrist_pose_target is None else f"{action.mode}+wrist"
                    )
                    state = self.step(task, state, action)
                    if evaluation.done or not plan.advance(state):
                        break

            return {
                "episode_id": episode.episode_id,
                "track": episode.track.value,
                "task_id": task.task_id,
                "robot_id": episode.scene.robot_id,
                "action_modes": sorted(action_modes),
                "seed": episode.metadata.get("seed", 0),
                "agent": type(planner).__name__,
                "api_valid": valid,
                "steps_taken": steps,
                **evaluation.result(truncated=not evaluation.done),
            }
