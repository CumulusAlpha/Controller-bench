"""Manager lifecycle for one Part II rollout, following wuji-bench MotrixRuntime."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

from ..adapters import BaseAgent, OracleAgent, S0Controller, ToolAgent, ToolOptions
from ..adapters.agent_api import FirstPassLimit, PlanUpdate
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

    def _feedback(self, planner: BaseAgent, state: FullSimState, task: BaseTask, step: int) -> None:
        plan = self.plan_manager
        planner.record_feedback(step=step, reason="feedback_window")
        feedback = {
            "step": step,
            "active_goal_index": plan.index,
            "goal_id": plan.goal.goal_id,
            "plan_version": plan.plan_version,
            "reason": "feedback_window",
        }
        update = planner.replan(
            self.description_manager.prompt.model_copy(deep=True), state.model_copy(deep=True), feedback
        )
        if update is None:
            return
        if isinstance(update, PlanUpdate):
            if update.kind not in ("correction", "continuation"):
                raise ValueError("Invalid plan update kind")
            goals, kind = update.goals, update.kind
        else:
            goals, kind = update, "correction"
        original = plan.goals[plan.index :]
        if kind == "correction" and goals == original:
            return
        if plan.replace(goals, state, task.available_skills) and kind == "correction":
            planner.metrics.record_correction(
                reason="feedback_window",
                step=step,
                plan_version=plan.plan_version,
                original=[g.model_dump(mode="json") for g in original],
                replacement=[g.model_dump(mode="json") for g in plan.goals],
            )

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
        closed_loop: bool = False,
        feedback_interval: int | None = None,
        single_pass: bool = False,
        tool_options: ToolOptions | None = None,
    ) -> dict[str, Any]:
        """Run one episode and expose request-level Agent/S0 telemetry.

        ``single_pass`` makes the independent first-pass condition explicit and
        suppresses all replanning. ``closed_loop`` enables optional feedback
        windows every ``feedback_interval`` control steps.
        """
        budget = episode.max_episode_steps
        if max_steps is not None:
            if max_steps < 1:
                raise ValueError("max_steps must be positive")
            budget = min(budget, max_steps)
        if tool_options is not None:
            from .tool_loop import run_tool_episode

            if closed_loop or feedback_interval is not None:
                raise ValueError("Tool agents choose their own feedback times")
            if not isinstance(agent, ToolAgent):
                raise TypeError("Tool mode requires a ToolAgent")
            return run_tool_episode(self, episode, controller, agent, tool_options, budget, single_pass)
        if isinstance(agent, ToolAgent):
            raise TypeError("Specify ToolOptions for a ToolAgent")
        if closed_loop and single_pass:
            raise ValueError("closed_loop and single_pass are mutually exclusive")
        if closed_loop:
            if feedback_interval is None or feedback_interval < 1:
                raise ValueError("closed_loop requires a positive feedback_interval")
        elif feedback_interval is not None and feedback_interval < 1:
            raise ValueError("feedback_interval must be positive")

        evaluation = self.evaluation_manager
        plan = self.plan_manager
        with self.session(episode) as task:
            state = self.scene_manager.initial_state
            # Public input is available after reset and before planning.
            wall_start = time.perf_counter()
            planner = OracleAgent(episode) if agent is None else agent
            planner.reset_metrics()
            if getattr(planner, "is_oracle", False):
                planner.metrics.mark_telemetry_known()
            planner.single_pass = single_pass
            try:
                valid = plan.plan(planner, state, task.available_skills)
            except FirstPassLimit:
                valid = False
                planner.request_limit_exceeded = True
            steps = 0
            action_modes: set[str] = set()
            first_pass_request_count = planner.metrics.llm_calls
            verified = first_pass_request_count is not None
            limit_ok = first_pass_request_count == 1 and not planner.request_limit_exceeded
            if single_pass and not limit_ok:
                valid = False
                evaluation.failure_reason = (
                    "first_pass_request_limit" if verified else "unverified_request_count"
                )
            if not valid:
                if evaluation.failure_reason is None:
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
                    if evaluation.done:
                        break
                    if not plan.advance(state):
                        break
                    if (
                        closed_loop
                        and planner.supports_closed_loop
                        and steps < budget
                        and feedback_interval
                        and steps % feedback_interval == 0
                    ):
                        self._feedback(planner, state, task, steps)

            elapsed = time.perf_counter() - wall_start
            tracker = planner.metrics
            result: dict[str, Any] = {
                "episode_id": episode.episode_id,
                "track": episode.track.value,
                "task_id": task.task_id,
                "robot_id": episode.scene.robot_id,
                "action_modes": sorted(action_modes),
                "seed": episode.metadata.get("seed", 0),
                "agent": type(planner).__name__,
                "api_valid": bool(valid),
                "steps_taken": steps,
                "closed_loop": closed_loop and planner.supports_closed_loop,
                "has_stage_scoring": bool(evaluation.stages),
                "single_pass": single_pass,
                "first_pass_eligible": bool(single_pass and verified),
                "first_pass_request_count": first_pass_request_count,
                "first_pass_request_limit_ok": limit_ok if single_pass and verified else None,
                "end_to_end_time_s": elapsed,
                **evaluation.result(truncated=not evaluation.done),
            }
            metric = tracker.as_dict(success=result.get("success"), score=result.get("score_0_100"))
            result["agent_metrics"] = metric
            result.update(
                {
                    "total_tokens": metric["total_tokens"],
                    "llm_calls": metric["llm_calls"],
                    "correction_count": metric["correction_count"],
                    "llm_inference_time_s": metric["inference_time_s"],
                    "task_completion_time_s": elapsed if result.get("success") is True else None,
                }
            )
            if single_pass:
                result["first_pass_success"] = result["success"] if verified else None
            return result
