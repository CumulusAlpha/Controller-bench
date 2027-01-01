"""Adapters between task definitions, agents, frozen S0 and BaseTaskEnv."""

from __future__ import annotations

from math import isfinite
from pathlib import Path

from ..adapters import BaseAgent, S0Controller, filter_observation_for_manifest
from ..core.registry import GLOBAL_REGISTRY
from ..core.taxonomy import TrackId
from ..core.types import (
    EpisodeSpec,
    FullSimState,
    GoalSpec,
    ObsPacket,
    PromptContext,
)
from ..tasks.base import valid_pose
from .base import BaseManager
from .robot import RobotManager

__all__ = ["DescManager", "ObservationManager", "PlanManager", "RobotManager", "SceneManager"]


def valid_goal(goal: GoalSpec, episode: EpisodeSpec, *, final: bool) -> bool:
    # Only the last command of a functional task may use a hand-only target.
    if not isinstance(goal, GoalSpec):
        return False
    if goal.target_object_pose is None:
        if not final or episode.track == TrackId.TRACK4_LANGUAGE_ATOMIC:
            return False
        if goal.target_hand_pose is None and not goal.target_robot_qpos:
            return False
    elif not valid_pose(goal.target_object_pose):
        return False
    return (
        bool(goal.goal_id.strip())
        and goal.target_object_id in {obj.name for obj in episode.scene.objects}
        and (goal.target_hand_pose is None or valid_pose(goal.target_hand_pose))
        and all(map(isfinite, goal.target_robot_qpos or []))
        and isfinite(goal.pos_tol_m)
        and goal.pos_tol_m >= 0
        and isfinite(goal.rot_tol_rad)
        and goal.rot_tol_rad >= 0
        and goal.max_steps > 0
        and goal.hold_steps > 0
    )


class SceneManager(BaseManager):
    """Validate the private task definition before creating a physics world."""

    def configure(self, episode: EpisodeSpec) -> None:
        super().configure(episode)
        names = [obj.name for obj in episode.scene.objects]
        if len(names) != len(set(names)):
            raise ValueError("Scene object names must be unique")
        if (
            episode.max_episode_steps <= 0
            or not episode.goals
            or not all(
                valid_goal(g, episode, final=i == len(episode.goals) - 1)
                for i, g in enumerate(episode.goals)
            )
        ):
            raise ValueError("Invalid task goals, target object name or episode budget")
        bimanual = episode.scene.hand_mode == "bimanual"
        checker = episode.prompt.functional_checker_id
        if episode.track == TrackId.TRACK4_LANGUAGE_ATOMIC:
            if bimanual:
                raise ValueError("Track 4 requires a single-arm scene")
            if len(episode.goals) != 1:
                raise ValueError("Track 4 requires exactly one atomic goal")
            plugin = GLOBAL_REGISTRY.get("tasks", episode.metadata["task_id"])
            if checker != plugin.functional_checker_id:
                raise ValueError("Track 4 checker does not match the task plugin")
            if checker is None:
                return
        if episode.track == TrackId.TRACK5_FUNCTIONAL and not bimanual:
            raise ValueError("Track 5 requires a bimanual scene")
        if checker not in GLOBAL_REGISTRY.list("functional_checkers"):
            raise ValueError(f"Missing or unknown functional checker: {checker!r}")

    def reset(self, env_ids=None, seed=None) -> None:
        self.initial_state = self.runtime.env.reset(self.episode)

    def close(self) -> None:
        self.runtime.env.close()


class DescManager(BaseManager):
    """Keep evaluation goals, checker parameters and other modalities private."""

    def configure(self, episode: EpisodeSpec) -> None:
        super().configure(episode)
        prompt = episode.prompt
        if episode.track == TrackId.TRACK6_VIDEO_CONDITIONED:
            if not prompt.demo_video_path:
                raise ValueError("Track 6 requires demo_video_path")
            path = Path(prompt.demo_video_path)
            if not path.is_file():
                raise FileNotFoundError(path)
            if not path.stat().st_size:
                raise ValueError(f"Empty demo video: {path}")
            self.prompt = PromptContext(
                demo_video_path=str(path), demo_stage_annotations=prompt.demo_stage_annotations
            ).model_copy(deep=True)
        else:
            if not (prompt.language_instruction or "").strip():
                raise ValueError("Track 4/5 requires language_instruction")
            self.prompt = PromptContext(language_instruction=prompt.language_instruction)


class PlanManager(BaseManager):
    """Track progress on the agent's instructions independently of benchmark success."""

    def reset(self, env_ids=None, seed=None) -> None:
        self.goals: list[GoalSpec] = []
        self.index = self.held = self.elapsed = 0
        self.plan_version = 0

    def plan(self, agent: BaseAgent, state: FullSimState, skills: tuple[str, ...]) -> bool:
        goals = agent.plan_goals(
            self.runtime.description_manager.prompt.model_copy(deep=True),
            state.model_copy(deep=True),
            list(skills),
        )
        return self.replace(goals, state, skills)

    def replace(self, goals: object, state: FullSimState, skills: tuple[str, ...]) -> bool:
        """Install a valid plan atomically, without resetting physics or task scoring."""
        if not isinstance(goals, list) or not goals:
            return False
        if self.episode.track == TrackId.TRACK4_LANGUAGE_ATOMIC and len(goals) != 1:
            return False
        if not all(
            valid_goal(g, self.episode, final=i == len(goals) - 1)
            and g.skill in skills
            and (g.target_robot_qpos is None or len(g.target_robot_qpos) == len(state.robot_qpos))
            for i, g in enumerate(goals)
        ):
            return False
        self.goals = [g.model_copy(deep=True) for g in goals]
        self.index = self.held = self.elapsed = 0
        self.plan_version += 1
        return True

    @property
    def goal(self) -> GoalSpec:
        return self.goals[self.index]

    def advance(self, state: FullSimState) -> bool:
        """Return False on intermediate goal timeout. Keep executing the final command."""
        if self.index == len(self.goals) - 1:
            return True
        self.elapsed += 1
        goal = self.goal
        if valid_pose(state.object_poses.get(goal.target_object_id)):
            pos, rot = self.runtime.env.compute_goal_errors(state, goal)
            if pos <= goal.pos_tol_m and rot <= goal.rot_tol_rad:
                self.held += 1
                if self.held >= goal.hold_steps:
                    self.index += 1
                    self.held = self.elapsed = 0
                return self.elapsed < goal.max_steps
        self.held = 0
        return self.elapsed < goal.max_steps


class ObservationManager(BaseManager):
    def observe(self, state: FullSimState, controller: S0Controller) -> ObsPacket:
        plan = self.runtime.plan_manager
        packet = filter_observation_for_manifest(
            episode_id=self.episode.episode_id,
            active_goal_index=plan.index,
            state=state,
            goal=plan.goal,
            manifest=controller.manifest,
        )
        packet.proprio.update(self.runtime.robot_manager.proprio(state))
        return packet
