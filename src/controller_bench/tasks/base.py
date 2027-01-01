"""Task hooks and registry for Part II of Controller-bench."""

from __future__ import annotations

from abc import ABC, abstractmethod
from math import isfinite
from typing import TYPE_CHECKING

from ..core.base_env import BaseTaskEnv
from ..core.registry import GLOBAL_REGISTRY, load_dual_base
from ..core.taxonomy import TrackId
from ..core.types import EpisodeSpec, FullSimState, Pose6D, RobotConfig, SceneSpec

if TYPE_CHECKING:
    from ..runtime.base import CapabilityManager
    from ..runtime.evaluation import EvaluationManager


def valid_pose(pose: Pose6D | None) -> bool:
    return (
        pose is not None
        and len(pose.pos) == 3
        and len(pose.quat_wxyz) == 4
        and all(map(isfinite, pose.pos + pose.quat_wxyz))
        and any(pose.quat_wxyz)
    )


class BaseTask(ABC):
    """Define scenes and checks here. The runtime owns physics and the control loop."""

    task_id: str
    tracks: tuple[TrackId, ...]
    available_skills: tuple[str, ...]
    # Track 4 plugins opt in to a registered checker in place of the default pose test.
    functional_checker_id: str | None = None
    capabilities: tuple[type[CapabilityManager], ...] = ()

    def reset(self, *, seed: int) -> None:
        """Initialize per-episode task state after manager reset."""

    @abstractmethod
    def build_episode(
        self, track: TrackId, *, seed: int = 0, demo_video_path: str | None = None
    ) -> EpisodeSpec:
        """Materialize one reproducible scene, evaluation goals and private checker settings."""

    def configure_bimanual(self, scene: SceneSpec, robot: RobotConfig) -> None:
        """Resolve the selected assembly before serializing the episode."""
        scene.dual_base = load_dual_base(robot.robot_id, self.task_id)
        if scene.dual_base is not None:
            scene.initial_robot_base_pose = None

    def extract_signals(self, state: FullSimState, env: BaseTaskEnv) -> dict[str, float | bool]:
        episode = env.episode
        assert episode is not None
        goal = episode.goals[-1]
        pose = state.object_poses.get(goal.target_object_id)
        if not valid_pose(pose):
            # BaseTaskEnv otherwise falls back to the first body or zero errors.
            return {}
        signals: dict[str, float | bool] = {"dropped": pose.pos[2] < episode.drop_height_m}
        if goal.target_object_pose is not None:
            pos, rot = env.compute_goal_errors(state, goal)
            signals.update(
                pos_error_m=pos,
                rot_error_rad=rot,
                goal_reached=pos <= goal.pos_tol_m and rot <= goal.rot_tol_rad,
            )
        if episode.prompt.functional_checker_id is not None:
            signals["functional_success"] = env.check_functional_success(state)
        return signals

    def run_reward(self, evaluation: EvaluationManager, episode: EpisodeSpec, control_dt: float) -> None:
        """Register one terminal predicate, failure checks and telemetry after each reset."""
        signal = "functional_success" if episode.prompt.functional_checker_id else "goal_reached"
        # The first valid sample already counts as one held control step.
        hold_s = (episode.goals[-1].hold_steps - 1) * control_dt
        evaluation.check(lambda s: s[signal], hold_s=hold_s)
        evaluation.fail("dropped", lambda s: s["dropped"])
        if episode.goals[-1].target_object_pose is not None:
            evaluation.metric("pos_error_m", "pos_error_m")
            evaluation.metric("rot_error_rad", "rot_error_rad")


def register_task(cls: type[BaseTask]) -> type[BaseTask]:
    supported = {
        TrackId.TRACK4_LANGUAGE_ATOMIC,
        TrackId.TRACK5_FUNCTIONAL,
        TrackId.TRACK6_VIDEO_CONDITIONED,
    }
    if not cls.tracks or not set(cls.tracks) <= supported or not cls.available_skills:
        raise ValueError("A task must declare Part II tracks and available skills")
    if not cls.task_id or cls.task_id in GLOBAL_REGISTRY.list("tasks"):
        raise ValueError(f"Invalid or duplicate task registration: {cls.task_id!r}")
    GLOBAL_REGISTRY.register("tasks", cls.task_id, cls)
    return cls


def list_tasks(track: TrackId) -> list[str]:
    return [
        name for name in GLOBAL_REGISTRY.list("tasks") if track in GLOBAL_REGISTRY.get("tasks", name).tracks
    ]


def get_task(task_id: str) -> BaseTask:
    return GLOBAL_REGISTRY.get("tasks", task_id)()
