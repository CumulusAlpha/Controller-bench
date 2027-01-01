"""Test-only rigid-body fixtures for Motrix CPU integration. Never registered by the library."""

from __future__ import annotations

from math import dist, hypot, isfinite, sqrt
from random import Random
from typing import TYPE_CHECKING

from scipy.spatial.transform import Rotation

from controller_bench.core.registry import register_functional_checker
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import (
    BackgroundSpec,
    EpisodeSpec,
    FullSimState,
    GoalSpec,
    ObjectSpec,
    Pose6D,
    PromptContext,
    SceneSpec,
)
from controller_bench.tasks.base import BaseTask, register_task, valid_pose

if TYPE_CHECKING:
    from controller_bench.core.base_env import BaseTaskEnv
    from controller_bench.runtime.evaluation import EvaluationManager


def _block_episode(task: BaseTask, track: TrackId, seed: int, prompt: PromptContext) -> EpisodeSpec:
    if track not in task.tracks:
        raise ValueError(f"{task.task_id} does not support {track.value}")
    # MJCF sizes are half-extents. One quarter turn moves the block one side along +X.
    x, y, h = Random(seed).uniform(0.003, 0.004), -0.0073, 0.012
    block = ObjectSpec(
        object_id="block",
        name="block",
        size=[h, 0.010, h],
        mass=0.012,
        initial_pose=Pose6D(pos=[x, y, h]),
    )
    goal = GoalSpec(
        goal_id="tip_forward",
        skill="tip_block",
        target_object_id=block.name,
        target_object_pose=Pose6D(pos=[x + 2 * h, y, h], quat_wxyz=[sqrt(0.5), 0, sqrt(0.5), 0]),
        pos_tol_m=0.004,
        rot_tol_rad=0.2,
        hold_steps=5,
        max_steps=120,
    )
    return EpisodeSpec(
        episode_id=f"{track.value}_{task.task_id}_{seed}",
        track=track,
        skill=goal.skill,
        source_dataset="controller_bench",
        source_sequence=f"{task.task_id}_{seed}",
        scene=SceneSpec(
            objects=[block],
            background=BackgroundSpec(preset="tabletop"),
            # Fingers point down toward the table. The middle finger can push along +X.
            initial_hand_pose=Pose6D(pos=[0, 0, 0.210], quat_wxyz=[0, 1, 0, 0]),
            initial_robot_qpos=[0.35, 0.25, 0.35, 0.35] + [0.0] * 16,
        ),
        goals=[goal],
        prompt=prompt,
        drop_height_m=-0.005,
        max_episode_steps=goal.max_steps,
        metadata={"task_id": task.task_id, "seed": seed},
    )


@register_task
class TipBlockTask(BaseTask):
    task_id = "tip_block"
    available_skills = ("tip_block",)
    tracks = (TrackId.TRACK4_LANGUAGE_ATOMIC,)

    def build_episode(
        self, track: TrackId, *, seed: int = 0, demo_video_path: str | None = None
    ) -> EpisodeSpec:
        prompt = PromptContext(
            language_instruction="Tip the orange block one quarter turn toward +X and hold it there."
        )
        return _block_episode(self, track, seed, prompt)


@register_functional_checker("block_seated")
def block_seated(state: FullSimState, episode: EpisodeSpec) -> bool:
    """Require the entire oriented block inside the slot, resting at table height."""
    block = episode.scene.objects[0]
    pose = state.object_poses.get(block.name)
    velocity = state.object_linvels.get(block.name, [])
    spin = state.object_angvels.get(block.name, [])
    if not valid_pose(pose) or len(velocity) != 3 or len(spin) != 3:
        return False
    params = episode.prompt.functional_checker_params
    if not (hypot(*velocity) <= params["max_speed_m_s"] and hypot(*spin) <= params["max_spin_rad_s"]):
        return False
    # Project the oriented box onto the world axes to check clearance against both rails.
    w, x, y, z = pose.quat_wxyz
    rx, ry, rz = abs(Rotation.from_quat([x, y, z, w]).as_matrix()) @ block.size
    cx, cy, cz = pose.pos
    tx, ty, _ = episode.goals[-1].target_object_pose.pos
    return bool(
        abs(cx - tx) + rx <= params["slot_half_length_m"]
        and abs(cy - ty) + ry <= params["slot_half_width_m"]
        and abs(cz - rz - episode.scene.background.table_height) <= 0.001
    )


@register_task
class SeatBlockTask(BaseTask):
    task_id = "seat_block"
    available_skills = ("tip_block",)
    tracks = (TrackId.TRACK5_FUNCTIONAL, TrackId.TRACK6_VIDEO_CONDITIONED)

    def build_episode(
        self, track: TrackId, *, seed: int = 0, demo_video_path: str | None = None
    ) -> EpisodeSpec:
        length, width = 0.014, 0.015  # interior half-extents
        prompt = PromptContext(
            functional_checker_id="block_seated",
            functional_checker_params={
                "slot_half_length_m": length,
                "slot_half_width_m": width,
                "max_speed_m_s": 0.01,
                "max_spin_rad_s": 0.2,
            },
        )
        if track == TrackId.TRACK6_VIDEO_CONDITIONED:
            prompt.demo_video_path = demo_video_path
        else:
            prompt.language_instruction = (
                "Move the orange block fully into the U-shaped slot and let it settle."
            )
        ep = _block_episode(self, track, seed, prompt)
        ep.scene = SceneSpec(
            robot_id="ur5e_wuji2",
            hand_mode="bimanual",
            initial_robot_base_pose=Pose6D(),
            objects=ep.scene.objects,
            background=ep.scene.background,
        )
        x, y, _ = ep.goals[0].target_object_pose.pos
        ep.scene.background.static_props = [
            {
                "name": "rail_left",
                "pos": [x, y + width + 0.003, 0.007],
                "size": [length, 0.003, 0.007],
            },
            {
                "name": "rail_right",
                "pos": [x, y - width - 0.003, 0.007],
                "size": [length, 0.003, 0.007],
            },
            {"name": "stop", "pos": [x + length + 0.002, y, 0.007], "size": [0.002, width, 0.007]},
        ]
        return ep

    def extract_signals(self, state: FullSimState, env: BaseTaskEnv) -> dict[str, float | bool]:
        signals = super().extract_signals(state, env)
        if not signals:
            return signals
        goal = env.episode.goals[-1]
        for velocities in (state.object_linvels, state.object_angvels):
            vector = velocities.get(goal.target_object_id, [])
            if len(vector) != 3 or not all(map(isfinite, vector)):
                del signals["functional_success"]
                return signals
        pos = state.object_poses[goal.target_object_id].pos
        signals["slot_distance_m"] = dist(pos[:2], goal.target_object_pose.pos[:2])
        return signals

    def run_reward(self, evaluation: EvaluationManager, episode: EpisodeSpec, control_dt: float) -> None:
        super().run_reward(evaluation, episode, control_dt)
        evaluation.score("near_slot", lambda s: s["slot_distance_m"] <= 0.012 and not s["dropped"], 25)
        evaluation.score("seated", lambda s: s["functional_success"], 50, final=True)
        evaluation.metric("slot_distance_m", "slot_distance_m")
