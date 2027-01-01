"""Shared Track 4 episode construction and measurements in the socket frame."""

from math import atan2, degrees, hypot, isfinite, pi, radians
from random import Random

import numpy as np
from scipy.spatial.transform import Rotation

from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import EpisodeSpec, GoalSpec, Pose6D, PromptContext
from controller_bench.tasks import BaseTask
from controller_bench.tasks.base import valid_pose

from .turning import make_scene


def rotation(pose):
    return Rotation.from_quat(np.roll(pose.quat_wxyz, -1))


def measure(state, episode):
    tool, rotor = episode.scene.objects
    pose = state.object_poses.get(rotor.name)
    bit = state.object_poses.get(tool.name)
    omega = state.object_angvels.get(rotor.name, [])
    if not (
        valid_pose(pose)
        and valid_pose(bit)
        and len(omega) == 3
        and all(map(isfinite, omega))
    ):
        return {}
    start = rotor.initial_pose
    current = rotation(pose)
    frame = rotation(start).inv()
    axis_x = (frame * current).apply([1, 0, 0])
    angle = atan2(-axis_x[1], axis_x[0])
    if rotor.hinge.lead_m_per_turn:
        # A wrapped quaternion cannot distinguish one turn from two, or
        # a reverse half-turn from a forward one. Use the measured hinge.
        angle = state.object_hinge_angles.get(rotor.name)
        if angle is None or not isfinite(angle):
            return {}
    metrics = {
        "turn_deg": degrees(angle),
        "speed_rad_s": hypot(*omega),
        "dropped": bit.pos[2] < episode.drop_height_m,
    }
    if rotor.hinge.lead_m_per_turn:
        metrics["depth_mm"] = float(
            1000 * frame.apply(np.subtract(start.pos, pose.pos))[2]
        )
    else:
        # The key's origin is its leading edge. Verify both the tip and the
        # shaft where it crosses the mouth, including blade orientation.
        p = episode.prompt.functional_checker_params
        tip = current.inv().apply(np.subtract(bit.pos, pose.pos))
        relative = current.inv() * rotation(bit)
        insertion = p["socket_mm"] - 1000 * tip[2]
        direction = relative.apply([0, 0, 1])
        # Intersect the shaft centreline with the entry plane.
        mouth = tip * 1000 + direction * (insertion / max(direction[2], 1e-9))
        metrics.update(
            insertion_mm=max(0.0, float(insertion)),
            engaged=bool(
                p["min_insertion_mm"] - 1e-9
                <= insertion
                <= p["socket_mm"] + p["clearance_mm"]
                and max(1000 * hypot(*tip[:2]), hypot(*mouth[:2])) <= p["clearance_mm"]
                and degrees(relative.magnitude()) <= p["alignment_deg"] + 1e-9
            ),
        )
    return metrics


class TurnTask(BaseTask):
    tracks = (TrackId.TRACK4_LANGUAGE_ATOMIC,)
    key: bool
    instruction: str
    thresholds: dict
    metrics: tuple[str, ...]

    def build_episode(self, track, *, seed=0, demo_video_path=None):
        if track not in self.tracks:
            raise ValueError(f"Unsupported track for {self.task_id}")
        scene = make_scene(self.key, Random(seed).uniform(-0.08, 0.08))
        rotor = scene.objects[1]
        start = rotor.initial_pose
        turn = pi / 2 if self.key else 4 * pi
        target = rotation(start) * Rotation.from_euler("z", -turn)
        position = np.array(start.pos) + rotation(start).apply(
            [0, 0, -rotor.hinge.lead_m_per_turn * turn / (2 * pi)]
        )
        sequence = f"{self.task_id}_household_v{2 if self.key else 3}_{seed}"
        budget = 350
        return EpisodeSpec(
            episode_id=f"{track.value}_{sequence}",
            track=track,
            source_dataset="procedural",
            source_sequence=sequence,
            skill=self.task_id,
            scene=scene,
            metadata={"task_id": self.task_id, "seed": seed},
            prompt=PromptContext(
                language_instruction=self.instruction,
                functional_checker_id=self.functional_checker_id,
                functional_checker_params={
                    "max_speed_rad_s": 0.25,
                    "hold_s": 0.5,
                    **self.thresholds,
                },
            ),
            goals=[
                GoalSpec(
                    goal_id="turn",
                    skill=self.task_id,
                    target_object_id=rotor.name,
                    target_object_pose=Pose6D.from_pos_quat_xyzw(
                        position, target.as_quat()
                    ),
                    pos_tol_m=0.001,
                    rot_tol_rad=radians(5),
                    hold_steps=26,
                    max_steps=budget,
                )
            ],
            drop_height_m=-0.005,
            max_episode_steps=budget,
        )

    def reset(self, *, seed):
        self.inserted = False

    def extract_signals(self, state, env):
        signals = measure(state, env.episode)
        if signals:
            if self.key:
                # The key starts beside the panel. Require insertion before
                # turning, and reject withdrawal once the blade has seated.
                signals["lost_key"] = self.inserted and not signals["engaged"]
                signals["premature_turn"] = (
                    not self.inserted
                    and abs(signals["turn_deg"])
                    > env.episode.prompt.functional_checker_params["entry_deg"]
                )
                self.inserted |= signals["engaged"]
            signals["functional_success"] = self.complete(
                signals, env.episode.prompt.functional_checker_params
            )
        return signals

    def run_reward(self, evaluation, episode, control_dt):
        evaluation.check(
            lambda s: s["functional_success"],
            hold_s=episode.prompt.functional_checker_params["hold_s"],
        )
        evaluation.fail("dropped", lambda s: s["dropped"])
        if self.key:
            evaluation.fail("key_disengaged", lambda s: s["lost_key"])
            evaluation.fail("turn_before_insertion", lambda s: s["premature_turn"])
        for name in ("turn_deg", "speed_rad_s", *self.metrics):
            evaluation.metric(name, name)
