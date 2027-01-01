"""Generate a diagnostic Track 1 mug lift. Does not modify the standard task suite."""

import argparse
from itertools import product
from math import cos, radians, sin
from pathlib import Path

from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import (
    BackgroundSpec,
    EpisodeSpec,
    GoalSpec,
    Pose6D,
    SceneSpec,
)
from tracks.track1_atomic.prepare_dataset import Track1DatasetBuilder
from tracks.track4_language_atomic.mug import make_mug


def initial_qpos():
    return [-1.571, 1.571 - radians(10), 0, 1.376 + radians(10), 0, 1.485, 1.308] + [
        0.0
    ] * 22


def build():
    # Match SimToolReal's robot posture and the exported 16 upright mug starts.
    q = initial_qpos()
    for i, (x, y, yaw) in enumerate(
        product([-0.05, 0.05], [-0.05, 0.05], [0, 90, 180, 270])
    ):
        angle = radians(yaw) / 2
        quat = [cos(angle), 0, 0, sin(angle)]
        mug = make_mug(x, y, inverted=False)
        mug.initial_pose = Pose6D(pos=[x, y, 0.578], quat_wxyz=quat)
        yield EpisodeSpec(
            episode_id=f"diagnostic_lift_{i:02d}",
            track=TrackId.TRACK1_ATOMIC,
            skill="lift",
            source_dataset="diagnostic_mug_lift",
            source_sequence=str(i),
            scene=SceneSpec(
                robot_id="kuka_iiwa_14_sharpa",
                hand_mode="single_left",
                initial_robot_base_pose=Pose6D(pos=[0, 0.8, 0]),
                initial_robot_qpos=q,
                background=BackgroundSpec(
                    preset="tabletop", table_height=0.53, table_size_xy=[0.475, 0.4]
                ),
                objects=[mug],
            ),
            goals=[
                GoalSpec(
                    goal_id="lift",
                    skill="lift",
                    target_object_id="mug",
                    target_object_pose=Pose6D(pos=[x, y, 0.697], quat_wxyz=quat),
                    pos_tol_m=0.015,
                    rot_tol_rad=0.15,
                    hold_steps=26,
                    max_steps=500,
                )
            ],
            drop_height_m=0.1,
            max_episode_steps=500,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("runs/str/lift/dataset.json")
    )
    args = parser.parse_args()
    print(Track1DatasetBuilder().save_dataset(list(build()), args.output))
