"""Produce a separate base/posture ablation, retaining evaluation data and prompts."""

import argparse
from pathlib import Path

from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import Pose6D
from controller_bench.runners.task_runner import TaskDatasetBuilder

from .prepare_lift import initial_qpos


def prepare(source, output):
    if source.resolve() == output.resolve():
        raise ValueError("Write the diagnostic variant to a separate dataset")
    builder = TaskDatasetBuilder(TrackId.TRACK4_LANGUAGE_ATOMIC)
    _, episodes = builder.load_dataset(source)
    for ep in episodes:
        scene = ep.scene
        if (
            ep.track != builder.track_id
            or ep.metadata.get("task_id") != "mug_flipping"
            or scene.robot_id != "kuka_iiwa_14_sharpa"
            or scene.hand_mode != "single_left"
        ):
            raise ValueError(
                "Expected Track 4 mug_flipping with a KUKA and left Sharpa"
            )
        # One fixed base across all seeds. No access to the sampled object or target.
        scene.arm_home_xy = None
        scene.initial_robot_base_pose = Pose6D(
            pos=[-0.2, 1.385, scene.background.table_height - 0.53]
        )
        scene.initial_robot_qpos = initial_qpos()
        ep.episode_id += "_diagnostic_base"
        ep.metadata["diagnostic"] = "training_base_and_posture"
    builder.save_dataset(episodes, output, extra_metadata={"diagnostic": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
