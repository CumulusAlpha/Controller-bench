"""Two palm-down pushes relative to the observed starting position of the mug."""

from math import sqrt

import numpy as np

from controller_bench.adapters.controller_api import S0Controller
from controller_bench.core.taxonomy import (
    ControllerManifest,
    GeneralistLevel,
    ObsModality,
)
from controller_bench.core.types import ActionCmd, Pose6D

PALM_DOWN = [0, 0, sqrt(0.5), -sqrt(0.5)]
FINGERS = [0.25, -0.4, 0.25, 0.25] + [1.25, 0, 0.35, 0.25] * 4


def waypoints(x, y, second_push):
    height, travel, push_steps, lift_steps = second_push
    for dy, z, steps in [
        (-0.19, 0.24, 50),
        (-0.19, 0.174, 22),
        (-0.19, 0.174, 12),
        (-0.015, 0.174, 15),
        (0, 0.279, 14),
        (0, 0.279, 37),
        (-0.13, 0.23, 23),
        (-0.13, height, 14),
        (-0.13, height, 10),
        (travel, height, push_steps),
        (travel + 0.045, height + 0.105, lift_steps),
    ]:
        yield Pose6D(pos=[x, y + dy, z], quat_wxyz=PALM_DOWN), steps


class ScriptPolicy(S0Controller):
    @property
    def manifest(self):
        return ControllerManifest(
            name="mug_flipping_push",
            robot_id="ur5e_wuji2",
            generalist_level=GeneralistLevel.SINGLE_TASK,
            obs_modality=ObsModality.STATE,
        )

    def reset(self, episode_meta):
        if episode_meta["skill"] != "mug_flipping" or episode_meta["robot_id"] != self.manifest.robot_id:
            raise ValueError("Expected mug_flipping with UR5e + Wuji Hand 2.2")
        schema = episode_meta["action_schema"]
        names = schema["modes"]["absolute_qpos"]["names"]
        self.fingers = [names.index(n) for n in schema["hand_joint_names"]]
        self.motion = None

    def _commands(self, obs):
        x, y, _ = obs.object_state["object_poses"]["mug"]["pos"]
        start = np.r_[obs.proprio["hand_pose"]["pos"], np.array(obs.proprio["robot_qpos"])[self.fingers]]
        for i, (pose, steps) in enumerate(waypoints(x, y, (0.151, 0.055, 15, 22))):
            end = np.r_[pose.pos, FINGERS]
            fractions = np.linspace(0, 1, steps + 1)[1:]
            if i == 0:
                fractions = (1 - np.cos(np.pi * fractions)) / 2
            for u in fractions:
                yield start + (end - start) * u
            start = end
        while True:
            yield start

    def act(self, obs):
        if self.motion is None:
            self.motion = self._commands(obs)
        command = next(self.motion)
        return ActionCmd(
            wrist_pose_target=Pose6D(pos=command[:3].tolist(), quat_wxyz=PALM_DOWN),
            joint_targets=command[3:].tolist(),
        )
