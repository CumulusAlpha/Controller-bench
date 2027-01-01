"""Release-only S0 script for the pre-threaded diagnostic. It cannot pick up a mug."""

import math

from controller_bench.adapters.controller_api import S0Controller
from controller_bench.core.taxonomy import (
    ControllerManifest,
    GeneralistLevel,
    ObsModality,
)
from controller_bench.core.types import ActionCmd


class ScriptPolicy(S0Controller):
    @property
    def manifest(self):
        return ControllerManifest(
            name="mug_hanging_release_only",
            robot_id="ur5e_wuji2",
            generalist_level=GeneralistLevel.SINGLE_TASK,
            obs_modality=ObsModality.PROPRIO_ONLY,
        )

    def reset(self, episode_meta):
        if episode_meta["skill"] != "mug_hanging" or episode_meta["robot_id"] != self.manifest.robot_id:
            raise ValueError("Expected mug_hanging with UR5e + Wuji Hand 2.2")
        schema = episode_meta["action_schema"]
        names = schema["modes"]["absolute_qpos"]["names"]
        self.fingers = [names.index(n) for n in schema["hand_joint_names"]]
        self.home = None

    def act(self, obs):
        if self.home is None:
            self.home = list(obs.proprio["robot_qpos"])
        targets = self.home.copy()
        # During hand-off, relax flexion over half a second; keep the arm at home.
        u = (1 - math.cos(math.pi * min(obs.step_index / 25, 1))) / 2
        for i in self.fingers:
            targets[i] *= 1 - u
        return ActionCmd(mode="absolute_qpos", joint_targets=targets)
