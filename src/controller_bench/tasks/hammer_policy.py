"""Legacy cradle-only FK keyframes at 50 Hz. This script has no access to simulator state or scoring."""

import numpy as np

from controller_bench.adapters.controller_api import S0Controller
from controller_bench.core.taxonomy import (
    ControllerManifest,
    GeneralistLevel,
    ObsModality,
)
from controller_bench.core.types import ActionCmd

READY = [-0.29559, -1.319434, 1.868688, -0.549254, 1.275206, 0.0]
OPEN = [0.6, 0.2, 0.1, 0.1] + [0.42, 0, 0.30, 0.30] * 4

GRASP = [-0.29559, -1.180455, 1.961696, -0.781241, 1.275206, 0.0]
AIM = [-0.246114, -1.124702, 1.591494, -0.466792, 1.324683, 0.0]
HIT = [-0.245816, -0.991507, 1.706733, -0.715226, 1.324981, 0.0]
CLOSED = [1.15, 0.48, 0.65, 0.45] + [1.54, 0, 1.54, 1.48] * 4
FRAMES = [
    (0, READY + OPEN),
    (25, GRASP + OPEN),
    (42, GRASP + CLOSED),
    (52, GRASP + CLOSED),
    (78, READY + CLOSED),
    (102, AIM + CLOSED),
    (110, AIM + CLOSED),
    (121, HIT + CLOSED),
    (122, HIT + CLOSED),
    (136, AIM + CLOSED),
]


class ScriptPolicy(S0Controller):
    @property
    def manifest(self):
        return ControllerManifest(
            name="hammer_nail_script",
            robot_id="ur5e_wuji2",
            generalist_level=GeneralistLevel.SINGLE_TASK,
            obs_modality=ObsModality.PROPRIO_ONLY,
        )

    def reset(self, episode_meta):
        if "_hammer_nail_flat_v2_" in episode_meta.get("episode_id", ""):
            raise ValueError("Cradle-only ScriptPolicy cannot be used with the flat hammer task")
        if episode_meta["robot_id"] != "ur5e_wuji2" or episode_meta["skill"] != "hammer_nail":
            raise ValueError("Expected hammer_nail with UR5e + Wuji")
        schema = episode_meta["action_schema"]
        names = schema["arm_joint_names"] + schema["hand_joint_names"]
        self.order = [names.index(name) for name in schema["modes"]["absolute_qpos"]["names"]]

    def act(self, obs):
        steps, targets = zip(*FRAMES)
        q = [float(np.interp(obs.step_index, steps, values)) for values in zip(*targets)]
        return ActionCmd(mode="absolute_qpos", joint_targets=[q[i] for i in self.order])
