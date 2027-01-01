"""Hold the robot clear for the passive insertion diagnostic, without controlling the tube."""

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
            name="tube_insert_hold",
            robot_id="ur5e_wuji2",
            generalist_level=GeneralistLevel.SINGLE_TASK,
            obs_modality=ObsModality.PROPRIO_ONLY,
        )

    def reset(self, episode_meta):
        if episode_meta["skill"] != "tube_insert" or episode_meta["robot_id"] != self.manifest.robot_id:
            raise ValueError("Expected tube_insert with UR5e + Wuji Hand 2.2")
        self.dim = len(episode_meta["action_schema"]["modes"]["absolute_qpos"]["names"])
        self.home = None

    def act(self, obs):
        if self.home is None:
            self.home = list(obs.proprio["robot_qpos"])
            if len(self.home) != self.dim:
                raise ValueError("Joint observation does not match the action schema")
        return ActionCmd(mode="absolute_qpos", joint_targets=self.home.copy())
