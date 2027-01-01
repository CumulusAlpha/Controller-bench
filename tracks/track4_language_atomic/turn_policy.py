"""Public S0 command for the parked hand. The object guide is diagnostic-only."""

from controller_bench.adapters import HoldController
from controller_bench.core.taxonomy import GeneralistLevel


class ParkHand(HoldController):
    skill: str

    def __init__(self):
        super().__init__(name=self.skill + "_park_hand")
        self.manifest.robot_id = "floating_wuji2"
        self.manifest.generalist_level = GeneralistLevel.SINGLE_TASK

    def reset(self, episode_meta):
        if (
            episode_meta["skill"] != self.skill
            or episode_meta["robot_id"] != self.manifest.robot_id
        ):
            raise ValueError("Unexpected task or hand")
        super().reset(episode_meta)
