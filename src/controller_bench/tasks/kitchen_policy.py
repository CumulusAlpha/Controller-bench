"""Joint-only scripts using the public STATE observation and the calibrated UR5e rig."""

import numpy as np

from controller_bench.adapters.controller_api import S0Controller
from controller_bench.core.registry import load_dual_base, load_robot_config
from controller_bench.core.taxonomy import (
    ControllerManifest,
    GeneralistLevel,
    ObsModality,
)
from controller_bench.core.types import ActionCmd, DualBase
from controller_bench.tasks.kitchen import BASE_Z
from controller_bench.tasks.shape_placement_policy import point

OPEN = np.array([1.0, -0.3, 0.3, 0.3] + [0, 0, 0, 0] * 4)
CLOSED = np.array([1.25, -0.28, 0.68, 0.65] + [0.32, 0, 1.85, 1.36] * 4)


def move(a, b, n):
    for t in np.linspace(0, 1, n + 1)[1:]:
        yield np.asarray(a) + (np.asarray(b) - a) * (t * t * (3 - 2 * t))


class KitchenPolicy(S0Controller):
    dy = 0.034
    dz = 0.098

    @property
    def manifest(self):
        return ControllerManifest(
            name=self.skill + "_script",
            robot_id="ur5e_wuji2",
            generalist_level=GeneralistLevel.SINGLE_TASK,
            obs_modality=ObsModality.STATE,
        )

    def reset(self, episode_meta):
        robot = load_robot_config(self.manifest.robot_id, hand_mode="bimanual")
        self.rig = robot.bimanual
        schema = episode_meta.get("action_schema")
        if episode_meta["skill"] != self.skill or episode_meta["robot_id"] != robot.robot_id:
            raise ValueError("Unsupported skill or robot")
        if schema and schema["modes"]["absolute_qpos"]["names"] != robot.joint_names:
            raise ValueError("Unexpected actuator order")
        layout = (
            DualBase.model_validate(schema["dual_base"])
            if schema and "dual_base" in schema
            else load_dual_base(robot.robot_id, self.skill)
        )
        if layout:
            self.rig = self.rig.placed(layout)
        else:
            self.rig.base_z_m = BASE_Z
        self.motion = None

    def joints(self, handles, close=1):
        q = []
        for side, s, (x, y, z) in zip(("left", "right"), (-1, 1), handles, strict=True):
            chain = getattr(self.rig, side)
            arm = point(
                s,
                self.rig.base_xy(side),
                x - s * 0.008,
                y + self.dy,
                z - self.dz - self.rig.base_z_m,
                hand=chain.hand_id,
            )
            q.extend(arm[: len(chain.arm_joint_names)])
            q.extend(OPEN + close * (CLOSED - OPEN))
        return np.array(q)

    def follow(self, start, end, n):
        for pos in move(start, end, n):
            yield self.joints(pos)

    def run(self, q):
        start = np.asarray(self.handles())
        above = start + [0, 0, 0.095]
        yield from move(q, self.joints(above, 0), 85)
        for pos in move(above, start, 50):
            yield self.joints(pos, 0)
        yield from move(self.joints(start, 0), self.joints(start), 35)
        yield from self.follow(start, start, 20)
        for last in self.perform(start):
            yield last
        while True:
            yield last

    def act(self, obs):
        self.poses = obs.object_state["object_poses"]
        if self.motion is None:
            self.motion = self.run(obs.proprio["robot_qpos"])
        return ActionCmd(mode="absolute_qpos", joint_targets=next(self.motion).tolist())
