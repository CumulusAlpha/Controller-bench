"""Joint-space S0 for the flush sorter. Hook a finger through each centre bore and slide."""

import numpy as np

from controller_bench.adapters.controller_api import S0Controller
from controller_bench.core.registry import load_robot_config
from controller_bench.core.taxonomy import (
    ControllerManifest,
    GeneralistLevel,
    ObsModality,
)
from controller_bench.core.types import ActionCmd, DualBase
from tracks.track5_functional.ur5e import point

from .task import ROBOT, TABLE_Z


class ScriptPolicy(S0Controller):
    def __init__(self, robot_id=ROBOT):
        if robot_id not in ("ur5e_wuji2", "ur5e_sharpa"):
            raise ValueError(f"Unsupported sorter robot: {robot_id}")
        self.robot_id = robot_id

    @property
    def manifest(self):
        return ControllerManifest(
            name="shape_placement_slide",
            robot_id=self.robot_id,
            generalist_level=GeneralistLevel.SINGLE_TASK,
            obs_modality=ObsModality.STATE,
        )

    def reset(self, episode_meta):
        # The joint-only runtime omits the optional schema. Its wire order is the MJCF order.
        robot = load_robot_config(self.manifest.robot_id, hand_mode="bimanual")
        self.rig = robot.bimanual
        schema = episode_meta.get("action_schema")
        names = (
            schema["modes"]["absolute_qpos"]["names"]
            if schema
            else robot.joint_names
        )
        if episode_meta["skill"] != "shape_placement" or episode_meta["robot_id"].removeprefix("dual_") != self.manifest.robot_id:
            raise ValueError("Expected the bimanual shape placement task")
        if list(names) != robot.joint_names:
            raise ValueError("Unexpected bimanual actuator order")
        if schema and "dual_base" in schema:
            self.rig = self.rig.placed(DualBase.model_validate(schema["dual_base"]))
        else:
            self.rig.base_z_m = TABLE_Z
        self.width = self.rig.left.num_actuated_joints
        self.arms = None

    def _arm(self, i, q):
        s = 2 * i - 1
        base_xy = self.rig.base_xy("left" if i == 0 else "right")
        hand = self.rig.left.hand_id if i == 0 else self.rig.right.hand_id

        def target(x, y, z):
            return point(s, base_xy, x, y, z + (TABLE_Z - self.rig.base_z_m), hand=hand)

        def move(a, b, n):
            for t in np.linspace(0, 1, n + 1)[1:]:
                u = t * t * (3 - 2 * t)
                yield (1 - u) * np.array(a) + u * np.array(b)

        def line(a, b, n):
            for pos in move(a, b, n):
                yield target(*pos)

        # Keep the wrists clear of each other in the shared centre workspace.
        for _ in range(150 * i):
            yield q
        for name, y in zip((("star", "cross"), ("triangle", "hexagon"))[i], [0.155, 0.005]):
            x0, y0 = self.poses[name]["pos"][:2]
            # Keep the wider Sharpa middle phalanx clear of the star's bore.
            shallow = hand == "sharpa" and name == "star"
            slide_z = 0.012 if shallow else 0.004
            clear_z = 0.093 if shallow else 0.085
            if shallow:
                y0 += 0.001
                y += 0.001
            if name in ("cross", "hexagon"):
                x0 += s * 0.032
                above = [x0 + s * 0.038, y0, 0.11]
                edge = [x0 + s * 0.038, y0, 0.058]
                pushed = [x0 - s * 0.073, y0, 0.058]
                yield from move(q, target(*above), 85)
                yield from line(above, edge, 35)
                yield from line(edge, pushed, 52)
                yield from line(pushed, [*pushed[:2], 0.095], 35)
                q = target(*pushed[:2], 0.095)
                x0, y0 = self.poses[name]["pos"][:2]
            start = [x0, y0, clear_z]
            yield from move(q, target(*start), 85)
            # Stop the hexagon 3 mm earlier to avoid twisting it against the opposite rim.
            stop = 0.067 if name == "hexagon" else 0.064
            # Clear the near lip before unloading the wider fingertip.
            if name == "cross" and hand == "sharpa":
                stop = 0.062
            a = start
            for b, n in [
                ([x0, y0, slide_z], 45),
                ([x0, y0, slide_z], 12),
                ([s * stop, y, slide_z], 75),
                ([s * 0.075, y, slide_z], 20),
                ([s * 0.075, y, clear_z], 42),
            ]:
                yield from line(a, b, n)
                a = b
            q = target(*a)
        parked = target(s * 0.31, 0.065, 0.117)
        yield from move(q, parked, 72)
        while True:
            yield parked

    def act(self, obs):
        q = obs.proprio["robot_qpos"]
        if len(q) != 2 * self.width:
            raise ValueError("Incomplete dual-arm joint state")
        if self.arms is None:
            self.arms = [self._arm(0, q[:self.width]), self._arm(1, q[self.width:])]
        self.poses = obs.object_state["object_poses"]
        return ActionCmd(
            mode="absolute_qpos", joint_targets=np.concatenate([next(a) for a in self.arms]).tolist()
        )
