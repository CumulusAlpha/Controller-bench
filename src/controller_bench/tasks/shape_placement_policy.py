"""Joint-space S0 for the flush sorter. Hook a finger through each centre bore and slide."""

from math import acos, atan2, cos, pi, sin, sqrt

import numpy as np
from controller_bench.adapters.controller_api import S0Controller
from controller_bench.core.registry import load_robot_config
from controller_bench.core.taxonomy import (
    ControllerManifest,
    GeneralistLevel,
    ObsModality,
)
from controller_bench.core.types import ActionCmd


def point(side, base_xy, x, y, z):
    """UR5e elbow-up inverse kinematics with downward hand, z relative to tabletop."""
    # Convert the extended middle fingertip to the hand mount frame.
    dx = side * (x - base_xy[0]) + 0.008
    # Calibrated pad offsets for the two Wuji 2.2 middle fingers.
    pad_y = 0.0115 if side < 0 else 0.012
    dy = y - pad_y - base_xy[1]
    dz = z + 0.210 + 0.1 - 0.163
    r = sqrt(dx * dx + dy * dy - 0.134**2)
    pan = atan2(-dx, dy) - atan2(0.134, r)
    reach = r + 0.1
    elbow = acos((reach**2 + dz**2 - 0.425**2 - 0.392**2) / (2 * 0.425 * 0.392))
    lift = -atan2(dz, reach) - atan2(0.392 * sin(elbow), 0.425 + 0.392 * cos(elbow))
    fingers = [0.3, -0.45, 0.25, 0.3] + [0.9, 0, 1.3, 1] + [0] * 4 + [0.9, 0, 1.3, 1] * 2
    wrist = pi / 2 - lift - elbow
    if side < 0:
        # The left base faces the opposite way and its elbow bends in reverse.
        return [-pan, -pi - lift, -elbow, pi - wrist, -pi / 2, -pan] + fingers
    return [pan, lift, elbow, wrist, pi / 2, pan] + fingers


class ScriptPolicy(S0Controller):
    @property
    def manifest(self):
        return ControllerManifest(
            name="shape_placement_slide",
            robot_id="ur5e_wuji2",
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
        if len(names) != 52 or names[0] != "left_shoulder_pan" or names[26] != "right_shoulder_pan":
            raise ValueError("Expected left / right 26-DoF actuator layout")
        self.arms = None

    def _arm(self, i, q):
        s = 2 * i - 1
        base_xy = self.rig.base_xy("left" if i == 0 else "right")

        def move(a, b, n):
            for t in np.linspace(0, 1, n + 1)[1:]:
                u = t * t * (3 - 2 * t)
                yield (1 - u) * np.array(a) + u * np.array(b)

        def line(a, b, n):
            for pos in move(a, b, n):
                yield point(s, base_xy, *pos)

        # Keep the wrists clear of each other in the shared centre workspace.
        for _ in range(150 * i):
            yield q
        for name, y in zip((("star", "cross"), ("triangle", "hexagon"))[i], [0.155, 0.005]):
            x0, y0 = self.poses[name]["pos"][:2]
            if name in ("cross", "hexagon"):
                x0 += s * 0.032
                above = [x0 + s * 0.038, y0, 0.11]
                edge = [x0 + s * 0.038, y0, 0.058]
                pushed = [x0 - s * 0.073, y0, 0.058]
                yield from move(q, point(s, base_xy, *above), 85)
                yield from line(above, edge, 35)
                yield from line(edge, pushed, 52)
                yield from line(pushed, [*pushed[:2], 0.095], 35)
                q = point(s, base_xy, *pushed[:2], 0.095)
                x0, y0 = self.poses[name]["pos"][:2]
            start = [x0, y0, 0.085]
            yield from move(q, point(s, base_xy, *start), 85)
            # Stop the hexagon 3 mm earlier to avoid twisting it against the opposite rim.
            stop = 0.067 if name == "hexagon" else 0.064
            a = start
            for b, n in [
                ([x0, y0, 0.004], 45),
                ([x0, y0, 0.004], 12),
                ([s * stop, y, 0.004], 75),
                ([s * 0.075, y, 0.004], 20),
                ([s * 0.075, y, 0.085], 42),
            ]:
                yield from line(a, b, n)
                a = b
            q = point(s, base_xy, *a)
        parked = point(s, base_xy, s * 0.31, 0.065, 0.117)
        yield from move(q, parked, 72)
        while True:
            yield parked

    def act(self, obs):
        q = obs.proprio["robot_qpos"]
        if len(q) != 52:
            raise ValueError("Incomplete dual-arm joint state")
        if self.arms is None:
            self.arms = [self._arm(0, q[:26]), self._arm(1, q[26:])]
        self.poses = obs.object_state["object_poses"]
        return ActionCmd(
            mode="absolute_qpos", joint_targets=np.concatenate([next(a) for a in self.arms]).tolist()
        )
