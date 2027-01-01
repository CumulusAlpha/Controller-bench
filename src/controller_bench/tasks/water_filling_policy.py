"""Operate the glass and wheel with palms facing in and both thumbs pointing up."""

import numpy as np

from controller_bench.tasks.kitchen_policy import KitchenPolicy, move
from controller_bench.tasks.water_filling import THUMB_UP, side_arm


class ScriptPolicy(KitchenPolicy):
    skill = "water_filling"

    def run(self, q):
        x, y, _ = self.poses["cup"]["pos"]
        vx, vy, vz = self.poses["valve"]["pos"]

        def joints(p):
            # Left mount in table coordinates, right mount relative to the wheel.
            lx, ly, lz, grip = p[:4]
            dx, dy, dz = p[4:7]
            index_mcp, index_pip, index_dip, middle_mcp, middle_pip = p[7:]
            left = side_arm(self.rig, "left", lx, ly, lz) + THUMB_UP
            left += [0.24 * grip, 0, 0.62 * grip, 0.5 * grip] * 3 + [
                0.05 * grip,
                0,
                0.46 * grip,
                0.25 * grip,
            ]
            right = side_arm(self.rig, "right", vx + dx, vy + dy, vz + dz) + THUMB_UP
            right += [index_mcp, 0, index_pip, index_dip] + [middle_mcp, 0, middle_pip, 0.25]
            right += [0.10, 0, 0.21, 0.15] * 2
            return np.array(left + right)

        rest = [0.085, -0.14, 0.01, 0.15, 0.42, 0.3, 0.1, 0.21]
        start = [x - 0.09, y - 0.13, 0.070, 0.20, *rest]
        yield from move(q, joints(start), 85)

        hold = [-0.098, 0.045 - 0.13, 0.070, 1.03]
        work = [0.056, -0.14, 0.01]
        released = [*hold, 0.067, -0.14, 0.015, 0.16, 0.3, 0.25, 0.1, 0.21]
        close_fingers = [0.12, 0.32, 0.3, 0.22, 0.52]
        for steps, end in [
            # Establish contact with the cup and slide it under the spout.
            (70, [x - 0.048, y - 0.13, 0.070, 0.20, *rest]),
            (40, [x - 0.048, y - 0.13, 0.070, 1.0, *rest]),
            (75, [*hold, *work, 0.23, 0.65, 0.35, 0.1, 0.21]),
            # Curl the index against the top spoke with the right wrist fixed.
            (40, [*hold, *work, 0.75, 1.6, 0.9, 0.1, 0.21]),
            (25, released),
            (94, released),
            # Approach the rear spoke from above, then press with the middle finger.
            (20, [*hold, 0.063, -0.135, 0.052, 0.12, 0.32, 0.3, 0.16, 0.32]),
            (20, [*hold, 0.033, -0.135, 0.052, *close_fingers]),
            (30, [*hold, 0.033, -0.135, -0.012, *close_fingers]),
            (25, [*hold, 0.070, -0.135, 0.03, 0.12, 0.32, 0.3, 0.15, 0.32]),
        ]:
            for pos in move(start, end, steps):
                yield joints(pos)
            start = end
        while True:
            yield joints(start)
