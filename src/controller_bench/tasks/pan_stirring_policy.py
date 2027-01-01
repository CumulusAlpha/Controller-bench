from math import cos, pi, sin

import numpy as np

from controller_bench.tasks.kitchen_policy import KitchenPolicy
from controller_bench.tasks.pan_stirring import PAN_GRIP, TURNER_GRIP


class ScriptPolicy(KitchenPolicy):
    skill = "pan_stirring"

    def handles(self):
        pan = np.array(self.poses["pan"]["pos"])
        self.centre = pan[:2]
        return [pan + PAN_GRIP, np.array(self.poses["spatula"]["pos"]) + TURNER_GRIP]

    def perform(self, start):
        pos = start.copy()
        for a in np.linspace(0, 2.35 * pi, 330):
            tip = np.array(self.poses["spatula"]["pos"])
            goal = self.centre + [0.055 * cos(a), 0.055 * sin(a)]
            pos[1, :2] += np.clip((goal - tip[:2]) * 0.15, -0.0026, 0.0026)
            pos[1, :2] = np.clip(pos[1, :2], self.centre + [0.075, -0.09], self.centre + [0.25, 0.09])
            yield self.joints(pos)
