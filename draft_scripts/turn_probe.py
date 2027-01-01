"""Diagnostic-only virtual tool fixture. Never applied to a benchmark agent."""

from math import pi

import numpy as np
from scipy.spatial.transform import Rotation

from tracks.track4_language_atomic.turn_task import rotation


def ramp(time, start, duration):
    t = min(1.0, max(0.0, (time - start) / duration))
    return t * t * (3 - 2 * t)


class ToolGuide:
    def __init__(self, sim, scene):
        self.sim = sim
        tool, rotor = scene.objects
        self.name = tool.name
        self.key = self.name == "key"
        self.start = tool.initial_pose
        self.origin = np.array(rotor.initial_pose.pos)
        self.frame = rotation(rotor.initial_pose)
        self.mass = tool.mass
        self.center = sim.backend.get_body_ipos()[sim.backend.get_body_id(self.name)]
        self.t = 0.0
        self.inertia = np.array(
            [2.19e-6, 2.42e-6, 2.39e-7] if self.key else [1.911e-4, 1.912e-4, 4.576e-6]
        )
        self.qs, self.vs = sim._object_free_slices[self.name]
        self.prev = None

    def target(self, t):
        if not self.key:
            angle = 4.4 * pi * ramp(t, 0.5, 4.4)
            return self.origin + [
                0,
                0,
                0.00242 - 0.00125 * angle / (2 * pi),
            ], self.frame * Rotation.from_euler("z", -angle)
        upright = rotation(self.start)
        tilt = (upright.inv() * self.frame).as_rotvec()
        orient = upright * Rotation.from_rotvec(tilt * ramp(t, 0.85, 1.1))
        pos = np.array(self.start.pos) + [0, 0, 0.056 * ramp(t, 0.3, 0.6)]
        pos += (self.origin + [0, -0.041, 0] - pos) * ramp(t, 0.85, 1.15)
        pos[1] += 0.0405 * ramp(t, 2.2, 0.85)
        return pos, orient * Rotation.from_euler("z", -1.68 * ramp(t, 3.35, 1.65))

    def advance(self):
        self.t += self.sim.sim_dt
        p, r = self.target(self.t)
        sv = self.sim.backend.get_state_views()
        q = sv["qpos"][0, self.qs : self.qs + 7].numpy()
        v = sv["qvel"][0, self.vs : self.vs + 6].numpy()
        rot = Rotation.from_quat(np.roll(q[3:], -1))
        offset = rot.apply(self.center)
        desired = p + r.apply(self.center)
        omega = rot.apply(v[3:])
        velocity = v[:3] + np.cross(omega, offset)
        linear = angular = np.zeros(3)
        if self.prev is not None:
            last, ori = self.prev
            linear = (desired - last) / self.sim.sim_dt
            angular = (r * ori.inv()).as_rotvec() / self.sim.sim_dt
        self.prev = desired, r
        gain = 150.0
        force = self.mass * (
            gain**2 * (desired - q[:3] - offset)
            + 1.6 * gain * (linear - velocity)
            + [0, 0, 9.81]
        )
        alpha = gain**2 * (r * rot.inv()).as_rotvec() + 1.6 * gain * (angular - omega)
        torque = rot.apply(self.inertia * rot.inv().apply(alpha)) + np.cross(
            offset, force
        )
        self.sim.apply_external_force(self.name, force.tolist(), torque.tolist())
