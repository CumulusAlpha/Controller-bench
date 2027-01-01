"""Hold the skillet while a free spatula sweeps real ingredients around its floor."""

from math import atan2, cos, degrees, dist, hypot, pi, radians, sin
from typing import ClassVar

import numpy as np

from controller_bench.core.registry import register_functional_checker
from controller_bench.tasks import register_task
from tracks.track5_functional.kitchen import (
    AMBER,
    CLEAR,
    STEEL,
    KitchenTask,
    body,
    observed,
    part,
    rotation,
    surface,
    tilt,
    tube,
    vessel,
)

FOOD = ("carrot", "pepper", "zucchini")
CERAMIC = [0.66, 0.606, 0.542, 1]
PAN_GRIP = (-0.218, 0, 0.067)
TURNER_SLOPE = radians(35)


def turner_axis(distance):
    """Point in metres along the straight shaft, measured from the blade shoulder."""
    return [0.012 + distance * cos(TURNER_SLOPE), 0, 0.004 + distance * sin(TURNER_SLOPE)]


TURNER_GRIP = turner_axis(0.200)


def wooden_handle(centre, slope):
    """Orient the wood, sleeve and both collision boxes along the same rising axis."""
    c, s = cos(slope / 2), sin(slope / 2)
    quat = [c, 0, -s, 0] if centre[0] > 0 else [0, s, 0, c]
    sleeve = np.array(centre) - 0.080 * np.array([np.sign(centre[0]) * cos(slope), 0, sin(slope)])
    parts = [
        part("grip", centre, [0.070, 0.012, 0.012], CLEAR, 0.24),
        part("collar", sleeve, [0.007, 0.010, 0.010], CLEAR, 0.04),
        surface("handle", "beech", centre, [0.735, 0.515, 0.381, 1]),
        surface("grain", "grain", centre, [0.634, 0.415, 0.297, 1]),
        surface("ferrule", "ferrule", centre, STEEL),
    ]
    for g in parts:
        g.pose.quat_wxyz = quat
    return parts


def geometry(state, p):
    pan = state.object_poses["pan"]
    r = rotation(pan)
    pos = np.array(pan.pos)
    blade = state.object_poses["spatula"]
    local = r.T @ (blade.pos + rotation(blade) @ p["blade_centre"] - pos)
    radius = hypot(*local[:2])
    offset = dist(pos, p["origin"])
    angle = tilt(pan)
    inside = p["inner"] <= radius <= p["outer"] and p["floor"] <= local[2] <= p["rim"]
    fixed = offset <= p["shift"] and angle <= p["tilt_rad"]
    return {
        "in_pan": bool(inside),
        "fixed": fixed,
        "radius_mm": radius * 1000,
        "depth_mm": local[2] * 1000,
        "tilt_deg": degrees(angle),
        "shift_mm": offset * 1000,
        "azimuth": atan2(local[1], local[0]),
    }


@register_functional_checker("pan_stirring_geometry")
def stirring(state, episode):
    if not observed(state, ["pan", "spatula", *FOOD], []):
        return False
    m = geometry(state, episode.prompt.functional_checker_params)
    p = episode.prompt.functional_checker_params
    initial = {o.name: o.initial_pose.pos for o in episode.scene.objects}
    shifted = sum(dist(initial[n][:2], state.object_poses[n].pos[:2]) >= p["push_m"] for n in FOOD)
    return m["in_pan"] and m["fixed"] and shifted >= p["count"]


@register_task
class PanStirringTask(KitchenTask):
    task_id = "pan_stirring"
    available_skills = (task_id,)
    hold_steps = 1
    budget = 650
    contact_digits: ClassVar[dict[str, int]] = {"left": 1, "right": 2}
    checks: ClassVar[dict[str, tuple[str, str]]] = dict(
        left=("left", "pan_grip"),
        right=("right", "spatula_grip"),
        **{n: ("spatula_blade", n + "_cube") for n in FOOD},
    )
    stages = ("engaged", "halfway", "mixed")
    metrics = (
        *stages,
        "tilt_deg",
        "shift_mm",
        "radius_mm",
        "depth_mm",
        "turn_deg",
        "moved",
        "in_pan",
        "fixed",
    )
    instruction = "Steady the skillet with your left hand. Grasp the spatula in your right and stir a full circle in one direction, moving at least two ingredients."

    def layout(self, rng):
        x, y = rng.uniform(-0.003, 0.003), 0.08 + rng.uniform(-0.004, 0.004)
        parts = [g for g in vessel(0.115, 0.05, CLEAR) if g.contype]
        parts.extend(
            [
                surface("bowl", "skillet", [0, 0, 0], CERAMIC),
                surface("socket", "socket", [0, 0, 0], CERAMIC, pi),
                part("neck", [-0.126, 0, 0.036], [0.008, 0.013, 0.010], CLEAR, 0.04),
                *wooden_handle(PAN_GRIP, radians(17)),
            ]
        )
        pan = body("pan", [x, y, 0.0002], 0.86, parts, 0.22)
        parts = [
            part("blade", [-0.005, 0, 0.004], [0.029, 0.027, 0.004], CLEAR, 0.95),
            surface("silicone", "slotted_turner", [0, 0, 0], [0.13, 0.16, 0.17, 1]),
            tube("shaft", turner_axis(0.012), turner_axis(0.113), 0.006, CLEAR, 0.11),
            *wooden_handle(TURNER_GRIP, TURNER_SLOPE),
        ]
        # Rest the blade farther in so the straight shaft clears the rim.
        spatula = body("spatula", [x + 0.031, y, 0.0065], 0.083, parts, 0.65)
        objects = [pan, spatula]
        for name, a, color in zip(
            FOOD, [1.2, 2.8, 4.44], [AMBER, [0.86, 0.15, 0.12, 1], [0.24, 0.69, 0.22, 1]]
        ):
            xyz = [x + 0.059 * cos(a), y + 0.059 * sin(a), 0.0185]
            objects.append(body(name, xyz, 0.014, [part("cube", [0, 0, 0], [0.012] * 3, color)], 0.18))
        return (
            objects,
            [],
            [x, y, 0],
            {
                "origin": [x, y, 0],
                "tilt_rad": radians(5),
                "shift": 0.02,
                "blade_centre": [0, 0, 0.004],
                "inner": 0.027,
                "outer": 0.087,
                "floor": 0.006,
                "rim": 0.05,
                "push_m": 0.02,
                "count": 2,
                "max_step_rad": pi / 4,
            },
        )

    def reset(self, *, seed):
        super().reset(seed=seed)
        self.clear_turn()

    def clear_turn(self):
        self.previous = None
        self.sweep = 0.0
        self.touched = {}
        self.moved = set()

    def measure(self, state, ep, c):
        p = ep.prompt.functional_checker_params
        m = geometry(state, p)
        engaged = m["in_pan"] and m["fixed"] and c["left"] and c["right"]
        angle = m["azimuth"]
        if not engaged:
            self.clear_turn()
        else:
            if self.previous is not None:
                delta = (angle - self.previous + pi) % (2 * pi) - pi
                if abs(delta) > p["max_step_rad"]:
                    self.clear_turn()
                elif self.sweep * delta < 0 and abs(delta) > 0.015:
                    self.clear_turn()
                    self.sweep = delta
                else:
                    self.sweep += delta
            self.previous = angle
            pan = state.object_poses["pan"]
            for key in FOOD:
                xy = (rotation(pan).T @ (np.array(state.object_poses[key].pos) - pan.pos))[:2]
                if c[key]:
                    origin = self.touched.setdefault(key, xy)
                    if dist(xy, origin) >= p["push_m"]:
                        self.moved.add(key)
        mixed = len(self.moved) >= p["count"]
        return dict(
            **m,
            engaged=engaged,
            turn_deg=degrees(abs(self.sweep)),
            halfway=abs(self.sweep) >= pi,
            moved=len(self.moved),
            mixed=mixed,
            ready=mixed and abs(self.sweep) >= 2 * pi - 1e-9,
        )
