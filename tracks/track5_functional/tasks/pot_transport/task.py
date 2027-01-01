"""Carry a level pot with both grips and set it on the target."""

from math import degrees, dist, pi, radians, sin
from typing import ClassVar

from controller_bench.core.registry import register_functional_checker
from controller_bench.tasks import register_task
from tracks.track5_functional.kitchen import (
    CLEAR,
    GRAPHITE,
    STEEL,
    TEAL,
    KitchenTask,
    body,
    grip,
    observed,
    part,
    prop,
    stable,
    surface,
    tilt,
    vessel,
)


@register_functional_checker("pot_transport_geometry")
def placed(state, episode):
    if not observed(state, ["pot"], ["pot"]):
        return False
    p = episode.prompt.functional_checker_params
    pot = state.object_poses["pot"]
    return (
        dist(pot.pos[:2], p["target_xy"]) <= p["tol_m"]
        and abs(pot.pos[2]) <= p["gap_m"]
        and tilt(pot) <= p["tilt_rad"]
        and stable(state, "pot", p)
    )


@register_task
class PotTransportTask(KitchenTask):
    task_id = "pot_transport"
    available_skills = (task_id,)
    speeds = ("pot",)
    checks: ClassVar[dict[str, tuple[str, str]]] = {
        "left": ("left", "pot_left"),
        "right": ("right", "pot_right"),
        "supported": ("pot_base", "bench_table"),
    }
    stages = ("both", "lifted", "delivered")
    metrics = (*stages, "tilt_deg", "height_mm", "error_mm")
    instruction = "Grasp both pot handles, lift and carry the pot level to the teal circle. Set it down steadily in the centre."

    def layout(self, rng):
        parts = vessel(0.095, 0.107, GRAPHITE)
        for s, key in [(-1, "left"), (1, "right")]:
            parts.extend(
                [
                    grip(key, s * 0.17, 0.098, CLEAR),
                    surface(key + "_handle", "wood", [s * 0.17, 0, 0.098], GRAPHITE, pi if s < 0 else 0),
                    # End the neck halfway through the 95–99 mm wall to avoid a coplanar inner face.
                    part(key + "_neck", [s * 0.105, 0, 0.098], [0.008, 0.011, 0.009], STEEL, 0.08),
                ]
            )
        pot = body("pot", [rng.uniform(-0.004, 0.004), rng.uniform(-0.061, -0.053), 0.0002], 0.21, parts)
        target = [0, 0.158]
        props = [
            prop("target", [*target, 0.0001], [0.119, 0.0001], TEAL, "cylinder", True),
            prop("centre", [*target, 0.00035], [0.099, 0.0001], [0.7, 0.86, 0.84, 1], "cylinder", True),
        ]
        return (
            [pot],
            props,
            [*target, 0],
            {
                "target_xy": target,
                "tol_m": 0.02,
                "lift_m": 0.03,
                "radius_m": 0.099,
                "gap_m": 0.002,
                "tilt_rad": radians(5),
                "speed_m_s": 0.015,
                "spin_rad_s": 0.25,
            },
        )

    def reset(self, *, seed):
        super().reset(seed=seed)
        self.lifted = self.delivered = False
        self.in_transit = False
        self.valid_carry = False

    def measure(self, state, ep, c):
        p = ep.prompt.functional_checker_params
        pot = state.object_poses["pot"]
        angle = tilt(pot)
        h = pot.pos[2] - p["radius_m"] * sin(angle)
        error = dist(pot.pos[:2], p["target_xy"])
        both = c["left"] and c["right"]
        if c["supported"]:
            self.delivered = (
                (self.delivered or self.lifted) and error <= p["tol_m"] and angle <= p["tilt_rad"]
            )
            self.in_transit = self.lifted = False
        else:
            if not self.in_transit:
                self.valid_carry = error > p["tol_m"]
                self.in_transit = True
            self.valid_carry &= both and angle <= p["tilt_rad"]
            self.delivered = False
            self.lifted = self.valid_carry and (self.lifted or (h >= p["lift_m"] and error > p["tol_m"]))
        return {
            "both": both,
            "lifted": self.lifted,
            "delivered": self.delivered,
            "height_mm": h * 1000,
            "error_mm": error * 1000,
            "tilt_deg": degrees(angle),
            "ready": self.delivered and placed(state, ep),
        }
