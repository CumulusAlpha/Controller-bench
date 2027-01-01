"""Scan a label with the optical axis of a handheld reader."""

from math import acos, degrees, radians
from typing import ClassVar

import numpy as np

from controller_bench.core.registry import register_functional_checker
from controller_bench.tasks import register_task
from tracks.track5_functional.kitchen import (
    AMBER,
    CLEAR,
    GRAPHITE,
    TEAL,
    WHITE,
    KitchenTask,
    body,
    observed,
    part,
    rotation,
    surface,
    tube,
)


def optics(state, p):
    b, s = (state.object_poses[k] for k in ("bottle", "scanner"))
    rb, rs = rotation(b), rotation(s)
    centre = b.pos + rb @ p["label"]
    lens = s.pos + rs @ p["lens"]
    # Score on the original front projection, independent of the curvature of the print.
    offset = rb.T @ (lens - centre)
    ray = rb.T @ (-rs[:, 0])
    angle = acos(float(np.clip(-ray[0], -1, 1)))
    distance = -offset[0] / ray[0] if ray[0] < -1e-8 else -1.0
    hit = offset + ray * distance
    aligned = (
        p["near_m"] <= distance <= p["far_m"]
        and angle <= p["angle_rad"]
        and abs(hit[1]) <= p["half_width_m"]
        and abs(hit[2]) <= p["half_height_m"]
    )
    clear = min(
        pose.pos[2] - r * np.linalg.norm(rot[2, :2])
        for pose, rot, r in [(b, rb, p["bottle_radius"]), (s, rs, p["foot_radius"])]
    )
    return {
        "angle_deg": degrees(angle),
        "range_mm": distance * 1000,
        "aligned": bool(aligned),
        "raised": bool(clear >= p["clearance_m"]),
        "clearance_mm": clear * 1000,
    }


@register_functional_checker("bottle_scanning_geometry")
def facing(state, episode):
    if not observed(state, ["bottle", "scanner"], []):
        return False
    m = optics(state, episode.prompt.functional_checker_params)
    return m["raised"] and m["aligned"]


@register_task
class BottleScanningTask(KitchenTask):
    task_id = "bottle_scanning"
    available_skills = (task_id,)
    hold_steps = 16
    checks: ClassVar[dict[str, tuple[str, str]]] = {
        "left": ("left", "bottle"),
        "right": ("right", "scanner"),
        "bottle_down": ("bottle", "bench_table"),
        "scanner_down": ("scanner", "bench_table"),
    }
    stages = ("both", "lifted", "ready")
    metrics = ("both", "lifted", "angle_deg", "range_mm", "aligned", "clearance_mm")
    instruction = "Pick up the bottle with your left hand and the barcode reader with your right. Aim at the printed bars and hold both off the table until scanned."

    def layout(self, rng):
        aqua = [0.35, 0.81, 0.92, 0.22]
        red = [1, 0.11, 0.09, 1]
        bottle = [
            part("base", [0, 0, 0.066], [0.032, 0.066], CLEAR, 1, "cylinder"),
            surface("pet", "bottle", [0, 0, 0], aqua),
            part("shoulder", [0, 0, 0.141], [0.026, 0.010], CLEAR, 0.08, "cylinder"),
            part("grip", [0, 0, 0.162], [0.014, 0.015], CLEAR, 0.1, "cylinder"),
            part("cap", [0, 0, 0.179], [0.017, 0.009], TEAL, 0.08, "cylinder"),
            surface("label", "label", [0, 0, 0.093], WHITE),
            surface("barcode", "barcode", [0, 0, 0.093], [0.025, 0.032, 0.04, 1]),
        ]
        gun = [
            part("base", [0.006, 0, 0.008], [0.025, 0.017, 0.008], CLEAR, 0.24),
            surface("foot", "rubber", [0, 0, 0], GRAPHITE),
            tube("handle", [0.011, 0, 0.016], [-0.007, 0, 0.097], 0.016, GRAPHITE, 0.35),
            tube("trigger", [-0.020, 0, 0.069], [-0.028, 0, 0.09], 0.007, AMBER),
            part("grip", [-0.006, 0, 0.110], [0.053, 0.025, 0.018], CLEAR, 0.5),
            surface("head", "reader", [0, 0, 0], GRAPHITE),
            part("lens", [-0.061, 0, 0.111], [0.002, 0.022, 0.011], red, 0.02),
            part("led", [0.019, 0, 0.132], [0.007, 0.01, 0.001], TEAL, 0),
        ]
        objects = [
            body("bottle", [-0.195, 0.02 + rng.uniform(-0.005, 0.005), 0.0002], 0.095, bottle),
            body("scanner", [0.195, 0.12 + rng.uniform(-0.005, 0.005), 0.0002], 0.105, gun),
        ]
        return (
            objects,
            [],
            [-0.12, 0.07, 0.065],
            {
                "label": [0.0335, 0, 0.093],
                "lens": [-0.063, 0, 0.111],
                "near_m": 0.08,
                "far_m": 0.20,
                "angle_rad": radians(15),
                "half_width_m": 0.020,
                "half_height_m": 0.024,
                "clearance_m": 0.002,
                "bottle_radius": 0.032,
                "foot_radius": 0.036,
            },
        )

    def measure(self, state, ep, c):
        m = optics(state, ep.prompt.functional_checker_params)
        both = c["left"] and c["right"]
        lifted = both and m["raised"] and not c["bottle_down"] and not c["scanner_down"]
        return dict(**m, both=both, lifted=lifted, ready=lifted and m["aligned"])
