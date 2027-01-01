"""Turn a passive cross handle and meter Wuji Bench D04-2 water into its glass."""

from math import acos, atan2, cos, degrees, dist, pi, radians, sin, sqrt, tan
from typing import ClassVar

import numpy as np

from controller_bench.core.registry import (
    load_robot_config,
    register_functional_checker,
)
from controller_bench.core.types import PassiveHinge
from controller_bench.runtime import CapabilityManager
from controller_bench.tasks import register_task
from controller_bench.tasks.kitchen import (
    CLEAR,
    GRAPHITE,
    BASE_Z,
    STEEL,
    TEAL,
    KitchenTask,
    body,
    observed,
    part,
    rotation,
    stable,
    surface,
    tilt,
    tube,
)

RADIUS, HEIGHT, WALL, BOTTOM = 0.0285, 0.120, 0.003, 0.004
TARGET_ML = 150.0


BASE_Y_OFFSET = -0.46
THUMB_UP = [-0.30, -0.433, -0.156, 0.0]


def side_arm(rig, side, x, y, z):
    """UR5e elbow-up branch for an inward-facing palm, +Y reach and +Z thumb.

    The target is the Wuji mount in table coordinates. The last wrist offset
    points down, and the flange extends 100 mm toward the table interior.
    """
    s = -1 if side == "left" else 1
    bx, by = rig.base_xy(side)
    dx, dy = x - bx, y - (by + BASE_Y_OFFSET) - 0.1
    dz = z - BASE_Z + 0.1 - 0.163
    r = s * sqrt(dx * dx + dy * dy - 0.134**2)
    yaw = atan2(dy, dx) - atan2(0.134, r)
    elbow = s * acos((r * r + dz * dz - 0.425**2 - 0.392**2) / (2 * 0.425 * 0.392))
    lift = -atan2(dz, r) - atan2(0.392 * sin(elbow), 0.425 + 0.392 * cos(elbow))
    return [yaw - s * pi / 2, lift, elbow, -lift - elbow, yaw, s * pi / 2]


def initial_joints(rig):
    fingers = THUMB_UP + [0.12, 0, 0.24, 0.18] * 4
    return (
        side_arm(rig, "left", -0.29, -0.07, 0.14)
        + fingers
        + side_arm(rig, "right", 0.30, -0.07, 0.16)
        + fingers
    )


def glass(xyz):
    """Plain D04-2 glass with an open collision shell and rounded rim."""
    parts = [
        part("base", [0, 0, BOTTOM / 2], [RADIUS + WALL, BOTTOM / 2], CLEAR, 0.1, "cylinder"),
        surface("glass", "d04_2_cup", [0, 0, 0], [0.37, 0.68, 0.78, 0.17]),
    ]
    edge = [0.27, 0.58, 0.67, 0.70]
    for i in range(48):
        a = i * pi / 24
        r = RADIUS + WALL / 2
        parts.append(
            part(
                f"wall{i}",
                [r * cos(a), r * sin(a), (HEIGHT + BOTTOM) / 2],
                [WALL / 2, (RADIUS + WALL) * tan(pi / 48), (HEIGHT - BOTTOM) / 2],
                CLEAR,
                0.9 / 48,
                yaw=a,
            )
        )
        for key, z, rad, size, color in [
            ("rim", 0.1185, 0.0305, 0.0014, edge),
            ("foot", 0.003, 0.0305, 0.0017, edge),
        ]:
            b = a + pi / 24
            parts.append(
                tube(
                    f"{key}{i}",
                    [rad * cos(a), rad * sin(a), z],
                    [rad * cos(b), rad * sin(b), z],
                    size,
                    color,
                    0,
                )
            )
    return body("cup", xyz, 0.094, parts, 0.38)


def handwheel():
    parts = [
        tube("horizontal", [0, -0.056, 0], [0, 0.056, 0], 0.008, STEEL),
        tube("vertical", [0, 0, -0.056], [0, 0, 0.056], 0.008, STEEL),
    ]
    for i, pos in enumerate(([0, 0.056, 0], [0, -0.056, 0], [0, 0, 0.056], [0, 0, -0.056])):
        parts.append(part(f"knob{i}", pos, [0.011], STEEL, 0.012, "sphere"))
    for key, x, r, h, color in [
        ("hub", 0, 0.018, 0.016, STEEL),
        ("inset", 0.016, 0.014, 0.001, GRAPHITE),
        ("cap", 0.017, 0.011, 0.001, TEAL),
    ]:
        g = part(key, [x, 0, 0], [r, h], color, 0.02 if key == "hub" else 0, "cylinder")
        g.pose.quat_wxyz = [cos(pi / 4), 0, sin(pi / 4), 0]
        parts.append(g)
    parts.append(part("pointer", [0.018, 0, 0.006], [0.0004, 0.001, 0.004], [1, 1, 1, 1], 0))
    valve = body("valve", [0.180, 0.045, 0.119], 0.09, parts)
    valve.hinge = PassiveHinge(axis=(1, 0, 0), travel_rad=1.04, damping=0.038, friction_nm=0.025)
    return valve


def flow(angle, p):
    aperture = (angle - p["deadband_rad"]) / (p["full_rad"] - p["deadband_rad"])
    return p["flow"] * max(0.0, min(1.0, aperture))


def geometry(state, p):
    cup = state.object_poses["cup"]
    mouth = cup.pos + rotation(cup)[:, 2] * p["height"]
    offset = dist(mouth[:2], p["nozzle"][:2])
    angle = tilt(cup)
    wheel = rotation(state.object_poses["valve"])
    opening = atan2(wheel[2, 1], wheel[2, 2])
    upright = angle <= p["tilt_rad"]
    aligned = bool(upright and offset <= p["offset_m"] and mouth[2] < p["nozzle"][2])
    return {
        "offset_mm": offset * 1000,
        "valve_deg": degrees(opening),
        "tilt_deg": degrees(angle),
        "aligned": aligned,
        "flow_ml_s": flow(opening, p),
        "steady": upright and stable(state, "cup", p),
    }


@register_functional_checker("water_filling_geometry")
def closed_upright(state, episode):
    if not observed(state, ["cup", "valve"], ["cup"]):
        return False
    m = geometry(state, episode.prompt.functional_checker_params)
    return m["aligned"] and m["steady"] and m["flow_ml_s"] == 0


class CupWater(CapabilityManager):
    """Couple MLS-MPM to the free cup at the rigid-body timestep, in the emitter frame."""

    capability_name = "cup_water"

    def reset(self, env_ids=None, seed=None):
        try:
            import warp as wp
            from wuji_bench.assets.generated_code import d04_2
            from wuji_bench.runtime.water import Water
        except ImportError as exc:
            raise RuntimeError(
                "Install water dependencies with uv pip install -e thirdparty/wuji-bench 'warp-lang>=1.10'"
            ) from exc

        if (d04_2.RADIUS, d04_2.HEIGHT, d04_2.WALL, d04_2.BOTTOM) != (RADIUS, HEIGHT, WALL, BOTTOM):
            raise ValueError("Wuji Bench D04-2 fluid boundary does not match the glass")

        self.sim = self.runtime.env.sim
        backend = self.sim.backend
        self.cup = backend.model.get_link("cup")
        self.valve = backend.model.get_joint("valve_hinge")
        self.p = self.episode.prompt.functional_checker_params
        self.shift = d04_2.NOZZLE - self.p["nozzle"]
        capacity = self.episode.max_episode_steps * self.sim.control_dt * self.p["flow"]
        self.water = Water(capacity, device="cuda:0" if wp.is_cuda_available() else "cpu")
        self.flowing = self.filled_at_close = False
        self.linear, self.omega, self.load = np.zeros(3), np.zeros(3), np.zeros(6)
        self.points = np.empty((0, 3), dtype="f")
        if self.advance not in self.sim.before_substep:
            self.sim.before_substep.append(self.advance)

    def advance(self):
        data = self.sim.backend.data
        rate = flow(float(self.valve.get_dof_pos(data).item()), self.p)
        if not rate and not self.water.count:
            return
        pose = self.cup.get_pose(data).reshape(7).copy()
        pose[:3] += self.shift
        self.linear += 0.2 * (self.cup.get_linear_velocity(data).reshape(3) - self.linear)
        self.omega += 0.2 * (self.cup.get_angular_velocity(data).reshape(3) - self.omega)
        self.load = self.water.step(self.sim.sim_dt, rate, pose, self.linear, self.omega)
        self.sim.apply_external_force("cup", self.load[:3].tolist(), self.load[3:].tolist())

    def extract_signals(self, state):
        from wuji_bench.tasks.d04_2_faucet import volumes

        if not observed(state, ["cup", "valve"], ["cup"]):
            return {}
        self.points = self.water.points() - self.shift if self.water.count else self.points
        if not np.isfinite(self.points).all() or not np.isfinite(self.load).all():
            return {}
        cup = state.object_poses["cup"]
        q = np.r_[cup.pos, np.roll(cup.quat_wxyz, -1)]
        captured, incoming, spill = volumes(q, self.points)
        flowing = geometry(state, self.p)["flow_ml_s"] > 0
        return self.meter(captured, incoming, spill, flowing)

    def meter(self, captured, incoming, spill, flowing):
        p = self.p
        filled = abs(captured - p["target_ml"]) <= p["tol_ml"]
        if flowing:
            self.filled_at_close = False
        elif self.flowing:
            self.filled_at_close = filled
        self.flowing = flowing
        return {
            "cup_ml": captured,
            "incoming_ml": incoming,
            "spill_ml": spill,
            "water_load_n": -self.load[2],
            "filled": filled,
            "filled_at_close": self.filled_at_close,
            "excess_spill": spill > p["spill_limit"],
            "overfill": captured > p["target_ml"] + p["tol_ml"],
        }

    def close(self):
        if hasattr(self, "sim") and self.advance in self.sim.before_substep:
            self.sim.before_substep.remove(self.advance)
        self.water = None


@register_task
class WaterFillingTask(KitchenTask):
    task_id = "water_filling"
    available_skills = (task_id,)
    capabilities = (CupWater,)
    fixture = "assets/tools/mjcf/water_filling.xml"
    speeds = ("cup",)
    checks: ClassVar[dict[str, tuple[str, str]]] = {"left": ("left", "cup"), "right": ("right", "valve")}
    stages = ("positioned", "opened", "filled")
    metrics = (
        *stages,
        "shut",
        "filled_at_close",
        "tilt_deg",
        "offset_mm",
        "valve_deg",
        "aligned",
        "cup_ml",
        "incoming_ml",
        "spill_ml",
        "flow_ml_s",
        "water_load_n",
        "steady",
    )
    failures = ("excess_spill", "overfill")
    budget = 620
    base_y_offset = BASE_Y_OFFSET
    contact_digits: ClassVar[dict[str, int]] = {"left": 2, "right": 1}
    instruction = (
        "Hold the glass under the spout with your left hand. With your right hand, turn the "
        "side-mounted cross handle by drawing the upper spoke toward you to dispense 150 mL, "
        "then turn it back to shut off the tap. Keep the glass upright and steady. Face your "
        "left palm toward the glass and your right palm toward the wheel, with both thumbs up."
    )

    def build_episode(self, track, *, seed=0, demo_video_path=None):
        ep = super().build_episode(track, seed=seed, demo_video_path=demo_video_path)
        rig = load_robot_config(ep.scene.robot_id, hand_mode=ep.scene.hand_mode).bimanual
        ep.scene.initial_robot_qpos = initial_joints(rig)
        return ep

    def layout(self, rng):
        cup = glass([-0.18, 0.062 + rng.uniform(-0.003, 0.003), 0.0002])
        nozzle = [-0.055, 0.045, 0.218]
        return (
            [cup, handwheel()],
            [],
            [*nozzle[:2], 0],
            {
                "nozzle": nozzle,
                "height": HEIGHT,
                "radius": RADIUS,
                "floor": BOTTOM,
                "tilt_rad": radians(5),
                "offset_m": 0.018,
                "deadband_rad": 0.045,
                "full_rad": 0.94,
                "flow": 58.0,
                "target_ml": TARGET_ML,
                "tol_ml": 10.0,
                "spill_limit": 5.0,
                "speed_m_s": 0.015,
                "spin_rad_s": 0.25,
            },
        )

    def reset(self, *, seed):
        super().reset(seed=seed)
        self.flowing = self.opened = self.shut = False

    def measure(self, state, ep, c):
        m = geometry(state, ep.prompt.functional_checker_params)
        flowing = m["flow_ml_s"] > 0
        held = c["left"]
        positioned = held and m["aligned"]
        if flowing and not self.flowing:
            self.opened = positioned and c["right"]
            self.shut = False
        if not held:
            self.opened = self.shut = False
        if self.flowing and not flowing:
            self.shut = self.opened and c["right"]
        self.flowing = flowing
        return dict(
            **m,
            positioned=positioned,
            opened=self.opened,
            shut=self.shut,
            ready=self.shut and positioned and not flowing and m["steady"],
        )

    def success(self, s):
        return s["ready"] and s["filled_at_close"] and s["filled"] and s["incoming_ml"] == 0

    def run_reward(self, evaluation, episode, control_dt):
        super().run_reward(evaluation, episode, control_dt)
        evaluation.score("shut", lambda s: s["shut"] and s["filled_at_close"], 20)
