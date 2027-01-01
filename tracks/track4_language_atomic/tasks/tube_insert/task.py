"""Track 4: stand a horizontal capped 50 ml tube in the requested large opening."""

import xml.etree.ElementTree as ET
from math import acos, atan, cos, hypot, isfinite, pi, radians
from random import Random

import numpy as np
from scipy.spatial.transform import Rotation

from controller_bench.core.registry import REPO_ROOT, register_functional_checker
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import (
    BackgroundSpec,
    EpisodeSpec,
    FullSimState,
    GoalSpec,
    ObjectPart,
    ObjectSpec,
    Pose6D,
    PromptContext,
    SceneSpec,
)
from controller_bench.runtime.base import CapabilityManager
from controller_bench.tasks import BaseTask, register_task
from controller_bench.tasks.base import valid_pose

LAB = "assets/tools/mjcf/tube_lab.xml"
TABLE_Z = 0.774
RADIUS = 0.014
CAP_RADIUS = 0.01754
SHOULDER = 0.103
LENGTH = 0.11965


def _tube(rng):
    # The body frame is on the bottom face. Both rims touch the horizontal plane.
    pitch = atan((CAP_RADIUS - RADIUS) / SHOULDER)
    yaw = rng.uniform(-0.20, 0.20)
    rot = Rotation.from_euler("y", pi / 2 - pitch)
    rot = Rotation.from_euler("z", yaw) * rot
    pose = Pose6D.from_pos_quat_xyzw(
        [rng.uniform(-0.198, -0.158), rng.uniform(0.45, 0.50), TABLE_Z + RADIUS * cos(pitch) + 0.0001],
        rot.as_quat().tolist(),
    )
    parts = []
    for name, r, lo, hi, fraction, color in [
        ("body", RADIUS, 0, SHOULDER, 0.76, [0.83, 0.93, 0.97, 0.19]),
        ("cap", CAP_RADIUS, SHOULDER, LENGTH, 0.24, [0.94, 0.23, 0.045, 1]),
    ]:
        parts.append(
            ObjectPart(
                name=name,
                shape="cylinder",
                size=[r, (hi - lo) / 2],
                pose=Pose6D(pos=[0, 0, (hi + lo) / 2]),
                mass_fraction=fraction,
                rgba=[0, 0, 0, 0],
                contact_time_s=0.002,
            )
        )
        parts.append(
            ObjectPart(
                name=name + "_visual",
                shape="mesh",
                mass_fraction=0,
                mesh_path=f"assets/tools/meshes/dexbiolab/tube_{name}_m.stl",
                contype=0,
                conaffinity=0,
                rgba=color,
            )
        )
    return ObjectSpec(
        name="tube",
        object_id="tube",
        category="centrifuge_tube_50ml",
        geometry_type="cylinder",
        size=[RADIUS, LENGTH / 2],
        initial_pose=pose,
        parts=parts,
        mass=0.018,
        friction=[0.7, 0.002, 0.0001],
    )


def _slot(row, col):
    rack = ET.parse(REPO_ROOT / LAB).find("worldbody/body[@name='tube_rack']")

    def vector(elem, key):
        return np.fromstring(elem.attrib[key], sep=" ")

    center = vector(rack, "pos")
    xy = center + vector(rack.find(f"site[@name='slot_{row}_{col}']"), "pos")
    floor = rack.find("geom[@name='rack_floor']")
    base = center[2] + vector(floor, "pos")[2] + vector(floor, "size")[2]
    rim = rack.find("geom[@name='rim_0_0']")
    return {
        "row": row,
        "column": col,
        "center_xy_m": xy[:2].tolist(),
        "floor_z_m": float(base),
        "plate_z_m": [float(xy[2] - 2 * vector(rim, "size")[2]), float(xy[2])],
        "hole_radius_m": 0.015,
        "hole_sides": 29,
        "tube_radius_m": RADIUS,
        "contact_tol_m": 0.00008,
        "max_bottom_error_m": 0.001,
        "max_tilt_rad": radians(3),
        "max_speed_m_s": 0.015,
        "max_spin_rad_s": 0.25,
    }


def _measure(state: FullSimState, episode: EpisodeSpec):
    pose = state.object_poses.get("tube")
    v = state.object_linvels.get("tube", [])
    w = state.object_angvels.get("tube", [])
    if not valid_pose(pose) or len(v) != 3 or len(w) != 3 or not all(map(isfinite, v + w)):
        return {}
    p = episode.prompt.functional_checker_params
    axis = Rotation.from_quat(np.roll(pose.quat_wxyz, -1)).as_matrix()[:, 2]
    tilt = acos(float(np.clip(axis[2], -1, 1)))
    xyz = np.asarray(pose.pos)
    gap = float(xyz[2] - p["floor_z_m"])
    aligned = False
    m = {
        "bottom_error_m": abs(gap),
        "tilt_rad": tilt,
        "speed_m_s": hypot(*v),
        "spin_rad_s": hypot(*w),
        "dropped": pose.pos[2] < episode.drop_height_m,
    }
    if tilt <= p["max_tilt_rad"]:
        # A tilted cylinder intersects each horizontal face in an ellipse.
        # Test its support in the outward normal of every actual polygon edge.
        slope = axis[:2] / axis[2]
        n = p["hole_sides"]
        angles = (np.arange(n) * 2 + 1) * (pi / n)
        normals = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        radii = p["tube_radius_m"] * np.sqrt(1 + (normals @ slope) ** 2)
        z = np.asarray(p["plate_z_m"]) - xyz[2]
        offsets = xyz[:2] - p["center_xy_m"] + np.outer(z, slope)
        clearance = p["hole_radius_m"] * cos(pi / n) - np.max(offsets @ normals.T + radii)
        m["rim_clearance_m"] = float(clearance)
        aligned = bool(clearance >= -p["contact_tol_m"])
    m["fits_slot"] = aligned
    m["settled"] = (
        aligned
        and abs(gap) <= p["max_bottom_error_m"]
        and (m["speed_m_s"] <= p["max_speed_m_s"] and m["spin_rad_s"] <= p["max_spin_rad_s"])
    )
    return m


@register_functional_checker("tube_in_requested_slot")
def tube_in_requested_slot(state: FullSimState, episode: EpisodeSpec) -> bool:
    """Instantaneous state check. The runtime additionally verifies physical support and duration."""
    m = _measure(state, episode)
    return bool(m and m["settled"])


class TubeSupport(CapabilityManager):
    capability_name = "tube_bottom_contact"

    def initialize(self, runtime):
        super().initialize(runtime)
        backend = runtime.env.sim.backend
        self.pair = None
        if not hasattr(getattr(backend, "model", None), "get_contact_query"):
            return
        names = list(backend.get_geom_names())
        if "tube_body" in names and "rack_floor" in names:
            self.pair = np.array([[names.index("tube_body"), names.index("rack_floor")]], dtype=np.uint32)

    def extract_signals(self, state):
        if self.pair is None:
            return {}
        backend = self.runtime.env.sim.backend
        try:
            hit = backend.model.get_contact_query(backend.data).is_colliding(self.pair)
            return {"bottom_contact": bool(hit[0, 0])}
        except (AttributeError, NotImplementedError, RuntimeError):
            return {}


@register_task
class TubeInsertTask(BaseTask):
    task_id = "tube_insert"
    tracks = (TrackId.TRACK4_LANGUAGE_ATOMIC,)
    functional_checker_id = "tube_in_requested_slot"
    available_skills = ("tube_insert",)
    capabilities = (TubeSupport,)

    def build_episode(self, track, *, seed=0, demo_video_path=None) -> EpisodeSpec:
        if track not in self.tracks:
            raise ValueError(f"Unsupported track {track}")
        rng = Random(seed)
        i, j = divmod(rng.randrange(10), 5)
        p = _slot(i + 1, j + 1)
        goal = GoalSpec(
            goal_id="seat_tube",
            skill=self.task_id,
            target_object_id="tube",
            target_object_pose=Pose6D(pos=[*p["center_xy_m"], p["floor_z_m"]]),
            pos_tol_m=0.003,
            rot_tol_rad=p["max_tilt_rad"],
            hold_steps=26,
            max_steps=750,
        )
        instruction = (
            "Pick up the capped 50 mL tube lying on the workbench. Insert it bottom first into "
            f"row {i + 1}, column {j + 1} of the blue rack. Count only the large holes. "
            "Viewed from the robot base facing the rack, count rows from near to far (1–2) "
            "and columns from left to right (1–5). Keep the cap up and the bottom resting "
            "on the lower plate until steady."
        )
        return EpisodeSpec(
            episode_id=f"{track.value}_{self.task_id}_{seed}",
            track=track,
            skill=self.task_id,
            source_dataset="procedural",
            source_sequence=f"{self.task_id}_{seed}",
            scene=SceneSpec(
                robot_id="ur5e_wuji2",
                hand_mode="single_right",
                objects=[_tube(rng)],
                background=BackgroundSpec(
                    preset="custom",
                    mjcf_path=LAB,
                    table_height=TABLE_Z,
                    table_size_xy=[1.304, 0.818],
                    table_center_xy=[0, 0.32],
                ),
            ),
            goals=[goal],
            max_episode_steps=goal.max_steps,
            drop_height_m=TABLE_Z - 0.005,
            metadata={"task_id": self.task_id, "seed": seed},
            prompt=PromptContext(
                language_instruction=instruction,
                functional_checker_id=self.functional_checker_id,
                functional_checker_params=p,
            ),
        )

    def extract_signals(self, state, env):
        return _measure(state, env.episode)

    def run_reward(self, evaluation, episode, control_dt):
        evaluation.check(
            lambda s: all((s["settled"], s["bottom_contact"])),
            hold_s=(episode.goals[-1].hold_steps - 1) * control_dt,
        )
        evaluation.fail("dropped", lambda s: s["dropped"])
        for k in (
            "fits_slot",
            "rim_clearance_m",
            "bottom_error_m",
            "bottom_contact",
            "tilt_rad",
            "speed_m_s",
            "spin_rad_s",
            "settled",
        ):
            evaluation.metric(k, k)
