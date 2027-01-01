"""Common tabletop, graspable utensils and Motrix contact queries for the two-arm tasks."""

import xml.etree.ElementTree as ET
from itertools import product
from math import acos, cos, hypot, isfinite, pi, sin, tan
from random import Random
from typing import ClassVar

import numpy as np
from scipy.spatial.transform import Rotation

from controller_bench.core.registry import load_robot_config
from controller_bench.core.scene import WORKBENCH_HEIGHT_M
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import (
    BackgroundSpec,
    DualBase,
    EpisodeSpec,
    GoalSpec,
    ObjectPart,
    ObjectSpec,
    Pose6D,
    PromptContext,
    SceneSpec,
)
from controller_bench.tasks import BaseTask
from controller_bench.tasks.base import valid_pose

ROBOT = "ur5e_wuji2"
BASE_Z = -0.20  # mounting flange, relative to the working surface
STEEL = [0.56, 0.63, 0.69, 1]
GRAPHITE = [0.09, 0.14, 0.19, 1]
TEAL = [0.015, 0.48, 0.49, 1]
AMBER = [0.99, 0.45, 0.075, 1]
WHITE = [0.97, 0.96, 0.91, 1]


def prop(name, pos, size, rgba, shape="box", visual=False):
    return {
        "name": name,
        "pos": pos,
        "size": size,
        "rgba": rgba,
        "geometry_type": shape,
        "visual_only": visual,
    }


def set_pedestals(bg, layout, radius):
    """Rebuild both supports when a different assembly or placement is selected."""
    names = {f"{side}_{key}" for side in ("left", "right") for key in ("foot", "post", "flange")}
    props = [g for g in bg.static_props if g["name"] not in names]
    for side in ("left", "right"):
        x, y, z = getattr(layout, side)
        h = WORKBENCH_HEIGHT_M
        if z + h <= 0.072:
            raise ValueError("Base is below the pedestal mounting range")
        for key, height, r, t, color in [
            ("foot", 0.018 - h, max(0.149, radius), 0.018, GRAPHITE),
            ("post", (z - h) / 2, 0.076, (z + h) / 2 - 0.036, STEEL),
            ("flange", z - 0.018, max(0.104, radius), 0.018, GRAPHITE),
        ]:
            props.append(prop(side + "_" + key, [x, y, height], [r, t], color, "cylinder"))
    bg.static_props = props


def part(name, pos, size, color, weight=1.0, shape="box", yaw=0.0):
    return ObjectPart(
        name=name,
        shape=shape,
        size=size,
        pose=Pose6D(pos=pos, quat_wxyz=[cos(yaw / 2), 0, 0, sin(yaw / 2)]),
        rgba=color,
        mass_fraction=weight,
        contype=int(weight > 0),
        conaffinity=int(weight > 0),
        contact_time_s=0.006,
    )


def body(name, xyz, mass, parts, friction=1.2):
    total = sum(g.mass_fraction for g in parts)
    for g in parts:
        g.mass_fraction /= total
    return ObjectSpec(
        name=name,
        object_id=name,
        category=name,
        initial_pose=Pose6D(pos=xyz),
        mass=mass,
        parts=parts,
        friction=[friction, 0.001, 0.0001],
        rgba=parts[0].rgba,
    )


def vessel(radius, height, color, n=32):
    """Open shell with a 6 mm floor. Radius is the apothem of the inner wall."""
    parts = [part("base", [0, 0, 0.003], [radius + 0.004, 0.003], color, 1, "cylinder")]

    def panel(i, key, r, z, thick, half, color, weight):
        a = 2 * pi * i / n
        return part(
            key + str(i),
            [r * cos(a), r * sin(a), z],
            [thick, (r + thick) * tan(pi / n), half],
            color,
            weight,
            yaw=a,
        )

    for i in range(n):
        parts.append(
            panel(i, "wall", radius + 0.002, height / 2 + 0.003, 0.002, height / 2 - 0.003, color, 1 / n)
        )
        parts.append(panel(i, "lip", radius + 0.002, height, 0.0025, 0.0015, STEEL, 0))
    return parts


def grip(key, x, z, color=GRAPHITE):
    return part(key, [x, 0, z], [0.060, 0.012, 0.012], color, 0.24)


CLEAR = [0, 0, 0, 0]


def surface(name, mesh, xyz, color, yaw=0.0):
    g = part(name, xyz, [], color, 0, "mesh", yaw)
    g.mesh_path = f"assets/tools/meshes/kitchen/{mesh}.stl"
    return g


def tube(name, a, b, r, color, weight=0.04):
    v = np.asarray(b) - a
    g = part(name, (np.asarray(a) + b) / 2, [r, np.linalg.norm(v) / 2], color, weight, "capsule")
    rot, _ = Rotation.align_vectors([v], [[0, 0, 1]])
    g.pose.quat_wxyz = np.roll(rot.as_quat(), 1).tolist()
    return g


def rotation(pose):
    return Rotation.from_quat(np.roll(pose.quat_wxyz, -1)).as_matrix()


def tilt(pose):
    return acos(float(np.clip(rotation(pose)[2, 2], -1, 1)))


def stable(state, name, p):
    return (
        hypot(*state.object_linvels[name]) <= p["speed_m_s"]
        and hypot(*state.object_angvels[name]) <= p["spin_rad_s"]
    )


def observed(state, names, speeds):
    for key in names:
        if not valid_pose(state.object_poses.get(key)):
            return False
    for key in speeds:
        for vectors in (state.object_linvels, state.object_angvels):
            v = vectors.get(key, [])
            if len(v) != 3 or not all(map(isfinite, v)):
                return False
    return True


def arm_colliders(backend, tree):
    """Include the moving links of each arm up to the hand attachment."""
    links = {
        backend.get_body_id(node.get("name"))
        for node in tree.iter("body")
        if node.get("name", "").startswith(("left_", "right_"))
        and ":" not in node.get("name")
        and node.find("joint") is not None
    }
    active = np.logical_or(*backend.get_geom_contact_masks())
    return [i for i, j in enumerate(backend.get_geom_body_ids()) if active[i] and j in links]


class Contacts:
    """Resolve unnamed hand collision meshes by their actual parent links."""

    def __init__(self, env, checks):
        backend = env.sim.backend
        names = backend.get_geom_names()
        ids = backend.get_geom_body_ids()
        active = np.logical_or(*backend.get_geom_contact_masks())
        groups = {name: [i] for i, name in enumerate(names) if name and active[i]}
        root = ET.parse(env.sim.mjcf_path)
        # A finger's distal and proximal contacts still count as one finger.
        digits = {}
        for side in ("left", "right"):
            prefix = f"{side}_wuji2:{side[0]}_"
            for node in root.iter("body"):
                name = node.get("name", "")
                if name.startswith(prefix):
                    digit = name[len(prefix) :].split("_")[0]
                    if digit in {"thumb", "index", "middle", "ring", "pinky"}:
                        digits[backend.get_body_id(name)] = (side, digit)
            groups[side] = [
                i for i, j in enumerate(ids) if active[i] and j in digits and digits[j][0] == side
            ]
        for obj in env.episode.scene.objects:
            parts = [f"{obj.name}_{g.name}" for g in obj.parts if g.contype or g.conaffinity]
            groups[obj.name] = [groups[name][0] for name in parts]
        groups["arms"] = arm_colliders(backend, root)
        self.fingers = {}
        self.required = env.episode.prompt.functional_checker_params["contact_digits"]
        pairs = []
        self.sections = {}
        for key, (a, b) in {**checks, "arm_table": ("arms", "bench_table")}.items():
            if not groups.get(a) or not groups.get(b):
                raise KeyError(key)
            start = len(pairs)
            pairs.extend(product(groups[a], groups[b]))
            self.sections[key] = slice(start, len(pairs))
            if key in self.required:
                self.fingers[key] = np.array([digits[ids[i]][1] for i, j in pairs[start:]])
        self.pairs = np.asarray(pairs, dtype=np.uint32)

    def sample(self, backend):
        hits = backend.model.get_contact_query(backend.data).is_colliding(self.pairs)[0]
        if len(hits) != len(self.pairs):
            return {}
        result = {}
        for key, section in self.sections.items():
            touching = hits[section]
            if key in self.fingers:
                count = len(set(self.fingers[key][touching]))
                result[key] = count >= self.required[key]
            else:
                result[key] = bool(np.any(touching))
        return result


class KitchenTask(BaseTask):
    tracks = (TrackId.TRACK5_FUNCTIONAL,)
    contact_digits: ClassVar[dict[str, int]] = {"left": 2, "right": 2}
    fixture = None
    speeds = ()
    failures = ()
    hold_steps = 26
    budget = 550

    def configure_bimanual(self, scene, robot):
        super().configure_bimanual(scene, robot)
        rig = robot.bimanual
        if scene.dual_base is None:
            scene.dual_base = DualBase(
                left=(*rig.base_xy("left"), BASE_Z), right=(*rig.base_xy("right"), BASE_Z)
            )
        set_pedestals(scene.background, scene.dual_base, rig.left.base_radius_m)

    def build_episode(self, track, *, seed=0, demo_video_path=None):
        if track not in self.tracks:
            raise ValueError(f"Unsupported track {track}")
        objects, props, target, params = self.layout(Random(seed))
        params["contact_digits"] = dict(self.contact_digits)
        background = BackgroundSpec.workbench(static_props=props)
        background.table_center_xy = [0, 0.285]
        background.table_size_xy = [1.4, 0.90]
        background.mjcf_path = self.fixture
        goal = GoalSpec(
            goal_id=self.task_id,
            skill=self.task_id,
            target_object_id=objects[0].name,
            target_object_pose=Pose6D(pos=target),
            hold_steps=self.hold_steps,
            pos_tol_m=0.02,
            rot_tol_rad=0.09,
            max_steps=self.budget,
        )
        scene = SceneSpec(robot_id=ROBOT, hand_mode="bimanual", background=background, objects=objects)
        self.configure_bimanual(scene, load_robot_config(ROBOT, hand_mode="bimanual"))
        return EpisodeSpec(
            episode_id=f"{track.value}_{self.task_id}_{seed}",
            track=track,
            source_dataset="procedural",
            source_sequence=f"{self.task_id}_{seed}",
            skill=self.task_id,
            scene=scene,
            goals=[goal],
            metadata={"seed": seed, "task_id": self.task_id},
            max_episode_steps=self.budget,
            drop_height_m=-0.04,
            prompt=PromptContext(
                language_instruction=self.instruction,
                functional_checker_id=self.task_id + "_geometry",
                functional_checker_params=params,
            ),
        )

    def reset(self, *, seed):
        self.contacts = None

    def extract_signals(self, state, env):
        ep = env.episode
        names = [o.name for o in ep.scene.objects]
        if not observed(state, names, self.speeds):
            return {}
        signals = {"dropped": any(state.object_poses[n].pos[2] < ep.drop_height_m for n in names)}
        try:
            if self.contacts is None:
                self.contacts = Contacts(env, self.checks)
            c = self.contacts.sample(env.sim.backend)
        except (AttributeError, KeyError, IndexError, NotImplementedError, RuntimeError):
            return signals
        if c.keys() >= self.checks.keys():
            signals.update(c)
            signals.update(self.measure(state, ep, c))
        return signals

    def success(self, signals):
        return signals["ready"]

    def run_reward(self, evaluation, episode, control_dt):
        self.dt = control_dt
        evaluation.metric("arm_table_contact", "arm_table", peak=True)
        evaluation.check(self.success, hold_s=(episode.goals[-1].hold_steps - 1) * control_dt)
        for key in ("dropped", *self.failures):
            evaluation.fail(key, lambda s, k=key: s[k])
        for key in self.stages:
            evaluation.score(key, lambda s, k=key: s[k], 20)
        for key in (*self.checks, *self.metrics, "ready"):
            evaluation.metric(key, key)
