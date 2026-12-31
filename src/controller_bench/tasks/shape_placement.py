"""Track 5: fit four perforated pieces into a recessed wooden shape sorter."""

import json
from math import acos, hypot, isfinite, radians
from random import Random

import numpy as np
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
from controller_bench.tasks.base import valid_pose
from scipy.spatial.transform import Rotation

from controller_bench.tasks import BaseTask, register_task

MESH = "assets/tools/meshes/shape_placement"
TABLE_Z = 0.76
ROBOT = "ur5e_wuji2"
INSTRUCTION = (
    "Use both hands to fit the yellow star and green cross on the left, and the blue triangle "
    "and red hexagon on the right, into the matching cutouts in the wooden board. "
    "Turn the upright cross and hexagon flat, chamfered side up. Align each outline and leave all four pieces resting flat on the bottoms of their slots."
)
INSTRUCTION_ZH = (
    "用双手将左侧的黄色五角星、绿色十字和右侧的蓝色三角形、红色六边形分别对准木质拼板上形状相同的凹槽，"
    "将竖放的十字和六边形翻平，倒角面朝上，让四块积木都平稳地落在各自的槽底。"
)


def _piece(name, cell, height, rng):
    x, y, _ = cell["center"]
    yaw = rng.uniform(-0.045, 0.045)
    upright = name in ("cross", "hexagon")
    side = np.sign(x)
    radius = rng.uniform(0.321, 0.354) if upright else rng.uniform(0.235, 0.28)
    rot = Rotation.from_euler("z", yaw)
    if upright:
        rot = rot * Rotation.from_euler("y", side * np.pi / 2)
    # The body frame is the centre of the lower face, not the mass centre.
    edges = np.asarray(cell["outline"])
    low = min(edges @ rot.as_matrix()[2, :2]) + min(0, height * rot.as_matrix()[2, 2])
    start = Pose6D.from_pos_quat_xyzw(
        [
            side * (radius - height if upright else radius),
            y + rng.uniform(-0.002, 0.002),
            TABLE_Z + 0.0002 - low,
        ],
        rot.as_quat().tolist(),
    )
    parts = [
        ObjectPart(
            name=key,
            shape="mesh",
            mesh_path=f"{MESH}/{key}.stl",
            mass_fraction=fraction,
            contact_time_s=0.004,
            rgba=[0] * 4,
        )
        for key, fraction in cell["parts"].items()
    ]
    parts.append(
        ObjectPart(
            name="visual",
            shape="mesh",
            mesh_path=f"{MESH}/{name}.stl",
            mass_fraction=0,
            rgba=cell["color"] + [1],
            contype=0,
            conaffinity=0,
        )
    )
    return ObjectSpec(
        name=name,
        object_id=name,
        category="shape_sorter_piece",
        geometry_type="mesh",
        size=[max(map(abs, axis)) for axis in zip(*cell["outline"])] + [height / 2],
        parts=parts,
        initial_pose=start,
        mass=0.047,
        rgba=cell["color"] + [1],
        friction=[0.25, 0.0003, 0.00001],
    )


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _inside(outline, slot):
    """Winding parity plus edge crossings. Vertices alone miss reentrant corners."""
    a = outline[:, None, :]
    b = slot[None, :, :]
    c = np.roll(b, -1, axis=1)
    side = _cross(c - b, a - b)
    rays = ((b[..., 1] > a[..., 1]) != (c[..., 1] > a[..., 1])) & ((side > 0) == (c[..., 1] > b[..., 1]))
    if not np.all(rays.sum(axis=1) % 2):
        return False
    da = np.roll(a, -1, axis=0) - a
    cut = (_cross(da, b - a) * _cross(da, c - a) < 0) & (side * np.roll(side, -1, axis=0) < 0)
    return not np.any(cut)


def _measure(state, name, cell, params):
    pose = state.object_poses.get(name)
    v = state.object_linvels.get(name, [])
    w = state.object_angvels.get(name, [])
    if not valid_pose(pose) or len(v) != 3 or len(w) != 3 or not all(map(isfinite, [*v, *w])):
        return {}
    rot = Rotation.from_quat(np.roll(pose.quat_wxyz, -1)).as_matrix()
    tilt = acos(float(np.clip(rot[2, 2], -1, 1)))
    xyz = np.asarray(pose.pos) - cell["center"]
    bottom = np.asarray(cell["outline"]) @ rot[:, :2].T + xyz
    gap = float(np.max(np.abs(bottom[:, 2])))
    fits = False
    if tilt <= params["max_tilt_rad"] and gap <= params["floor_tol_m"]:
        slot = np.asarray(cell["slot"])
        # Bound both ends of the extruded outline, including tilt through the opening.
        fits = all(_inside(bottom[:, :2] + z * rot[:2, 2], slot) for z in (0, params["height"]))
    settled = fits and hypot(*v) <= params["max_speed_m_s"] and hypot(*w) <= params["max_spin_rad_s"]
    return {
        "fits": bool(fits),
        "settled": bool(settled),
        "gap_m": gap,
        "tilt_rad": tilt,
        "speed_m_s": hypot(*v),
        "spin_rad_s": hypot(*w),
    }


@register_functional_checker("shape_placement_seated")
def shape_placement_seated(state: FullSimState, episode: EpisodeSpec) -> bool:
    """Instantaneous pose/velocity test. Runtime also checks contact and duration."""
    p = episode.prompt.functional_checker_params
    return all(_measure(state, n, c, p).get("settled", False) for n, c in p["cells"].items())


@register_task
class ShapePlacementTask(BaseTask):
    task_id = "shape_placement"
    tracks = (TrackId.TRACK5_FUNCTIONAL,)
    available_skills = ("shape_placement",)

    def build_episode(self, track, *, seed=0, demo_video_path=None) -> EpisodeSpec:
        if track not in self.tracks:
            raise ValueError(f"Unsupported track {track}")
        rng = Random(seed)
        p = json.loads((REPO_ROOT / MESH / "pieces.json").read_text())
        p.update(floor_tol_m=0.001, max_tilt_rad=radians(3), max_speed_m_s=0.015, max_spin_rad_s=0.25)
        objects = []
        goals = []
        for name, cell in p["cells"].items():
            objects.append(_piece(name, cell, p["height"], rng))
            goals.append(
                GoalSpec(
                    goal_id="insert_" + name,
                    skill=self.task_id,
                    target_object_id=name,
                    target_object_pose=Pose6D(pos=cell["center"]),
                    pos_tol_m=0.008,
                    rot_tol_rad=0.15,
                    hold_steps=16,
                    max_steps=510,
                )
            )
        return EpisodeSpec(
            episode_id=f"{track.value}_{self.task_id}_{seed}",
            track=track,
            skill=self.task_id,
            source_dataset="procedural",
            source_sequence=f"{self.task_id}_{seed}",
            scene=SceneSpec(
                robot_id=ROBOT,
                hand_mode="bimanual",
                initial_robot_base_pose=Pose6D(pos=[0, 0, TABLE_Z]),
                objects=objects,
                background=BackgroundSpec(
                    preset="custom",
                    mjcf_path="assets/tools/mjcf/shape_placement.xml",
                    table_height=TABLE_Z,
                    table_size_xy=[1.38, 1.02],
                    table_center_xy=[0, 0.08],
                ),
            ),
            goals=goals,
            max_episode_steps=1800,
            drop_height_m=0.71,
            metadata={"task_id": self.task_id, "seed": seed, "instruction_zh": INSTRUCTION_ZH},
            prompt=PromptContext(
                language_instruction=INSTRUCTION,
                functional_checker_id="shape_placement_seated",
                functional_checker_params=p,
            ),
        )

    def reset(self, *, seed):
        self.starts = {}
        self.pairs = None

    def _contacts(self, env):
        backend = getattr(getattr(env, "sim", None), "backend", None)
        if not hasattr(getattr(backend, "model", None), "get_contact_query"):
            return {}
        if self.pairs is None:
            names = {g: i for i, g in enumerate(backend.get_geom_names())}
            pairs = []
            indices = {}
            for obj in env.episode.scene.objects:
                start = len(pairs)
                for part in obj.parts:
                    if part.contype:
                        key = f"{obj.name}_{part.name}"
                        if key not in names or "slot_floor" not in names:
                            return {}
                        pairs.append([names[key], names["slot_floor"]])
                indices[obj.name] = slice(start, len(pairs))
            self.pairs = np.asarray(pairs, dtype=np.uint32), indices
        pairs, indices = self.pairs
        try:
            hit = backend.model.get_contact_query(backend.data).is_colliding(pairs)[0]
        except (AttributeError, NotImplementedError, RuntimeError):
            return {}
        if len(hit) != len(pairs):
            return {}
        return {n: bool(np.any(hit[s])) for n, s in indices.items()}

    def extract_signals(self, state, env):
        ep = env.episode
        p = ep.prompt.functional_checker_params
        contacts = self._contacts(env)
        result = {}
        for name, cell in p["cells"].items():
            pose = state.object_poses.get(name)
            if valid_pose(pose):
                result[name + "_dropped"] = pose.pos[2] < ep.drop_height_m
            m = _measure(state, name, cell, p)
            if not m or name not in contacts:
                self.starts.pop(name, None)
                continue
            if m["settled"] and contacts[name]:
                self.starts.setdefault(name, state.sim_time_s)
            else:
                self.starts.pop(name, None)
            duration = state.sim_time_s - self.starts[name] if name in self.starts else 0
            m.update(
                contact=contacts[name],
                held_s=duration,
                ready=name in self.starts and duration + 1e-9 >= self.hold_s,
            )
            result.update({name + "_" + k: v for k, v in m.items()})
        return result

    def run_reward(self, evaluation, episode, control_dt):
        self.hold_s = (episode.goals[-1].hold_steps - 1) * control_dt
        names = list(episode.prompt.functional_checker_params["cells"])
        # Evaluate every key even when the first piece is still on the table.
        evaluation.check(lambda s: min(s[n + "_ready"] for n in names))
        evaluation.fail("dropped", lambda s: max(s[n + "_dropped"] for n in names))
        for name in names:
            evaluation.score(name, lambda s, n=name: s[n + "_ready"], 25, final=True)
            for key in ("fits", "gap_m", "speed_m_s", "spin_rad_s", "tilt_rad", "contact", "held_s", "ready"):
                evaluation.metric(name + "_" + key, name + "_" + key)
