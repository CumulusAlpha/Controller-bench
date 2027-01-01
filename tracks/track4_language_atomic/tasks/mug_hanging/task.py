"""T4.3 Mug Hanging. Support is verified using live Motrix collision pairs."""

import xml.etree.ElementTree as ET
from math import hypot, isfinite

import numpy as np
from scipy.spatial.transform import Rotation

from controller_bench.core.registry import REPO_ROOT, register_functional_checker
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import (
    EpisodeSpec,
    FullSimState,
    GoalSpec,
    Pose6D,
    PromptContext,
    SceneSpec,
)
from controller_bench.runtime.base import CapabilityManager
from controller_bench.tasks import BaseTask, LayoutManager, register_task
from controller_bench.tasks.base import valid_pose
from tracks.track4_language_atomic.mug import (
    GRIP_RADIUS,
    HALF_HEIGHT,
    HANDLE_RADIUS,
    RADIUS,
    make_mug,
    mug_background,
)

TREE = "assets/tools/mjcf/mug_tree.xml"


def _pegs():
    """The fixed tree's MJCF is the single source for the finite branch segments."""
    tree = ET.parse(REPO_ROOT / TREE).find("worldbody/body[@name='mug_tree']")
    origin = np.fromstring(tree.attrib["pos"], sep=" ")
    pegs = []
    for geom in tree.findall("geom[@type='capsule']"):
        a, b = np.fromstring(geom.attrib["fromto"], sep=" ").reshape(2, 3) + origin
        pegs.append(
            {
                "name": geom.attrib["name"],
                "root": a.tolist(),
                "tip": b.tolist(),
                "radius": float(geom.attrib["size"]),
            }
        )
    return pegs


def _threaded(center, rotation, params):
    """Intersect the peg centre line with the D-shaped opening in the local XZ plane."""
    for index, peg in enumerate(params["pegs"], 1):
        a, b = rotation.inv().apply(np.array([peg["root"], peg["tip"]]) - center)
        if a[1] * b[1] >= 0:
            continue
        point = a + a[1] / (a[1] - b[1]) * (b - a)
        depth = float(np.linalg.norm(b - point))
        dx = point[0] - params["cup_radius_m"]
        # Erode both boundaries by the peg radius, allowing small contact compression.
        clearance = peg["radius"] - params["contact_tol_m"]
        opening = params["handle_radius_m"] - params["grip_radius_m"]
        if dx >= clearance and hypot(dx, point[2]) <= opening - clearance and depth >= params["min_depth_m"]:
            return index, depth
    return 0, 0.0


def _measure(state: FullSimState, episode: EpisodeSpec):
    name = episode.goals[-1].target_object_id
    pose = state.object_poses.get(name)
    v = state.object_linvels.get(name, [])
    w = state.object_angvels.get(name, [])
    if not valid_pose(pose) or len(v) != 3 or len(w) != 3 or not all(map(isfinite, v + w)):
        return {}
    p = episode.prompt.functional_checker_params
    rotation = Rotation.from_quat(np.roll(pose.quat_wxyz, -1))
    peg, depth = _threaded(np.array(pose.pos), rotation, p)
    # Conservative lower bound including the grip, independent of cup orientation.
    gap = pose.pos[2] - episode.scene.background.table_height - p["bounding_radius_m"]
    return {
        "peg_index": peg,
        "insertion_m": depth,
        "clearance_m": gap,
        "speed_m_s": hypot(*v),
        "spin_rad_s": hypot(*w),
        "dropped": pose.pos[2] < episode.drop_height_m,
    }


def _settled(m, p):
    return (
        m["peg_index"] > 0
        and m["clearance_m"] >= p["min_clearance_m"]
        and m["speed_m_s"] <= p["max_speed_m_s"]
        and m["spin_rad_s"] <= p["max_spin_rad_s"]
    )


@register_functional_checker("mug_handle_threaded")
def mug_handle_threaded(state: FullSimState, episode: EpisodeSpec) -> bool:
    """Instantaneous geometric and speed checks. run_reward also requires sustained support."""
    m = _measure(state, episode)
    return bool(m and _settled(m, episode.prompt.functional_checker_params))


class MugContacts(CapabilityManager):
    """Query the complete mug against the rack, table and every arm/hand collider."""

    capability_name = "mug_tree_contacts"

    def initialize(self, runtime):
        super().initialize(runtime)
        self.pairs = None
        backend = runtime.env.sim.backend
        if not hasattr(getattr(backend, "model", None), "get_contact_query"):
            return
        names = backend.get_geom_names()
        contype, affinity = backend.get_geom_contact_masks()
        colliders = {i: name for i, name in enumerate(names) if contype[i] or affinity[i]}
        pegs = {
            item["name"]: i for i, item in enumerate(self.episode.prompt.functional_checker_params["pegs"], 1)
        }
        mug = {
            f"mug_{part.name}"
            for part in self.episode.scene.objects[0].parts
            if part.contype or part.conaffinity
        }
        if not (mug | set(pegs) | {"tree_post", "tree_foot", "bench_table"}).issubset(colliders.values()):
            return
        # Positive codes identify actual grip-to-peg contacts. A post touch is allowed.
        pairs, codes = [], []
        for i, a in colliders.items():
            if a not in mug:
                continue
            for j, b in colliders.items():
                if b in mug or b == "tree_post":
                    continue
                if b in pegs and a.startswith("mug_handle_"):
                    code = pegs[b]
                elif b in pegs or b.startswith(("tree_", "bench_")):
                    code = -1
                else:
                    code = -2
                pairs.append((i, j))
                codes.append(code)
        self.pairs = np.asarray(pairs, dtype=np.uint32)
        self.codes = np.asarray(codes)

    def extract_signals(self, state):
        if self.pairs is None:
            return {}
        backend = self.runtime.env.sim.backend
        try:
            hits = backend.model.get_contact_query(backend.data).is_colliding(self.pairs)[0]
        except (AttributeError, NotImplementedError, RuntimeError):
            return {}
        active = set(self.codes[hits])
        support = active - {-1, -2}
        return {
            "support_index": int(next(iter(support))) if len(support) == 1 else 0,
            "robot_clear": -2 not in active,
            "other_support_clear": -1 not in active,
        }


@register_task
class MugHangingTask(BaseTask):
    task_id = "mug_hanging"
    tracks = (TrackId.TRACK4_LANGUAGE_ATOMIC,)
    functional_checker_id = "mug_handle_threaded"
    available_skills = ("mug_hanging",)
    capabilities = (MugContacts,)

    def build_episode(self, track, *, seed=0, demo_video_path=None) -> EpisodeSpec:
        if track not in self.tracks:
            raise ValueError(f"Unsupported track {track}")
        layout = LayoutManager(seed)
        mug = make_mug(*layout.sample_xy((-0.22, -0.18), (0.565, 0.605)), inverted=False)
        # Give the ceramic grip a damped contact response on the slender pegs.
        for part in mug.parts:
            if part.name.startswith("handle_"):
                part.contact_time_s = 0.020
        pegs = _pegs()
        # A reference pose for planning only. Each of the four pegs is equally valid.
        peg = pegs[2]
        anchor = np.array(peg["root"]) * 0.5 + np.array(peg["tip"]) * 0.5
        goal = GoalSpec(
            goal_id="hang_by_handle",
            skill=self.task_id,
            target_object_id=mug.name,
            target_object_pose=Pose6D(
                pos=(anchor - [0, 0, 0.057]).tolist(), quat_wxyz=[0.5, -0.5, -0.5, -0.5]
            ),
            hold_steps=26,
            max_steps=750,
        )
        params = {
            "pegs": pegs,
            "cup_radius_m": RADIUS,
            "handle_radius_m": HANDLE_RADIUS,
            "grip_radius_m": GRIP_RADIUS,
            "contact_tol_m": 0.002,
            "min_depth_m": 0.012,
            "bounding_radius_m": max(hypot(RADIUS, HALF_HEIGHT), RADIUS + HANDLE_RADIUS + GRIP_RADIUS),
            "min_clearance_m": 0.01,
            "max_speed_m_s": 0.015,
            "max_spin_rad_s": 0.25,
        }
        return EpisodeSpec(
            episode_id=f"{track.value}_{self.task_id}_{seed}",
            track=track,
            skill=self.task_id,
            source_dataset="procedural",
            source_sequence=f"{self.task_id}_{seed}",
            scene=SceneSpec(
                robot_id="ur5e_wuji2",
                hand_mode="single_right",
                objects=[mug],
                background=mug_background(mjcf_path=TREE),
            ),
            goals=[goal],
            max_episode_steps=goal.max_steps,
            drop_height_m=-0.001,
            metadata={"task_id": self.task_id, "seed": seed},
            prompt=PromptContext(
                language_instruction="Hang the mug by its handle on any branch of the mug tree and let go.",
                functional_checker_id=self.functional_checker_id,
                functional_checker_params=params,
            ),
        )

    def extract_signals(self, state, env):
        m = _measure(state, env.episode)
        if m:
            m["settled"] = _settled(m, env.episode.prompt.functional_checker_params)
        return m

    def run_reward(self, evaluation, episode, control_dt):
        def hanging(s):
            # Read every required channel even when the mug is still on the table.
            supported = s["support_index"] == s["peg_index"] > 0
            return all((supported, s["robot_clear"], s["other_support_clear"], s["settled"]))

        evaluation.check(hanging, hold_s=(episode.goals[-1].hold_steps - 1) * control_dt)
        evaluation.fail("dropped", lambda s: s["dropped"])
        for key in (
            "peg_index",
            "support_index",
            "insertion_m",
            "clearance_m",
            "robot_clear",
            "other_support_clear",
            "speed_m_s",
            "spin_rad_s",
            "settled",
        ):
            evaluation.metric(key, key)
