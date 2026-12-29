"""UR5e + Wuji Hand 2 picks a soft-face mallet off a flat workbench and drives a guided nail."""

from math import cos, dist, hypot, isfinite, pi, sin
from random import Random

from scipy.spatial.transform import Rotation

from controller_bench.core.registry import register_functional_checker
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
    VerticalSlide,
)
from controller_bench.tasks import BaseTask, register_task
from controller_bench.tasks.base import valid_pose

READY = [-0.166167, -1.260281, 2.004947, -0.744616, 1.404632, 0.0]
OPEN = [0.6, 0.2, 0.1, 0.1] + [0.42, 0, 0.30, 0.30] * 4
STEEL = [0.47, 0.54, 0.61, 1]
RUBBER = [0.075, 0.115, 0.15, 1]
AMBER = [1, 0.46, 0.065, 1]
HIDDEN = [0, 0, 0, 0]


def _part(name, shape, pos, size, fraction, color=HIDDEN, **masks):
    return ObjectPart(
        name=name,
        shape=shape,
        pose=Pose6D(pos=pos),
        size=size,
        mass_fraction=fraction,
        contact_time_s=0.004 if fraction else None,
        rgba=color,
        **masks,
    )


def _visual(mesh, pos, color, name=None):
    return _part(
        name or mesh,
        "mesh",
        pos,
        [],
        0,
        color,
        contype=0,
        conaffinity=0,
        mesh_path=f"assets/tools_and_scenes/meshes/hammer_nail/{mesh}.stl",
    )


def _flat_pose():
    # A 23 mm pad and a 14 mm half-thick handle rest on the same plane.
    # 200 mm from the head axis to the far end of the grip.
    pitch = 0.045
    height = max(0.023 - 0.110 * sin(pitch), 0.014 * cos(pitch) + 0.090 * sin(pitch))
    orientation = Rotation.from_euler("xyz", [-pi / 2, pitch, pi])
    return Pose6D.from_pos_quat_xyzw([-0.086, 0.655, height + 0.0001], orientation.as_quat().tolist())


def _scene(x, y):
    hammer = ObjectSpec(
        object_id="hammer",
        name="hammer",
        category="mallet",
        initial_pose=_flat_pose(),
        mass=0.085,
        friction=[1.6, 0.005, 0.0001],
        parts=[
            _part("handle_collision", "box", [0, 0, 0], [0.09, 0.014, 0.014], 0.48),
            _part("core", "box", [-0.11, 0, 0], [0.02, 0.02, 0.03], 0.34),
            # Only the orange striking pad interacts with the nail's collision bit.
            _part(
                "face",
                "cylinder",
                [-0.11, 0, -0.036],
                [0.023, 0.006],
                0.09,
                conaffinity=5,
            ),
            _part("back", "cylinder", [-0.11, 0, 0.036], [0.023, 0.006], 0.09),
            _visual("grip", [0, 0, 0], RUBBER),
            _visual("head", [-0.11, 0, 0], STEEL),
            _visual("pad", [-0.11, 0, -0.036], AMBER, "striker"),
            _visual("pad", [-0.11, 0, 0.036], RUBBER, "buffer"),
            _part(
                "collar",
                "box",
                [-0.078, 0, 0],
                [0.012, 0.012, 0.012],
                0,
                AMBER,
                contype=0,
                conaffinity=0,
            ),
            _part(
                "end",
                "box",
                [0.073, 0, 0],
                [0.003, 0.0142, 0.0142],
                0,
                AMBER,
                contype=0,
                conaffinity=0,
            ),
        ],
    )
    nail = ObjectSpec(
        object_id="nail",
        name="nail",
        category="nail",
        initial_pose=Pose6D(pos=[x, y, 0.091]),
        mass=0.018,
        vertical_slide=VerticalSlide(travel_m=0.030, friction_n=1.5, damping=2.0),
        parts=[
            _part(
                "cap_collision",
                "cylinder",
                [0, 0, 0],
                [0.012, 0.003],
                0.5,
                contype=4,
                conaffinity=0,
            ),
            _part(
                "stem",
                "cylinder",
                [0, 0, -0.03],
                [0.004, 0.029],
                0.5,
                STEEL,
                contype=0,
                conaffinity=0,
            ),
            _visual("cap", [0, 0, 0], [0.24, 0.30, 0.36, 1]),
        ],
    )

    props = [
        {
            "name": "block_base",
            "pos": [x, y, 0.021],
            "size": [0.075, 0.060, 0.021],
            "rgba": [0.86, 0.88, 0.90, 1],
        },
        {
            "name": "block_top",
            "pos": [x, y, 0.050],
            "size": [0.075, 0.060, 0.008],
            "rgba": [0.90, 0.39, 0.115, 1],
        },
    ]
    # Flush printed locations. Only the centre holds a physical nail.
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i or j:
                props.append(
                    {
                        "name": f"mark_{i + 1}_{j + 1}",
                        "geometry_type": "cylinder",
                        "visual_only": True,
                        "pos": [x + 0.048 * i, y + 0.037 * j, 0.0578],
                        "size": [0.005, 0.00022],
                        "rgba": [0.47, 0.18, 0.06, 1],
                    }
                )
    return SceneSpec(
        robot_id="ur5e_wuji2",
        hand_mode="single_right",
        initial_robot_qpos=READY + OPEN,
        objects=[hammer, nail],
        background=BackgroundSpec(
            preset="custom",
            table_center_xy=[0, 0.38],
            table_size_xy=[1, 1.1],
            static_props=[
                {
                    "name": "bench_table",
                    "pos": [0, 0.38, -0.02],
                    "size": [0.5, 0.55, 0.02],
                    "rgba": [0.206, 0.232, 0.246, 1],
                },
                *props,
            ],
        ),
    )


def _measure(state, episode):
    hammer = state.object_poses.get("hammer")
    nail = state.object_poses.get("nail")
    v = state.object_linvels.get("nail", [])
    if not valid_pose(hammer) or not valid_pose(nail) or len(v) != 3 or not all(map(isfinite, v)):
        return None
    params = episode.prompt.functional_checker_params
    w, x, y, z = hammer.quat_wxyz
    rotation = Rotation.from_quat([x, y, z, w])
    face = rotation.apply(params["face_offset"]) + hammer.pos
    start = params["nail_start"]
    return {
        "depth_m": start[2] - nail.pos[2],
        "nail_speed_m_s": hypot(*v),
        "lateral_m": dist(start[:2], nail.pos[:2]),
        "face_error_m": dist(face[:2], nail.pos[:2]),
        "clearance_m": float(face[2] - nail.pos[2] - params["cap_height_m"]),
        "face_z_m": float(face[2]),
        "vertical_cos": float(rotation.as_matrix()[2, 2]),
        "dropped": hammer.pos[2] < episode.drop_height_m,
    }


@register_functional_checker("hammer_nail_seated")
def nail_seated(state: FullSimState, episode: EpisodeSpec) -> bool:
    """Instantaneous terminal geometry. The task additionally checks impact history and hold."""
    m = _measure(state, episode)
    p = episode.prompt.functional_checker_params
    return bool(
        m
        and not m["dropped"]
        and m["lateral_m"] <= p["guide_tol_m"]
        and p["depth_m"] <= m["depth_m"] <= p["max_depth_m"]
        and m["nail_speed_m_s"] <= p["max_speed_m_s"]
        and m["clearance_m"] >= p["withdraw_m"]
    )


@register_task
class HammerNailTask(BaseTask):
    task_id = "hammer_nail"
    tracks = (TrackId.TRACK5_FUNCTIONAL, TrackId.TRACK6_VIDEO_CONDITIONED)
    available_skills = ("hammer_nail",)

    def build_episode(self, track, *, seed=0, demo_video_path=None):
        rng = Random(seed)
        scene = _scene(0.180 + rng.uniform(-0.004, 0.004), 0.660 + rng.uniform(-0.004, 0.004))
        nail = scene.objects[1].initial_pose.pos
        params = {
            "nail_start": nail,
            "face_offset": [-0.11, 0, -0.042],
            "cap_height_m": 0.003,
            "depth_m": 0.025,
            "max_depth_m": 0.0315,
            "guide_tol_m": 0.001,
            "max_speed_m_s": 0.005,
            "withdraw_m": 0.016,
            "lift_m": 0.04,
            "return_height_m": 0.030,
            "table_height_m": scene.background.table_height,
            "alignment_m": 0.018,
            "min_vertical_cos": 0.85,
            "impact_gap_m": 0.010,
            "min_strike_m_s": 0.20,
            "min_drive_m_s": 0.05,
        }
        prompt = PromptContext(
            functional_checker_id="hammer_nail_seated", functional_checker_params=params
        )
        if track == TrackId.TRACK6_VIDEO_CONDITIONED:
            prompt.demo_video_path = demo_video_path
        else:
            prompt.language_instruction = (
                "Pick up the mallet lying flat on the workbench. Turn its orange face down, "
                "strike the nail into the block, then lift the mallet clear."
            )
        goal = GoalSpec(
            goal_id="drive",
            skill=self.task_id,
            target_object_id="nail",
            target_object_pose=Pose6D(pos=[*nail[:2], 0.061]),
            pos_tol_m=0.005,
            rot_tol_rad=0.01,
            hold_steps=10,
            max_steps=200,
        )
        return EpisodeSpec(
            episode_id=f"{track.value}_hammer_nail_flat_v2_{seed}",
            track=track,
            source_dataset="procedural",
            source_sequence=f"hammer_nail_flat_v2_{seed}",
            skill=self.task_id,
            scene=scene,
            goals=[goal],
            prompt=prompt,
            drop_height_m=-0.005,
            max_episode_steps=200,
        )

    def reset(self, *, seed):
        self.lifted = self.aimed = self.struck = False
        self.previous = None

    def extract_signals(self, state, env):
        episode = env.episode
        p = episode.prompt.functional_checker_params
        m = _measure(state, episode)
        if m is None:
            self.previous = None
            return {}
        hammer = state.object_poses["hammer"]
        if "table_height_m" in p:
            # Require both ends to clear the bench. Tipping around one end is not a lift.
            w, x, y, z = hammer.quat_wxyz
            vertical = Rotation.from_quat([x, y, z, w]).as_matrix()[2]

            def bottom(part):
                center = hammer.pos[2] + vertical @ part.pose.pos
                if part.shape == "box":
                    return center - abs(vertical) @ part.size
                radius, half_height = part.size
                return center - radius * hypot(*vertical[:2]) - half_height * abs(vertical[2])

            lift = float(
                min(bottom(part) for part in episode.scene.objects[0].parts if part.mass_fraction > 0)
                - p["table_height_m"]
            )
            if self.lifted and hammer.pos[2] - p["table_height_m"] < p["return_height_m"]:
                m["dropped"] = True
        else:
            # Existing cradle datasets retain their original scoring reference.
            lift = hammer.pos[2] - episode.scene.objects[0].initial_pose.pos[2]
        m["lift_clearance_m"] = lift
        aligned = m["face_error_m"] <= p["alignment_m"] and m["vertical_cos"] >= p["min_vertical_cos"]
        self.lifted |= lift >= p["lift_m"]
        self.aimed |= self.lifted and aligned and m["clearance_m"] >= p["lift_m"]
        if self.previous is not None:
            last_z, last_t = self.previous
            dt = state.sim_time_s - last_t
            self.struck |= (
                self.aimed
                and aligned
                and dt > 0
                and last_z - m["face_z_m"] >= dt * p["min_strike_m_s"]
                and abs(m["clearance_m"]) <= p["impact_gap_m"]
                and -state.object_linvels["nail"][2] >= p["min_drive_m_s"]
            )
        self.previous = m["face_z_m"], state.sim_time_s
        m.update(
            lifted=self.lifted,
            aimed=self.aimed,
            struck=self.struck,
            functional_success=self.struck and env.check_functional_success(state),
        )
        return m

    def run_reward(self, evaluation, episode, control_dt):
        evaluation.check(
            lambda s: s["functional_success"],
            hold_s=(episode.goals[-1].hold_steps - 1) * control_dt,
        )
        evaluation.fail("dropped", lambda s: s["dropped"])
        evaluation.score("lift", lambda s: s["lifted"], 20)
        evaluation.score("align", lambda s: s["aimed"], 20)
        evaluation.score("strike", lambda s: s["struck"], 25)
        depth = episode.prompt.functional_checker_params["depth_m"]
        evaluation.score("drive", lambda s: s["struck"] and s["depth_m"] >= depth, 20, final=True)
        evaluation.metric("lift_clearance_m", "lift_clearance_m")
        evaluation.metric("vertical_cos", "vertical_cos")
        evaluation.metric("peak_lift_m", "lift_clearance_m", peak=True)
        evaluation.metric("peak_depth_m", "depth_m", peak=True)
        for name in ("depth_m", "nail_speed_m_s", "clearance_m", "face_error_m"):
            evaluation.metric(name, name)
