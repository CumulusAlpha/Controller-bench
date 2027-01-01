"""T4.1 Mug Flipping — UR5e with a Wuji Hand 2.2 right hand."""

from math import acos, hypot, isfinite, pi, radians

from scipy.spatial.transform import Rotation

from controller_bench.core.registry import register_functional_checker
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import (
    EpisodeSpec,
    FullSimState,
    GoalSpec,
    Pose6D,
    PromptContext,
    SceneSpec,
)
from controller_bench.tasks import BaseTask, LayoutManager, register_task
from controller_bench.tasks.base import valid_pose
from tracks.track4_language_atomic.mug import (
    HALF_HEIGHT,
    RADIUS,
    make_mug,
    mug_background,
)

# World XY in metres, centred below the home right thumb (−0.198, 0.585).
MUG_X_RANGE = (-0.22, -0.18)
MUG_Y_RANGE = (0.565, 0.605)


def _measure(state: FullSimState, episode: EpisodeSpec) -> dict[str, float | bool] | None:
    name = episode.goals[-1].target_object_id
    pose = state.object_poses.get(name)
    velocity = state.object_linvels.get(name, [])
    spin = state.object_angvels.get(name, [])
    if not valid_pose(pose) or len(velocity) != 3 or len(spin) != 3:
        return None
    if not all(map(isfinite, velocity + spin)):
        return None

    p = episode.prompt.functional_checker_params
    table = episode.scene.background
    x, y, z = pose.pos
    # World direction of the cup axis. Yaw and the quaternion sign are immaterial.
    w, i, j, k = pose.quat_wxyz
    ax, ay, az = Rotation.from_quat([i, j, k, w]).apply([0, 0, 1]).tolist()
    h, r = p["half_height_m"], p["radius_m"]
    tx, ty = table.table_center_xy
    sx, sy = table.table_size_xy
    return {
        "tilt_rad": acos(max(-1.0, min(1.0, az))),
        "rim_gap_m": z + h * az - r * hypot(ax, ay) - table.table_height,
        "base_gap_m": z - h * az - r * hypot(ax, ay) - table.table_height,
        "base_within_table": abs(x - h * ax - tx) + r <= sx / 2 and abs(y - h * ay - ty) + r <= sy / 2,
        "speed_m_s": hypot(*velocity),
        "spin_rad_s": hypot(*spin),
        "dropped": z < episode.drop_height_m,
    }


def _settled(m, episode):
    p = episode.prompt.functional_checker_params
    return (
        not m["dropped"]
        and m["base_within_table"]
        and m["tilt_rad"] <= episode.goals[-1].rot_tol_rad
        and abs(m["base_gap_m"]) <= p["support_tol_m"]
        and m["speed_m_s"] <= p["max_speed_m_s"]
        and m["spin_rad_s"] <= p["max_spin_rad_s"]
    )


@register_functional_checker("mug_upright")
def mug_upright(state: FullSimState, episode: EpisodeSpec) -> bool:
    """Instantaneous check. The task also requires an inverted start and a hold."""
    m = _measure(state, episode)
    return m is not None and _settled(m, episode)


@register_task
class MugFlippingTask(BaseTask):
    task_id = "mug_flipping"
    tracks = (TrackId.TRACK4_LANGUAGE_ATOMIC,)
    functional_checker_id = "mug_upright"
    available_skills = ("mug_flipping",)

    def build_episode(self, track: TrackId, *, seed=0, demo_video_path=None) -> EpisodeSpec:
        if track not in self.tracks:
            raise ValueError(f"{self.task_id} does not support {track.value}")
        layout = LayoutManager(seed)
        x, y = layout.sample_xy(MUG_X_RANGE, MUG_Y_RANGE)
        scene = SceneSpec(
            robot_id="ur5e_wuji2",
            hand_mode="single_right",
            objects=[make_mug(x, y, inverted=True)],
            background=mug_background(),
        )
        goal = GoalSpec(
            goal_id="stand_mug",
            skill=self.task_id,
            target_object_id="mug",
            target_object_pose=Pose6D(pos=[x, y, HALF_HEIGHT]),
            pos_tol_m=0.03,
            rot_tol_rad=radians(8),
            hold_steps=15,
            max_steps=500,
        )
        return EpisodeSpec(
            episode_id=f"{track.value}_{self.task_id}_{seed}",
            track=track,
            skill=self.task_id,
            source_dataset="procedural",
            source_sequence=f"{self.task_id}_{seed}",
            scene=scene,
            goals=[goal],
            prompt=PromptContext(
                language_instruction="Flip the upside-down mug upright and leave it standing on the table.",
                functional_checker_id=self.functional_checker_id,
                functional_checker_params={
                    "half_height_m": HALF_HEIGHT,
                    "radius_m": RADIUS,
                    "support_tol_m": 0.002,
                    "max_speed_m_s": 0.015,
                    "max_spin_rad_s": 0.25,
                },
            ),
            drop_height_m=-0.001,
            max_episode_steps=goal.max_steps,
            metadata={"task_id": self.task_id, "seed": seed},
        )

    started_inverted: bool | None = None

    def reset(self, *, seed):
        self.started_inverted = None

    def extract_signals(self, state, env):
        episode = env.episode
        m = _measure(state, episode)
        if m is None:
            return {}
        # Runtime evaluation begins on the first post-action physics sample.
        if self.started_inverted is None:
            self.started_inverted = (
                m["tilt_rad"] >= pi - episode.goals[-1].rot_tol_rad
                and abs(m["rim_gap_m"]) <= episode.prompt.functional_checker_params["support_tol_m"]
                and m["base_within_table"]
            )
        m["started_inverted"] = self.started_inverted
        m["functional_success"] = self.started_inverted and _settled(m, episode)
        return m

    def run_reward(self, evaluation, episode, control_dt):
        evaluation.check(
            lambda s: s["functional_success"],
            hold_s=(episode.goals[-1].hold_steps - 1) * control_dt,
        )
        evaluation.fail("dropped", lambda s: s["dropped"])
        for key in (
            "started_inverted",
            "tilt_rad",
            "base_gap_m",
            "base_within_table",
            "speed_m_s",
            "spin_rad_s",
        ):
            evaluation.metric(key, key)
