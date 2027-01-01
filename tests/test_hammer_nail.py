"""Physical replay, signal validity, and the complete impact-to-hold sequence."""

import pytest
from fixtures.tool_agent import ObservedPoseAgent

from controller_bench.adapters import HoldController
from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.registry import load_robot_config
from controller_bench.core.scene import resolve_robot_mjcf
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import FullSimState, Pose6D
from controller_bench.runners.task_runner import TaskDatasetBuilder, TaskEvaluator
from controller_bench.runtime.evaluation import EvaluationManager
from tracks.track4_language_atomic.tasks.hammer_nail.policy import ScriptPolicy
from tracks.track4_language_atomic.tasks.hammer_nail.task import (
    HammerNailTask,
    nail_seated,
)

T4 = TrackId.TRACK4_LANGUAGE_ATOMIC
T6 = TrackId.TRACK6_VIDEO_CONDITIONED


def build(track=T4, seed=7, video=None):
    return TaskDatasetBuilder(track).build(task_id="hammer_nail", seed=seed, demo_video_path=video)[0]


def test_pair_and_round_trip(tmp_path):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fixture for path validation")
    ep = build()
    other = build(T6, video=str(video))
    assert ep == build() and ep.scene != build(seed=8).scene
    assert ep.scene == other.scene and ep.goals == other.goals
    assert ep.prompt.functional_checker_params == other.prompt.functional_checker_params
    assert ep.prompt.functional_checker_id == other.prompt.functional_checker_id
    assert ep.max_episode_steps == other.max_episode_steps
    assert not other.prompt.language_instruction and not ep.prompt.demo_video_path
    builder = TaskDatasetBuilder(T4)
    assert builder.load_dataset(builder.save_dataset([ep], tmp_path / "dataset.json"))[1] == [ep]


@pytest.fixture
def rollout():
    env = BaseTaskEnv()
    env.episode = build()
    task = HammerNailTask()
    task.reset(seed=7)
    evaluation = EvaluationManager()
    task.run_reward(evaluation, env.episode, 0.02)
    x, y, z = env.episode.scene.objects[1].initial_pose.pos

    def sample(step, *, depth=0.030, gap=0.060, speed=0.0, offset=0.0, drift=0.0, missing=False):
        state = FullSimState(
            step_index=step,
            sim_time_s=step * 0.02,
            robot_qpos=[],
            robot_qvel=[],
            hand_pose=Pose6D(),
            object_poses={
                "nail": Pose6D(pos=[x + drift, y, z - depth]),
                "hammer": Pose6D(pos=[x + 0.110 + offset, y, z - depth + 0.003 + gap + 0.042]),
            },
            object_linvels={} if missing else {"nail": [0, 0, -speed]},
        )
        evaluation.step(task.extract_signals(state, env), time_s=state.sim_time_s)
        return state

    return env.episode, sample, evaluation


def test_impact_and_ten_consecutive_samples(rollout):
    ep, sample, evaluation = rollout
    assert not nail_seated(sample(1, depth=0, gap=0.07), ep)
    sample(2, depth=0.009, gap=0, speed=0.4)
    for i in range(3, 12):
        sample(i)
    assert not evaluation.done
    sample(12, speed=0.006)  # resets hold
    for i in range(13, 22):
        sample(i)
    assert not evaluation.done
    sample(22)
    assert evaluation.succeeded and evaluation.result(truncated=False)["score_0_100"] == 100


@pytest.mark.parametrize(
    "change",
    [
        {"depth": 0.024},
        {"depth": 0.035},
        {"drift": 0.002},
        {"speed": 0.01},
        {"gap": 0.005},
    ],
)
def test_terminal_negatives(rollout, change):
    ep, sample, evaluation = rollout
    sample(1, depth=0, gap=0.070)
    sample(2, depth=0.009, gap=0, speed=0.4)
    for i in range(3, 15):
        assert not nail_seated(sample(i, **change), ep)
    assert not evaluation.succeeded


@pytest.mark.parametrize("strike", [{"offset": 0.05}, {"speed": 0.0}])
def test_no_credit_for_a_miss_or_a_preseated_nail(rollout, strike):
    _ep, sample, evaluation = rollout
    sample(1, depth=0, gap=0.070)
    sample(2, **({"depth": 0.009, "gap": 0, "speed": 0.4} | strike))
    for i in range(3, 15):
        sample(i)
    assert not evaluation.succeeded
    assert evaluation.result(truncated=True)["stage_points"]["strike"] == 0


def test_missing_velocity(rollout):
    _, sample, evaluation = rollout
    sample(1, missing=True)
    row = evaluation.result(truncated=True)
    assert row["failure_reason"] == "missing_observation"
    assert row["success"] is row["score_0_100"] is None


def test_drop(rollout):
    _, sample, evaluation = rollout
    sample(1, depth=0, gap=0.08)
    sample(2, gap=-0.088)
    assert evaluation.failure_reason == "dropped"


@pytest.mark.skipif(
    resolve_robot_mjcf(load_robot_config("ur5e_wuji2")) is None,
    reason="external arm MJCF",
)
def test_motrix_controls():
    evaluator = TaskEvaluator(T4)
    ep = build()

    def run(controller, limit=None):
        return evaluator.evaluate([ep], controller, agent=ObservedPoseAgent("nail"), max_steps=limit)["episodes"][0]

    hold = run(HoldController())
    assert hold["failure_reason"] == "timeout" and hold["score_0_100"] == 0
    assert abs(hold["metrics"]["depth_m"]) < 1e-5
    assert hold["api_valid"] and not hold["missing_signals"]
    assert hold["steps_taken"] == ep.max_episode_steps
    assert abs(hold["metrics"]["peak_lift_m"]) < 0.001
    assert abs(hold["metrics"]["vertical_cos"]) < 0.01
    assert hold["robot_id"] == "ur5e_wuji2"
    assert hold["action_modes"] == ["joint_position"]


def test_flat_without_supports():
    ep = build()
    assert "flat_v2" in ep.episode_id
    props = {g["name"] for g in ep.scene.background.static_props}
    assert not {"head_rest", "grip_rest"} & props
    h = ep.scene.objects[0]
    assert h.vertical_slide is None and 0.017 < h.initial_pose.pos[2] < 0.020
    with pytest.raises(ValueError, match="Cradle-only"):
        ScriptPolicy().reset({"episode_id": ep.episode_id})


def test_tipping_with_head_on_table_does_not_earn_lift(rollout):
    from scipy.spatial.transform import Rotation

    ep, _, _ = rollout
    env = BaseTaskEnv()
    env.episode = ep
    rot = Rotation.from_euler("xyz", [-1.570796, -0.5, 0])
    pose = Pose6D.from_pos_quat_xyzw([0, 0.6, 0.023 + 0.11 * 0.47942554], rot.as_quat().tolist())
    state = FullSimState(
        step_index=1,
        sim_time_s=0.02,
        robot_qpos=[],
        robot_qvel=[],
        hand_pose=Pose6D(),
        object_poses={"hammer": pose, "nail": ep.scene.objects[1].initial_pose},
        object_linvels={"nail": [0, 0, 0]},
    )
    task = HammerNailTask()
    task.reset(seed=7)
    signals = task.extract_signals(state, env)
    assert not signals["lifted"] and not signals["dropped"]


@pytest.mark.skipif(
    resolve_robot_mjcf(load_robot_config("ur5e_wuji2")) is None, reason="external arm MJCF"
)
@pytest.mark.parametrize("offset", [0.0, 0.05])
def test_free_fall_checks_strike_but_cannot_replace_withdrawal(offset):
    ep = build()
    x, y, z = ep.scene.objects[1].initial_pose.pos
    ep.scene.objects[0].initial_pose = Pose6D(pos=[x + 0.11 + offset, y, z + 0.145])
    row = TaskEvaluator(T4).evaluate(
        [ep], HoldController(), agent=ObservedPoseAgent("nail"), max_steps=35
    )["episodes"][0]
    assert row["failure_reason"] == "timeout" and not row["success"]
    assert bool(row["stage_points"]["strike"]) == (offset == 0)
    if offset == 0:
        assert row["metrics"]["depth_m"] >= 0.025
        assert row["metrics"]["clearance_m"] < 0.016
    else:
        assert abs(row["metrics"]["peak_depth_m"]) < 1e-5


def test_no_legacy_fallback(tmp_path, monkeypatch):
    from controller_bench.core.scene import resolve_wuji2_right

    monkeypatch.setenv("WUJI2_MODEL_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="WUJI2_MODEL_DIR"):
        resolve_wuji2_right()


def test_direct_hand2_mount(tmp_path):
    import xml.etree.ElementTree as ET

    from controller_bench.core.scene import compose_scene_mjcf, resolve_wuji2_right

    ep = build()
    assert ep.scene.robot_id == "ur5e_wuji2"
    cfg = load_robot_config(ep.scene.robot_id)
    assert cfg.mounted_hand_model == "wujihand2_2-right"
    if resolve_robot_mjcf(cfg) is None:
        pytest.skip("External arm asset")
    assert ET.parse(resolve_wuji2_right()).getroot().get("model") == cfg.mounted_hand_model
    path, _ = compose_scene_mjcf(ep.scene, tmp_path / "scene.xml")
    root = ET.parse(path)
    mount = root.find(".//body[@name='wrist_3_link']/body[@name='wuji2:r_mount']")
    assert mount is not None
    assert mount.find("body[@name='wuji2:r_wrist']") is not None
    assert len(mount.findall(".//joint")) == 20
    assert all(
        mount.find(f".//body[@name='{name}']") is not None for name in cfg.fingertip_bodies.values()
    )
    assert [
        a.get("joint") for a in root.findall("actuator/*")
    ] == cfg.arm_joint_names + cfg.hand_joint_names
    assert "wuji_docking_mesh" not in path.read_text()
    assert "wuji_mount" not in path.read_text()
    assert "right_palm_link" not in path.read_text()
