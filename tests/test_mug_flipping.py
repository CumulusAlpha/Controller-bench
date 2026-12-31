"""Mug flipping geometry, transition history and Motrix workspace checks."""

from math import cos, pi, radians, sin, sqrt

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.registry import load_robot_config
from controller_bench.core.scene import resolve_robot_mjcf
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import ActionCmd, FullSimState, Pose6D
from controller_bench.runners.task_runner import TaskDatasetBuilder
from controller_bench.runtime import TaskRuntime
from controller_bench.runtime.evaluation import EvaluationManager
from controller_bench.tasks.mug_flipping import (
    MUG_X_RANGE,
    MUG_Y_RANGE,
    MugFlippingTask,
    mug_upright,
)

TRACK = TrackId.TRACK5_FUNCTIONAL


def build(seed=7):
    return TaskDatasetBuilder(TRACK).build(task_id="mug_flipping", seed=seed)[0]


def test_dataset_round_trip(tmp_path):
    ep = build()
    assert ep == build() and ep.scene != build(8).scene
    assert ep.scene.robot_id == "ur5e_wuji2" and ep.scene.hand_mode == "single_right"
    builder = TaskDatasetBuilder(TRACK)
    path = builder.save_dataset([ep], tmp_path / "dataset.json")
    assert builder.load_dataset(path)[1] == [ep]


def test_default_arm_with_palm_down_and_thin_mug_base():
    scene = build().scene
    robot = load_robot_config(scene.robot_id)
    assert scene.initial_robot_qpos is None
    assert robot.default_qpos[:6] == pytest.approx([0, -1.57, 1.57, 0, pi / 2, 0])
    assert scene.background.preset == "home"
    assert scene.background.table_size_xy == [1.4, 1.6]
    parts = {part.name: part for part in scene.objects[0].parts}
    base, wall = parts["base"], parts["wall_0"]
    assert base.size[1] * 2 == pytest.approx(0.003)
    assert base.pose.pos[2] - base.size[1] == pytest.approx(-0.047)
    assert base.pose.pos[2] + base.size[1] == pytest.approx(wall.pose.pos[2] - wall.size[2])
    assert wall.pose.pos[2] + wall.size[2] == pytest.approx(0.047)
    assert parts["porcelain"].rgba == [0.94, 0.94, 0.94, 1]
    assert parts["porcelain"].contype == parts["porcelain"].conaffinity == 0
    assert parts["handle_0"].rgba[-1] == wall.rgba[-1] == 0


def state(pose, speed=0, spin=0):
    return FullSimState(
        step_index=0,
        sim_time_s=0,
        robot_qpos=[],
        robot_qvel=[],
        hand_pose=Pose6D(),
        object_poses={"mug": pose},
        object_linvels={"mug": [0, speed, 0]},
        object_angvels={"mug": [0, 0, spin]},
    )


@pytest.fixture
def rollout():
    env = BaseTaskEnv()
    ep = env.episode = build()
    task = MugFlippingTask()
    task.reset(seed=7)
    ev = EvaluationManager()
    task.run_reward(ev, ep, 0.02)
    step = 0

    def sample(frame, count=1):
        nonlocal step
        for _ in range(count):
            step += 1
            ev.step(task.extract_signals(frame, env), time_s=step * 0.02)

    return ep, task, ev, sample


def test_flip_allows_translation_and_yaw_but_needs_uninterrupted_hold(rollout):
    ep, _, ev, sample = rollout
    inverted = state(ep.scene.objects[0].initial_pose)
    assert not mug_upright(inverted, ep)
    sample(inverted)
    upright = state(Pose6D(pos=[0.2, 0.4, 0.047], quat_wxyz=[0, 0, 0, -1]))
    assert mug_upright(upright, ep)
    sample(upright, 14)
    assert not ev.done
    sample(state(upright.object_poses["mug"], spin=0.3))
    sample(upright, 14)
    assert not ev.done
    sample(upright)
    assert ev.succeeded and ev.result(truncated=False)["score_0_100"] == 100


def test_reset_forgets_inversion_and_pre_upright_cannot_win(rollout):
    ep, task, ev, sample = rollout
    sample(state(ep.scene.objects[0].initial_pose))
    task.reset(seed=7)
    sample(state(ep.goals[0].target_object_pose), 30)
    assert ev.result(truncated=True)["failure_reason"] == "timeout"
    assert not ev.metrics["started_inverted"]


@pytest.mark.parametrize("tilt", [radians(9), pi / 2, pi])
def test_wrong_orientation_even_at_support_height(rollout, tilt):
    ep, _, ev, sample = rollout
    sample(state(ep.scene.objects[0].initial_pose))
    pose = Pose6D(
        pos=[0, 0.5, 0.047 * abs(cos(tilt)) + 0.038 * sin(tilt)],
        quat_wxyz=[cos(tilt / 2), sin(tilt / 2), 0, 0],
    )
    sample(state(pose), 20)
    assert not ev.done and ev.metrics["tilt_rad"] == pytest.approx(tilt)


@pytest.mark.parametrize(
    "x,z,speed,spin",
    [
        (0.67, 0.047, 0, 0),  # part of the base overhangs the edge
        (0, 0.050, 0, 0),
        (0, 0.044, 0, 0),
        (0, 0.047, 0.016, 0),
        (0, 0.047, 0, 0.26),
    ],
)
def test_upright_but_not_settled_on_table(rollout, x, z, speed, spin):
    ep, _, ev, sample = rollout
    sample(state(ep.scene.objects[0].initial_pose))
    frame = state(Pose6D(pos=[x, 0.55, z]), speed, spin)
    assert not mug_upright(frame, ep)
    sample(frame, 20)
    assert not ev.done


@pytest.mark.parametrize("key", ["object_poses", "object_linvels", "object_angvels", "nan", "zero_quat"])
def test_missing_or_invalid_measurement(rollout, key):
    ep, _, ev, sample = rollout
    sample(state(ep.scene.objects[0].initial_pose))
    frame = state(ep.goals[0].target_object_pose.model_copy(deep=True))
    if key == "nan":
        frame.object_linvels["mug"][1] = float("nan")
    elif key == "zero_quat":
        frame.object_poses["mug"].quat_wxyz = [0] * 4
    else:
        getattr(frame, key).clear()
    sample(frame)
    row = ev.result(truncated=True)
    assert row["failure_reason"] == "missing_observation"
    assert row["score_0_100"] is row["success"] is None


def test_dropped(rollout):
    ep, _, ev, sample = rollout
    sample(state(ep.scene.objects[0].initial_pose))
    sample(state(Pose6D(pos=[0.6, 0.5, -0.003])))
    assert ev.failure_reason == "dropped"


requires_arm = pytest.mark.skipif(
    resolve_robot_mjcf(load_robot_config("ur5e_wuji2")) is None, reason="arm MJCF missing"
)


def _run_flip(runtime, task, second_push):
    """Replay arm commands from the configured home pose for one test location."""
    height2, travel2, push_steps, lift_steps = second_push
    ev = runtime.evaluation_manager
    s = runtime.scene_manager.initial_state
    config = runtime.env.sim.robot_config
    names = config.arm_joint_names + config.hand_joint_names
    home = dict(zip(names, config.default_qpos, strict=True))
    np.testing.assert_allclose(
        s.robot_qpos, [home[name] for name in runtime.robot_manager.joint_names], atol=1e-3
    )
    x, y, _ = s.object_poses["mug"].pos
    q = np.array(s.robot_qpos)
    # Palm normal is local +Y. Curl the fingers without pointing the wrist down.
    palm_down = [0, 0, sqrt(0.5), -sqrt(0.5)]
    fingers = [0.25, -0.4, 0.25, 0.25] + [1.25, 0, 0.35, 0.25] * 4

    def check_palm(state):
        rotation = Rotation.from_quat(np.roll(state.hand_pose.quat_wxyz, -1))
        assert rotation.as_matrix()[2, 1] < -cos(radians(2))

    check_palm(s)
    for dy, height, steps in [
        (-0.19, 0.24, 50),
        (-0.19, 0.174, 22),
        (-0.19, 0.174, 12),
        (-0.015, 0.174, 15),
        (0, 0.174 + 0.105, 14),
        (0, 0.174 + 0.105, 37),
        (-0.13, 0.23, 23),
        (-0.13, height2, 14),
        (-0.13, height2, 10),
        (travel2, height2, push_steps),
        (travel2 + 0.045, height2 + 0.105, lift_steps),
    ]:
        wrist = Pose6D(pos=[x, y + dy, height], quat_wxyz=palm_down)
        arm = runtime.env.sim.solve_arm_ik(wrist, s.robot_qpos)
        target = np.r_[arm, fingers]
        # Ease into the first approach from the default shoulder and elbow angles.
        fractions = np.linspace(0, 1, steps + 1)[1:]
        if s.step_index == 0:
            fractions = (1 - np.cos(np.pi * fractions)) / 2
        for u in fractions:
            action = ActionCmd(joint_targets=(q + (target - q) * u).tolist())
            s = runtime.step(task, s, action)
            check_palm(s)
            if ev.done:
                return
        q = target
    hold = ActionCmd(joint_targets=q.tolist())
    while not ev.done and s.step_index < runtime.env.episode.max_episode_steps:
        s = runtime.step(task, s, hold)
        check_palm(s)


def _assert_reachable(ep, second_push):
    runtime = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
    with runtime.session(ep) as task:
        _run_flip(runtime, task, second_push)
        ev = runtime.evaluation_manager
        assert ev.succeeded, ev.result(truncated=True)
        assert ev.metrics["started_inverted"] and ev.metrics["tilt_rad"] < radians(8)


@requires_arm
def test_mug_spawn_region_below_home_thumb():
    ep = build()
    runtime = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
    with runtime.session(ep):
        state = runtime.scene_manager.initial_state
        thumb_xy = np.array(state.fingertip_poses["thumb"].pos[:2])
        wrist_xy = np.array(state.hand_pose.pos[:2])
        radius = ep.prompt.functional_checker_params["radius_m"]
        # At every corner the thumb projects inside the mug, on its side of the wrist.
        for x in MUG_X_RANGE:
            for y in MUG_Y_RANGE:
                assert np.linalg.norm([x, y] - thumb_xy) < radius
                assert (x - wrist_xy[0]) * (thumb_xy[0] - wrist_xy[0]) > 0


@requires_arm
def test_motrix_flip_seed_7():
    _assert_reachable(build(), (0.156, 0.05, 15, 22))


# Each boundary fixture has its own second push (wrist height, Y offset, push and lift steps).
# A successful rollout demonstrates reachability without assuming a single robust trajectory.
@requires_arm
@pytest.mark.parametrize(
    "x,y,second_push",
    [
        (MUG_X_RANGE[0], MUG_Y_RANGE[0], (0.154, 0.045, 20, 16)),
        (MUG_X_RANGE[0], MUG_Y_RANGE[1], (0.1544, 0.0646, 14, 14)),
        (MUG_X_RANGE[1], MUG_Y_RANGE[0], (0.156, 0.05, 15, 22)),
        (MUG_X_RANGE[1], MUG_Y_RANGE[1], (0.1558, 0.0446, 17, 26)),
        (sum(MUG_X_RANGE) / 2, sum(MUG_Y_RANGE) / 2, (0.156, 0.05, 15, 22)),
    ],
)
def test_mug_within_reach_at_corners_and_center(x, y, second_push):
    ep = build()
    ep.scene.objects[0].initial_pose.pos[:2] = [x, y]
    ep.goals[0].target_object_pose.pos[:2] = [x, y]
    _assert_reachable(ep, second_push)
