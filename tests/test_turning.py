"""Socket geometry, signed rotor displacement, continuity and guided and idle Motrix runs."""

import json
from math import radians
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from controller_bench.adapters import HoldController
from controller_bench.core.registry import GLOBAL_REGISTRY, REPO_ROOT, load_robot_config
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import FullSimState, Pose6D
from controller_bench.runtime.evaluation import EvaluationManager
from draft_scripts.turn_demo import record
from tracks.track4_language_atomic.tasks.key_unlocking import KeyUnlockingTask
from tracks.track4_language_atomic.tasks.key_unlocking.policy import ScriptPolicy as Key
from tracks.track4_language_atomic.tasks.screw_driving import ScrewDrivingTask
from tracks.track4_language_atomic.tasks.screw_driving.policy import (
    ScriptPolicy as Driver,
)
from tracks.track4_language_atomic.turn_task import rotation

TRACK = TrackId.TRACK4_LANGUAGE_ATOMIC


def sample(ep, angle, *, depth=2.0, speed=0.25, offset=(0, 0, 0.00025), slip=0):
    tool, rotor = ep.scene.objects
    initial = rotor.initial_pose
    turn = rotation(initial) * Rotation.from_euler("z", -radians(angle))
    position = np.array(initial.pos)
    if rotor.name == "screw":
        position[2] -= depth / 1000
    bit = turn * Rotation.from_euler("z", radians(slip))
    poses = {
        rotor.name: Pose6D.from_pos_quat_xyzw(position, turn.as_quat()),
        tool.name: Pose6D.from_pos_quat_xyzw(
            position + turn.apply(offset), bit.as_quat()
        ),
    }
    return FullSimState(
        step_index=0,
        sim_time_s=0,
        robot_qpos=[],
        robot_qvel=[],
        hand_pose=Pose6D(),
        object_poses=poses,
        object_hinge_angles={rotor.name: radians(angle)},
        object_angvels={rotor.name: [0, 0, speed]},
    )


def check(ep, state):
    return GLOBAL_REGISTRY.get("functional_checkers", ep.prompt.functional_checker_id)(
        state, ep
    )


@pytest.mark.parametrize(
    "task,angle", [(ScrewDrivingTask, 180), (KeyUnlockingTask, 85)]
)
def test_turn(task, angle):
    task = task()
    ep = task.build_episode(TRACK, seed=7)
    assert ep == task.build_episode(TRACK, seed=7)
    task.reset(seed=7)
    assert ep != task.build_episode(TRACK, seed=8)
    assert (
        ep.scene.objects[1].initial_pose
        != task.build_episode(TRACK, seed=8).scene.objects[1].initial_pose
    )
    assert not check(ep, sample(ep, 0, depth=0))
    assert not check(ep, sample(ep, -45))
    assert not check(ep, sample(ep, angle - 0.01))
    assert not check(ep, sample(ep, 0, slip=-angle))
    assert not check(ep, sample(ep, angle, speed=0.25001))
    goal = sample(ep, angle)
    assert check(ep, goal)
    goal.object_poses[ep.goals[0].target_object_id].quat_wxyz = [
        -v for v in goal.object_poses[ep.goals[0].target_object_id].quat_wxyz
    ]
    assert check(ep, goal)
    env = SimpleNamespace(episode=ep)
    ev = EvaluationManager()
    task.run_reward(ev, ep, 0.02)
    task.extract_signals(sample(ep, 0), env)
    positive = task.extract_signals(goal, env)
    for i in range(25):
        ev.step(positive, time_s=i * 0.02)
    assert not ev.done
    ev.step(task.extract_signals(sample(ep, angle, speed=0.3), env), time_s=0.50)
    for i in range(26, 51):
        ev.step(positive, time_s=i * 0.02)
    assert not ev.done
    ev.step(positive, time_s=1.02)
    assert ev.succeeded
    for missing in [*ep.scene.objects, "velocity"] + ([] if task.key else ["hinge"]):
        ev.reset()
        task.run_reward(ev, ep, 0.02)
        invalid = goal.model_copy(deep=True)
        if missing == "hinge":
            invalid.object_hinge_angles.clear()
        elif missing == "velocity":
            invalid.object_angvels.clear()
        else:
            del invalid.object_poses[missing.name]
        ev.step(task.extract_signals(invalid, env), time_s=0)
        result = ev.result(truncated=True)
        assert result["failure_reason"] == "missing_observation"
        assert result["success"] is None and result["score_0_100"] is None


def test_screw_depth_and_wrap():
    ep = ScrewDrivingTask().build_episode(TRACK, seed=7)
    assert check(ep, sample(ep, 199))
    assert check(ep, sample(ep, 720, depth=2.5))
    assert not check(ep, sample(ep, -180))
    assert not check(ep, sample(ep, -540))
    assert not check(ep, sample(ep, 199, depth=1.999))
    assert not check(ep, sample(ep, 179, depth=2.8))
    assert not check(ep, sample(ep, 195, offset=(0, 0, -0.2)))


def test_key_continuous_engagement():
    task = KeyUnlockingTask()
    ep = task.build_episode(TRACK, seed=7)
    assert check(ep, sample(ep, 95, offset=(0, 0, 0.004)))
    assert not check(ep, sample(ep, 95.01))
    assert not check(ep, sample(ep, 90, offset=(0.002, 0, 0)))
    assert not check(ep, sample(ep, 90, slip=10))
    ev = EvaluationManager()
    task.run_reward(ev, ep, 0.02)
    task.reset(seed=7)
    for i, state in enumerate([sample(ep, 0), sample(ep, 30, offset=(0, 0, 0.0041))]):
        ev.step(
            task.extract_signals(state, SimpleNamespace(episode=ep)), time_s=i * 0.02
        )
    assert ev.failure_reason == "key_disengaged"
    task.reset(seed=7)
    ev.reset()
    task.run_reward(ev, ep, 0.02)
    env = SimpleNamespace(episode=ep)
    flat = sample(ep, 0)
    flat.object_poses["key"] = ep.scene.objects[0].initial_pose
    ev.step(task.extract_signals(flat, env), time_s=0)
    assert not ev.done and not task.inserted
    ev.step(task.extract_signals(sample(ep, 6), env), time_s=0.02)
    assert ev.failure_reason == "turn_before_insertion"


def test_household_solids():
    trimesh = pytest.importorskip("trimesh")
    for name, size in [
        ("house_key", [24, 2.2, 51]),
        ("blade", [11, 6, 79]),
        ("m8_pan", [14.5, 14.5, 29.36]),
        ("m8_insert", [16, 16, 13.75]),
    ]:
        mesh = trimesh.load(REPO_ROOT / "assets/tools/meshes/turning" / f"{name}.stl")
        assert mesh.is_volume and mesh.body_count == 1
        assert mesh.extents * 1000 == pytest.approx(size)


def test_slotted_blade_profile():
    trimesh = pytest.importorskip("trimesh")
    mesh = trimesh.load(REPO_ROOT / "assets/tools/meshes/turning/blade.stl")
    driver, _ = ScrewDrivingTask().build_episode(TRACK).scene.objects
    bit = next(p for p in driver.parts if p.name == "bit")
    assert bit.pose.pos[2] == bit.size[2]

    # Both faces in the screw slot stay parallel and match the contact box.
    def section(z_mm):
        cut = mesh.section([0, 0, 1], [0, 0, z_mm / 1000])
        return np.ptp(cut.vertices[:, :2], axis=0)

    for z in (0.5, 2, 3.4):
        assert section(z) == pytest.approx(2 * np.array(bit.size[:2]))
    profile = np.array([section(z) for z in range(4, 18)])
    assert np.all(np.diff(profile[:, 0]) < 0)
    assert np.all(np.diff(profile[:, 1]) > 0)
    assert profile[-1] == pytest.approx([0.006, 0.006], abs=1e-7)


@pytest.mark.parametrize("policy", [Key, Driver])
def test_motrix_turn(tmp_path, policy):
    mx = pytest.importorskip("motrixsim")
    robot = load_robot_config("floating_wuji2")
    assert robot.joint_names[6:] == load_robot_config("wuji2").joint_names
    out = tmp_path / policy.skill
    row = record(policy.skill, policy(), 7, out, guided=True)
    assert row["success"] and row["api_valid"] and not row["missing_signals"]
    assert row["diagnostic_only"] and row["tool_contact_steps"] > 0
    assert row["action_modes"] == ["joint_position"]
    assert not (out / "result.json").exists()
    trace = json.loads((out / "trace.json").read_text())
    assert trace[-1]["held"] == 26 and not any(t["success"] for t in trace[:-1])
    assert abs(trace[0]["metrics"]["turn_deg"]) < 1
    assert np.max(np.abs([t["qpos"][:6] for t in trace])) < 1e-5
    if policy is Key:
        assert not trace[0]["metrics"]["engaged"]
        assert trace[-1]["metrics"]["engaged"]
    else:
        assert row["sdf_geoms"] == ["screw_m8_pan", "insert_thread"]
        assert row["thread_contact_steps"] > 0
        assert row["metrics"]["turn_deg"] > 720
        assert row["metrics"]["depth_mm"] == pytest.approx(
            row["metrics"]["turn_deg"] / 360 * 1.25, abs=0.05
        )
    idle = record(policy.skill, HoldController(), 7, out / "idle")
    assert idle["failure_reason"] == "timeout" and not idle["missing_signals"]
    assert abs(idle["metrics"]["turn_deg"]) < 10
    asset = REPO_ROOT / "assets/tools/mjcf" / f"{policy.skill}.xml"
    model = mx.load_model(str(asset))
    for name in row["sdf_geoms"]:
        indices = model.low.get_collider_indices(name)
        assert indices and all(
            model.low.colliders[i].shape == int(mx.low.ColliderShape.Sdf)
            for i in indices
        )


def test_floating_schema_and_joint_order():
    from controller_bench.runtime.robot import RobotManager

    robot = load_robot_config("floating_wuji2")
    manager = RobotManager()
    sim = SimpleNamespace(
        robot_config=robot, actuator_joint_names=list(reversed(robot.joint_names))
    )
    manager.initialize(SimpleNamespace(env=SimpleNamespace(sim=sim)))
    manager.reset()
    schema = manager.action_schema()
    assert schema["wrist_joint_names"] == robot.joint_names[:6]
    assert len(schema["hand_joint_names"]) == 20
    assert schema["modes"]["absolute_qpos"]["units"] == ["rad"] * 23 + ["m"] * 3
    policy = Key()
    policy.reset(
        {"robot_id": robot.robot_id, "skill": policy.skill, "action_schema": schema}
    )
    initial = list(range(26))
    policy.act(SimpleNamespace(proprio={"robot_qpos": initial}))
    cmd = policy.act(SimpleNamespace(proprio={"robot_qpos": [0] * 26}))
    assert cmd.joint_targets == initial
