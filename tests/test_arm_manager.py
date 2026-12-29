"""Action and observation contracts without external meshes or a simulator."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from controller_bench.core import ActionCmd, FullSimState, Pose6D
from controller_bench.runtime.managers import RobotManager


@pytest.fixture
def setup_robot():
    cfg = SimpleNamespace(arm_joint_names=["a", "b"], hand_joint_names=["thumb", "index"])
    sim = SimpleNamespace(
        robot_config=cfg,
        actuator_joint_names=["thumb", "b", "index", "a"],
        solve_arm_ik=Mock(return_value=[0.6, 0.7]),
    )
    state = FullSimState(
        step_index=0,
        sim_time_s=0,
        robot_qpos=[0.1, 0.2, 0.3, 0.4],
        robot_qvel=[0.0] * 4,
        hand_pose=Pose6D(pos=[1, 2, 3]),
    )
    env = SimpleNamespace(sim=sim, step=Mock(return_value=state))
    manager = RobotManager()
    manager.initialize(SimpleNamespace(env=env))
    manager.reset()
    return manager, env, state


def test_action_schema_and_observation_deltas(setup_robot):
    m, env, state = setup_robot
    modes = json.loads(json.dumps(m.action_schema()))["modes"]
    assert modes["absolute_qpos"]["names"] == env.sim.actuator_joint_names
    assert modes["delta_eef_pose"]["names"][-2:] == ["thumb", "index"]
    assert modes["absolute_eef_pose"]["shape"] == [11]
    initial = m.proprio(state)
    assert initial["arm_qpos"] == {"absolute": [0.4, 0.2], "delta": [0, 0]}
    assert initial["arm_eef_rot6d"]["absolute"] == [1, 0, 0, 0, 1, 0]
    state.hand_pose.pos[0] += 0.25
    state.robot_qpos[0] += 0.15
    second = m.proprio(state)
    assert second["arm_eef_pos"]["delta"] == [0.25, 0, 0]
    assert second["hand_qpos"]["delta"] == pytest.approx([0.15, 0])
    m.reset()
    assert m.proprio(state)["hand_qpos"]["delta"] == [0, 0]


@pytest.mark.parametrize("mode", ["absolute_qpos", "joint_position", "delta_qpos", "joint_delta"])
def test_joint_modes_keep_actuator_order(setup_robot, mode):
    m, env, state = setup_robot
    m.apply_action(ActionCmd(mode=mode, joint_targets=[0.1] * 4), state)
    cmd = env.step.call_args.args[0]
    assert cmd.mode == "joint_position"
    expected = [0.2, 0.3, 0.4, 0.5] if "delta" in mode else [0.1] * 4
    assert cmd.joint_targets == pytest.approx(expected)
    env.sim.solve_arm_ik.assert_not_called()


def test_eef_scatter_and_delta_reference_across_modes_and_resets(setup_robot):
    m, env, state = setup_robot
    ik = env.sim.solve_arm_ik
    # +90 degrees around Z. Non-unit columns exercise orthogonalization.
    m.apply_action(
        ActionCmd(mode="absolute_eef_pose", joint_targets=[4, 5, 6, 0, 2, 0, -1, 1, 0, 0.8, 0.9]), state
    )
    pose = ik.call_args.args[0]
    assert pose.orientation_error_rad(Pose6D(quat_wxyz=[1, 0, 0, 1])) < 1e-6
    assert env.step.call_args.args[0].joint_targets == pytest.approx([0.8, 0.7, 0.9, 0.6])
    delta = ActionCmd(mode="delta_eef_pose", joint_targets=[0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.02, -0.03])
    m.apply_action(delta, state)
    assert ik.call_args.args[0].pos == pytest.approx([4.1, 5, 6])
    assert ik.call_args.args[0].orientation_error_rad(pose) < 1e-6
    assert env.step.call_args.args[0].joint_targets == pytest.approx([0.12, 0.7, 0.27, 0.6])
    m.reset()
    m.apply_action(delta, state)
    assert ik.call_args.args[0].pos == pytest.approx([1.1, 2, 3])
    m.apply_action(ActionCmd(joint_targets=[0] * 4), state)
    m.apply_action(delta, state)
    assert ik.call_args.args[0].pos == pytest.approx([1.1, 2, 3])


def test_pose_convenience_and_failed_ik_do_not_advance_reference(setup_robot):
    m, env, state = setup_robot
    ik = env.sim.solve_arm_ik
    cmd = ActionCmd(joint_targets=[0.2, 0.3], wrist_pose_target=Pose6D(pos=[3, 4, 5]))
    m.apply_action(cmd, state)
    assert ik.call_args.args[0] == cmd.wrist_pose_target
    delta = ActionCmd(mode="joint_delta", joint_targets=[0, 0], wrist_pose_target=Pose6D(pos=[1, 0, 0]))
    ik.side_effect = ValueError("unreachable")
    with pytest.raises(ValueError, match="unreachable"):
        m.apply_action(delta, state)
    assert env.step.call_count == 1
    ik.side_effect = None
    m.apply_action(delta, state)
    assert ik.call_args.args[0].pos == [4, 4, 5]


@pytest.mark.parametrize(
    "values", [[0] * 10, [0] * 11, [0, 0, 0, 1, 0, 0, 2, 0, 0, 0, 0], [float("nan")] * 11]
)
def test_bad_eef_commands_never_reach_physics(setup_robot, values):
    m, env, state = setup_robot
    with pytest.raises(ValueError):
        m.apply_action(ActionCmd(mode="absolute_eef_pose", joint_targets=values), state)
    env.step.assert_not_called()
    env.sim.solve_arm_ik.assert_not_called()


def test_fixed_palm_rejects_eef_commands(setup_robot):
    m, env, state = setup_robot
    env.sim.robot_config.arm_joint_names = []
    m.reset()
    assert m.proprio(state) == {}
    with pytest.raises(ValueError, match="arm"):
        m.apply_action(ActionCmd(mode="delta_eef_pose", joint_targets=[0] * 13), state)
    env.step.assert_not_called()
