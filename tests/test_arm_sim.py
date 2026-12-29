"""Arm backend contracts. The integration cases require the external UR5e + Wuji MJCF."""

import ast
from pathlib import Path

import numpy as np
import pytest
from fixtures import task_plugin  # noqa: F401
from fixtures.tool_agent import ObservedPoseAgent
from scipy.spatial.transform import Rotation

from controller_bench.adapters import HoldController, S0SocketServer, SocketS0Controller
from controller_bench.core import (
    ActionCmd,
    BaseTaskEnv,
    ObjectSpec,
    Pose6D,
    SceneSpec,
    TrackId,
)
from controller_bench.core.arm_ik import _solve_delta
from controller_bench.core.registry import REPO_ROOT, load_robot_config
from controller_bench.core.scene import compose_scene_mjcf, resolve_robot_mjcf
from controller_bench.core.sim_backend import UniLabSimWrapper
from controller_bench.runtime import TaskRuntime
from controller_bench.tasks import get_task


def test_simulator_imports_go_through_unisim():
    for path in (REPO_ROOT / "src/controller_bench").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            assert all(name.split(".")[0] != "motrixsim" for name in modules), path


def test_ik_rotates_distal_joint_with_its_parent():
    # Two hinges, with a 0.5 m offset between the perpendicular axes.
    z = Rotation.from_rotvec([0, 0, 0.19])
    y = Rotation.from_rotvec([0, 0.21, 0])
    offset = np.array([0.5, 0, 0])
    goal = Pose6D.from_pos_quat_xyzw(z.apply(offset + y.apply(offset)).tolist(), (z * y).as_quat().tolist())
    delta = _solve_delta(
        2 * offset, Rotation.identity(), np.array([[0, 0, 1], [0, 1, 0]], dtype=float),
        np.array([np.zeros(3), offset]), goal, np.zeros(2),
    )
    np.testing.assert_allclose(delta, [0.19, 0.21], atol=1e-6)


def test_missing_arm_never_falls_back_to_fixed_hand(tmp_path):
    cfg = load_robot_config("ur5e_wuji2")
    cfg.mjcf_candidates = []
    assert len(cfg.arm_joint_names) == 6
    assert len(cfg.hand_joint_names) == 20
    assert len(cfg.default_qpos) == cfg.num_actuated_joints == 26
    with pytest.raises(FileNotFoundError, match="Arm MJCF"):
        compose_scene_mjcf(SceneSpec(robot_id=cfg.robot_id), tmp_path / "scene.xml", robot_config=cfg)


@pytest.fixture
def robot():
    cfg = load_robot_config("ur5e_wuji2")
    if resolve_robot_mjcf(cfg) is None:
        pytest.skip("Bundled UR5e/Wuji2 model not installed")
    return cfg


def test_arm_ik_isolated_world_frame_and_unreachable_target(robot):
    # Non-identity root and a free object exercise both pose and joint-index conventions.
    obj = ObjectSpec(object_id="cube", initial_pose=Pose6D(pos=[0.2, -0.2, 0.15]))
    scene = SceneSpec(
        robot_id=robot.robot_id,
        objects=[obj],
        initial_robot_base_pose=Pose6D(pos=[0.05, 0.02, 0.0], quat_wxyz=[0.8, 0, 0, 0.6]),
    )
    sim = UniLabSimWrapper(scene)
    try:
        state = sim.reset(object_poses={obj.name: obj.initial_pose})
        assert len(state.robot_qpos) == 26
        assert state.object_poses[obj.name].position_error(obj.initial_pose) < 1e-4
        assert len(state.fingertip_poses) == 5
        before = sim.get_full_state()
        target = state.hand_pose.model_copy(deep=True)
        target.pos[0] += 0.04
        q = sim.solve_arm_ik(target, state.robot_qpos)
        assert len(q) == 6
        assert sim.get_full_state() == before
        with pytest.raises(ValueError, match="converge"):
            sim.solve_arm_ik(Pose6D(pos=[100, 0, 0]), state.robot_qpos)
        with pytest.raises(ValueError, match="quaternion"):
            sim.solve_arm_ik(Pose6D(quat_wxyz=[0] * 4), state.robot_qpos)
        with pytest.raises(ValueError, match="per actuator"):
            sim.step([0.0] * 20)
        assert sim.get_full_state() == before
        for _ in range(30):
            state = sim.step(q + robot.default_qpos[6:])
        assert state.hand_pose.position_error(target) < 0.002
        assert state.hand_pose.orientation_error_rad(target) < 0.005
    finally:
        sim.close()


def test_ik_preserves_pending_force_and_uses_reset_gravity(robot):
    sim = UniLabSimWrapper(SceneSpec(robot_id=robot.robot_id))
    try:
        initial = sim.reset()
        loaded = sim.solve_arm_ik(initial.hand_pose, initial.robot_qpos)
        assert np.linalg.norm(np.subtract(loaded, initial.robot_qpos[:6])) > 0.005

        zero_g = sim.build_physics_shift_payload(gravity_scale=0.0)
        velocities = []
        for solve in (False, True):
            state = sim.reset(randomization=zero_g)
            sim.apply_external_force(sim.eef_body, [6.0, 0.0, 0.0])
            if solve:
                targets = sim.solve_arm_ik(state.hand_pose, state.robot_qpos)
                np.testing.assert_allclose(targets, state.robot_qpos[:6], atol=1e-5)
            velocities.append(sim.step(state.robot_qpos).robot_qvel)
        np.testing.assert_allclose(*velocities, atol=1e-6)
    finally:
        sim.close()


class ArmController(HoldController):
    def reset(self, episode_meta):
        self.meta = episode_meta
        self.poses = []

    def act(self, obs):
        pose = Pose6D.model_validate(obs.proprio["hand_pose"])
        self.poses.append(pose)
        if len(self.poses) == 1:
            xyz = np.array(pose.pos) + [0.04, 0.0, 0.0]
            curr = Rotation.from_quat(np.roll(pose.quat_wxyz, -1))
            rotation = Rotation.from_rotvec([0, 0, 0.08]) * curr
            self.target = Pose6D.from_pos_quat_xyzw(xyz.tolist(), rotation.as_quat().tolist())
            self.values = [*xyz, *rotation.as_matrix().T[:2].ravel(), *obs.proprio["robot_qpos"][6:]]
            self.values[9] += 0.15
        self.thumb = obs.proprio["robot_qpos"][6]
        return ActionCmd(mode="absolute_eef_pose", joint_targets=self.values)


def test_arm_eef_and_hand_together_over_socket(robot, tmp_path: Path):
    ep = get_task("tip_block").build_episode(TrackId.TRACK4_LANGUAGE_ATOMIC)
    ep.scene.robot_id = robot.robot_id
    ep.scene.initial_robot_qpos = robot.default_qpos
    worker = ArmController()
    socket = tmp_path / "arm.sock"
    server = S0SocketServer(worker, socket)
    server.start_background()
    try:
        client = SocketS0Controller(socket)
        try:
            result = TaskRuntime(BaseTaskEnv()).run_episode(
                ep, client, agent=ObservedPoseAgent(), max_steps=30
            )
        finally:
            client.close()
    finally:
        server.stop()
    assert result["steps_taken"] == 30
    assert worker.meta["robot_id"] == result["robot_id"] == robot.robot_id
    assert result["action_modes"] == ["absolute_eef_pose"]
    modes = worker.meta["action_schema"]["modes"]
    assert modes["absolute_eef_pose"]["shape"] == [29]
    assert modes["delta_qpos"]["shape"] == [26]
    assert worker.poses[-1].position_error(worker.target) < 0.002
    assert worker.poses[-1].orientation_error_rad(worker.target) < 0.005
    assert worker.thumb > robot.default_qpos[6] + 0.08
