"""Assembly and Cartesian home checks using measured Motrix state."""

from math import sqrt

import pytest
import yaml

from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.registry import REPO_ROOT, load_robot_config
from controller_bench.core.scene import compose_scene_mjcf
from controller_bench.core.sim_backend import UniLabSimWrapper
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import ActionCmd, BackgroundSpec, Pose6D, SceneSpec
from controller_bench.runners.task_runner import TaskDatasetBuilder
from controller_bench.runtime import TaskRuntime
from controller_bench.tasks.mug_flipping import MUG_X_RANGE, MUG_Y_RANGE, MugFlippingTask

ARMS = ["ur5e", "kuka_iiwa_14", "flexiv_rizon4"]
PALM_DOWN = [0, 0, sqrt(0.5), -sqrt(0.5)]


def test_hand_owns_arm_mounts(tmp_path):
    hand = load_robot_config("wuji2")
    assert hand.mount is None and hand.num_actuated_joints == 20
    for arm in ARMS:
        assembly = load_robot_config(f"{arm}_wuji2")
        assert assembly.mount == hand.arm_mounts[arm]

    # An additional hand with underscores in its ID needs only its own config.
    robots, arms = tmp_path / "robots", tmp_path / "arms"
    robots.mkdir()
    arms.mkdir()
    arm_file = "kuka_iiwa_14.yaml"
    (arms / arm_file).write_bytes((REPO_ROOT / "configs" / "arms" / arm_file).read_bytes())
    config = hand.model_dump()
    config["robot_id"] = "test_hand"
    config["arm_mounts"]["kuka_iiwa_14"]["pos"] = [0.01, 0.02, 0.03]
    path = robots / "test_hand.yaml"
    path.write_text(yaml.safe_dump(config))
    assembly = load_robot_config("kuka_iiwa_14_test_hand", robots)
    assert assembly.mount.pos == [0.01, 0.02, 0.03]
    assert assembly.eef_body == "test_hand:r_wrist"

    del config["arm_mounts"]["kuka_iiwa_14"]
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="arm_mounts.kuka_iiwa_14"):
        load_robot_config("kuka_iiwa_14_test_hand", robots)


@pytest.mark.parametrize("bad_mount", [
    {"pos": [0, 0, 0]},
    {"pos": [0, 0], "quat_wxyz": [1, 0, 0, 0]},
    {"pos": [0, 0, 0], "quat_wxyz": [0, 0, 0, 0]},
])
def test_invalid_mount_rejected(tmp_path, bad_mount):
    (tmp_path / "wuji2.yaml").write_text(yaml.safe_dump({"arm_mounts": {"ur5e": bad_mount}}))
    with pytest.raises(ValueError, match="arm_mounts.ur5e"):
        load_robot_config("wuji2", tmp_path)


@pytest.mark.parametrize("arm", ARMS)
def test_interchangeable_arms_reach_mug_workspace(arm, tmp_path):
    builder = TaskDatasetBuilder(TrackId.TRACK5_FUNCTIONAL)
    args = dict(task_id=MugFlippingTask.task_id, seed=7)
    reference = builder.build(**args)[0]
    episode = builder.build(**args, arm=arm, hand="wuji2")[0]
    path = builder.save_dataset([episode], tmp_path / "dataset.json")
    _, (episode,) = builder.load_dataset(path)
    assert episode.scene.robot_id == f"{arm}_wuji2"
    assert episode.scene.objects == reference.scene.objects
    assert episode.goals == reference.goals and episode.prompt == reference.prompt
    assert episode.scene.arm_home_xy == load_robot_config("wuji2").home_xy
    runtime = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
    with runtime.session(episode) as task:
        state = runtime.scene_manager.initial_state
        sim = runtime.env.sim
        cfg = sim.robot_config
        assert len(state.robot_qpos) == (26 if arm == "ur5e" else 27)
        assert state.hand_pose.pos[:2] == pytest.approx(episode.scene.arm_home_xy, abs=1e-5)
        assert state.hand_pose.orientation_error_rad(Pose6D(quat_wxyz=PALM_DOWN)) < 1e-4
        if arm != "ur5e":
            # The forearm axis runs horizontally from elbow towards the hand.
            links = sim.backend.bind_body_pose(["link4", "link5", "link6", "link7"])
            elbow, _, wrist, flange = links.pose_view().pos_w[0].tolist()
            assert wrist[1] - elbow[1] > 0.35
            assert abs(wrist[2] - elbow[2]) < 0.011  # Flexiv has a 10 mm offset
            # J5 rotates around the forearm. Its local Z axis must be parallel to the table.
            _, i, j, _ = links.pose_view().quat_w[0, 1].tolist()
            assert abs(1 - 2 * (i * i + j * j)) < 1e-5
            if arm == "flexiv_rizon4":
                assert wrist[2] - flange[2] > 0.07
        for x in MUG_X_RANGE:
            for y in MUG_Y_RANGE:
                for dy, z in [(-0.19, 0.24), (-0.19, 0.174), (-0.015, 0.174)]:
                    target = Pose6D(pos=[x, y + dy, z], quat_wxyz=PALM_DOWN)
                    sim.solve_arm_ik(target, state.robot_qpos)
        # Send exactly the same world-frame wrist and finger command on all three arms.
        schema = runtime.robot_manager.action_schema()
        assert schema["modes"]["absolute_eef_pose"]["shape"] == [29]
        x, y = cfg.home_xy
        target = Pose6D(pos=[x + 0.04, y, 0.488], quat_wxyz=PALM_DOWN)
        action = ActionCmd(
            mode="absolute_eef_pose",
            joint_targets=[*target.pos, -1, 0, 0, 0, 0, -1, *cfg.default_qpos[-20:]],
        )
        for _ in range(80):
            state = runtime.step(task, state, action)
        assert state.hand_pose.position_error(target) < 0.001
        assert state.hand_pose.orientation_error_rad(target) < 0.005


@pytest.mark.parametrize("arm", ARMS)
def test_hand_target_translates_base_on_raised_table(arm):
    cfg = load_robot_config(f"{arm}_wuji2")
    positions = []
    for dx, dy, height in [(0, 0, 0), (0.025, 0.04, 0.12)]:
        table = BackgroundSpec.workbench()
        table.table_height = height
        xy = (cfg.home_xy[0] + dx, cfg.home_xy[1] + dy)
        scene = SceneSpec(robot_id=cfg.robot_id, background=table, arm_home_xy=xy)
        sim = UniLabSimWrapper(scene)
        try:
            state = sim.reset()
            base = sim.backend.bind_body_pose([cfg.base_body]).pose_view().pos_w[0, 0].tolist()
            assert base[2] == pytest.approx(height, abs=1e-6)
            assert state.hand_pose.pos[:2] == pytest.approx(xy, abs=1e-5)
            positions.append((base, state.hand_pose.pos[2]))
        finally:
            sim.close()
    (b0, z0), (b1, z1) = positions
    assert [b1[0] - b0[0], b1[1] - b0[1], z1 - z0] == pytest.approx([0.025, 0.04, 0.12], abs=1e-5)


def test_invalid_wrist_target(tmp_path):
    builder = TaskDatasetBuilder(TrackId.TRACK5_FUNCTIONAL)
    with pytest.raises(ValueError, match="finite"):
        builder.build(task_id=MugFlippingTask.task_id, hand_xy=(float("nan"), 0.5))
    ep = builder.build(task_id=MugFlippingTask.task_id, hand_xy=(0.55, 0.52))[0]
    # Base centre x=0.687 lies inside the 1.4 m tabletop, but the foot overhangs.
    with pytest.raises(ValueError, match="outside"):
        compose_scene_mjcf(ep.scene, tmp_path / "bad.xml")
    ep.scene.initial_robot_base_pose = Pose6D()
    with pytest.raises(ValueError, match="explicit base"):
        compose_scene_mjcf(ep.scene, tmp_path / "conflict.xml")


def test_flexiv_housing_stays_above_wrist_during_descent():
    episode = TaskDatasetBuilder(TrackId.TRACK5_FUNCTIONAL).build(
        task_id=MugFlippingTask.task_id, seed=7, arm="flexiv_rizon4",
    )[0]
    runtime = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
    with runtime.session(episode) as task:
        state = runtime.scene_manager.initial_state
        sim = runtime.env.sim
        links = sim.backend.bind_body_pose(["link6", "link7"])
        fingers = sim.robot_config.default_qpos[-20:]
        x, y, _ = state.object_poses["mug"].pos
        for goal in ([x, y - 0.19, 0.24], [x, y - 0.19, 0.174], [x, y - 0.015, 0.174]):
            start = state.hand_pose.pos
            for step in range(135):
                t = min(step / 69, 1.0)
                xyz = [a + (b - a) * t for a, b in zip(start, goal, strict=True)]
                action = ActionCmd(
                    mode="absolute_eef_pose", joint_targets=[*xyz, -1, 0, 0, 0, 0, -1, *fingers]
                )
                state = runtime.step(task, state, action)
                housing_z, flange_z = links.pose_view().pos_w[0, :, 2].tolist()
                assert housing_z > flange_z
            assert state.hand_pose.pos == pytest.approx(goal, abs=0.001)
