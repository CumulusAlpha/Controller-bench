"""Assembly and Cartesian home checks using measured Motrix state."""

import shutil
import xml.etree.ElementTree as ET
from math import cos, radians, sin, sqrt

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
from tracks.track4_language_atomic.tasks.mug_flipping.task import (
    MUG_X_RANGE,
    MUG_Y_RANGE,
    MugFlippingTask,
)

ARMS = ["ur5e", "kuka_iiwa_14", "flexiv_rizon4"]
PALM_DOWN = [0, 0, sqrt(0.5), -sqrt(0.5)]


@pytest.mark.parametrize("side, yaw", [("left", -75), ("right", 75)])
def test_kuka_sharpa_flange_matches_simtoolreal_and_mirror(side, yaw, tmp_path):
    scene = SceneSpec(robot_id="kuka_iiwa_14_sharpa", hand_mode=f"single_{side}")
    path, _ = compose_scene_mjcf(scene, tmp_path / "robot.xml")
    root = ET.parse(path).find(
        f".//body[@name='link7']/body[@name='sharpa:{side}_hand_C_MC']"
    )
    assert root is not None
    assert list(map(float, root.attrib["pos"].split())) == pytest.approx(
        [0, 0, 0.045 + 0.050]
    )
    half = radians(yaw) / 2
    assert list(map(float, root.attrib["quat"].split())) == pytest.approx(
        [cos(half), 0, 0, sin(half)]
    )


@pytest.mark.parametrize("hand, count", [("wuji2", 20), ("sharpa", 22)])
@pytest.mark.parametrize("side", ["left", "right"])
def test_hand_side_selects_palm_and_actuators(hand, count, side, tmp_path):
    cfg = load_robot_config(hand, side=side)
    assert cfg.mjcf_candidates == [f"assets/robots/mjcf/hand/{hand}/{side}.xml"]
    for robot_id in [hand, *(f"{arm}_{hand}" for arm in ARMS)]:
        scene = SceneSpec(robot_id=robot_id, hand_mode=f"single_{side}")
        path, robot = compose_scene_mjcf(scene, tmp_path / "robot.xml")
        xml = ET.parse(path)
        assert robot.default_side == side
        assert robot.num_actuated_joints == count + len(robot.arm_joint_names)
        names = robot.joint_names or robot.arm_joint_names + robot.hand_joint_names
        assert [act.get("joint") for act in xml.findall("actuator/*")] == names
        bodies = {body.get("name") for body in xml.findall(".//body")}
        assert set(robot.fingertip_bodies.values()) <= bodies
        assert robot.eef_body in bodies


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("hand", ["wuji2", "sharpa"])
def test_bimanual_home_mirrors_wrists_and_fingertips(arm, hand):
    scene = SceneSpec(robot_id=f"{arm}_{hand}", hand_mode="bimanual")
    sim = UniLabSimWrapper(scene)
    try:
        state = sim.reset()
        rig = sim.robot_config.bimanual
        wrists = sim.backend.bind_body_pose([f"left_{rig.left.eef_body}", f"right_{rig.right.eef_body}"])
        left, right = wrists.pose_view().pos_w[0].tolist()
        assert left == pytest.approx([-right[0], right[1], right[2]], abs=1e-5)
        for finger in rig.left.fingertip_bodies:
            x, y, z = state.fingertip_poses[f"right_{finger}"].pos
            assert state.fingertip_poses[f"left_{finger}"].pos == pytest.approx([-x, y, z], abs=1e-5)
        if arm in ("kuka_iiwa_14", "flexiv_rizon4"):
            for side in ("left", "right"):
                links = sim.backend.bind_body_pose([f"{side}_link{i}" for i in (2, 4, 5)])
                poses = links.pose_view()
                shoulder, elbow, _ = poses.pos_w[0].tolist()
                assert elbow[:2] == pytest.approx(shoulder[:2], abs=0.006)
                # The local J5 axis follows the forearm even when the wrist housing is offset.
                w, x, y, z = poses.quat_w[0, 2].tolist()
                assert 2 * (y * z - w * x) == pytest.approx(1, abs=1e-6)
    finally:
        sim.close()


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("hand, fingers", [("wuji2", 20), ("sharpa", 22)])
def test_bimanual_layout_controls_motrix_reset(arm, hand, fingers, tmp_path):
    width = (6 if arm == "ur5e" else 7) + fingers
    shutil.copytree(REPO_ROOT / "configs/arms", tmp_path / "arms")
    hands = tmp_path / "hands"
    hands.mkdir()
    shutil.copy(REPO_ROOT / f"configs/hands/{hand}.yaml", hands)
    path = tmp_path / f"arms/{arm}.yaml"
    config = yaml.safe_load(path.read_text())
    layout = config["bimanual"]
    layout["base_spacing_m"] = 0.90
    layout["left"]["default_qpos"][0] = -0.12
    layout["right"]["default_qpos"][0] = 0.24
    path.write_text(yaml.safe_dump(config))
    cfg = load_robot_config(f"{arm}_{hand}", hands, hand_mode="bimanual")
    scene = SceneSpec(robot_id=cfg.robot_id, hand_mode="bimanual", initial_robot_base_pose=Pose6D(pos=[0, 0, 0.76]))
    sim = UniLabSimWrapper(scene, robot_config=cfg)
    try:
        state = sim.reset()
        assert len(state.fingertip_poses) == 10
        assert sim.actuator_joint_names == cfg.joint_names
        assert len(state.robot_qpos) == width * 2
        assert state.robot_qpos[::width] == pytest.approx([-0.12, 0.24], abs=1e-5)
        bases = sim.backend.bind_body_pose(["left_base", "right_base"]).pose_view().pos_w[0]
        for xyz, x in zip(bases, [-0.45, 0.45], strict=True):
            assert xyz.tolist() == pytest.approx([x, layout["base_y_m"], 0.76])
        # At home both palms face the table. Rotating either flange by 180°
        # about the hand axis would reverse the direction of finger flexion.
        targets = list(state.robot_qpos)
        for i, name in enumerate(sim.actuator_joint_names):
            if name.endswith(("index_finger_pip", "index_PIP")):
                targets[i] = 0.7
        for _ in range(40):
            flexed = sim.step(targets)
        for finger in ("left_index", "right_index"):
            assert flexed.fingertip_poses[finger].pos[2] < state.fingertip_poses[finger].pos[2] - 0.005
    finally:
        sim.close()


def test_hand_owns_arm_mounts(tmp_path):
    hand = load_robot_config("wuji2")
    assert hand.mount is None and hand.num_actuated_joints == 20
    for arm in ARMS:
        assembly = load_robot_config(f"{arm}_wuji2")
        assert assembly.mount == hand.arm_mounts[arm]

    # An additional hand with underscores in its ID needs only its own config.
    hands, arms = tmp_path / "hands", tmp_path / "arms"
    hands.mkdir()
    arms.mkdir()
    arm_file = "kuka_iiwa_14.yaml"
    (arms / arm_file).write_bytes((REPO_ROOT / "configs" / "arms" / arm_file).read_bytes())
    config = hand.model_dump()
    config["robot_id"] = "test_hand"
    config["arm_mounts"]["kuka_iiwa_14"]["pos"] = [0.01, 0.02, 0.03]
    path = hands / "test_hand.yaml"
    path.write_text(yaml.safe_dump(config))
    assembly = load_robot_config("kuka_iiwa_14_test_hand", hands)
    assert assembly.mount.pos == [0.01, 0.02, 0.03]
    assert assembly.eef_body == "test_hand:r_wrist"

    del config["arm_mounts"]["kuka_iiwa_14"]
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="arm_mounts.kuka_iiwa_14"):
        load_robot_config("kuka_iiwa_14_test_hand", hands)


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
    builder = TaskDatasetBuilder(TrackId.TRACK4_LANGUAGE_ATOMIC)
    args = {"task_id": MugFlippingTask.task_id, "seed": 7}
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
    builder = TaskDatasetBuilder(TrackId.TRACK4_LANGUAGE_ATOMIC)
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
    episode = TaskDatasetBuilder(TrackId.TRACK4_LANGUAGE_ATOMIC).build(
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
