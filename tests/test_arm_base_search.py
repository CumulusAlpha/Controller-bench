"""Cross-check the offline wrist solver against the Motrix assembly and dataset replay."""

import sys

import numpy as np
import pytest
import yaml

from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.registry import REPO_ROOT, load_dual_base, load_robot_config
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import DualBase, Pose6D
from controller_bench.runners.task_runner import TaskDatasetBuilder
from tracks.track5_functional.tasks.water_filling import WaterFillingTask

pytest.importorskip("mujoco")
from controller_bench.core.base_search import BaseSearch, parse_poses
from scripts import search_arm_base


@pytest.mark.parametrize("arm", ["ur5e", "kuka_iiwa_14", "flexiv_rizon4"])
def test_searched_layout_replays_on_motrix(arm, tmp_path):
    task = WaterFillingTask.task_id
    builder = TaskDatasetBuilder(TrackId.TRACK5_FUNCTIONAL)
    episodes = builder.build(task_id=task, seed=7, arm=arm, hand="wuji2", num_episodes=2)
    ep, other = builder.load_dataset(builder.save_dataset(episodes, tmp_path / "dataset.json"))[1]
    robot = load_robot_config(f"{arm}_wuji2", hand_mode="bimanual")
    layout = load_dual_base(robot.robot_id, task)
    assert layout == ep.scene.dual_base == other.scene.dual_base
    assert layout is not None and ep.scene.initial_robot_base_pose is None
    for side in ("left", "right"):
        flange = next(g for g in ep.scene.background.static_props if g["name"] == side + "_flange")
        assert [*flange["pos"][:2], flange["pos"][2] + flange["size"][1]] == pytest.approx(
            getattr(layout, side)
        )
    poses = yaml.safe_load((REPO_ROOT / "configs/hand_poses/wuji2/water_filling.yaml").read_text())
    solver = BaseSearch(ep.scene, robot, poses)
    result = solver.search([layout.spacing], [layout.right[1]], [layout.right[2]])
    assert result["valid"] == result["tested"] == 1
    candidate = result["candidates"][0]
    assert DualBase.model_validate(candidate["base"]) == layout
    env = BaseTaskEnv(backend_type="motrix")
    try:
        env.reset(ep)
        sim = env.sim
        links = sim.backend.bind_body_pose(
            [
                "left_base",
                "right_base",
                f"left_{robot.bimanual.left.eef_body}",
                f"right_{robot.bimanual.right.eef_body}",
            ]
        )
        assert np.allclose(links.pose_view().pos_w[0].numpy()[:2], [layout.left, layout.right], atol=1e-6)
        for name, targets in poses.items():
            # Isolated FK probes, not a policy or a successful task rollout.
            full = []
            for side in ("left", "right"):
                q = candidate["arm_qpos"][name][side]
                full.extend(q + getattr(robot.bimanual, side).default_qpos[len(q) :])
            sim.reset(robot_qpos=full)
            view = links.pose_view()
            for i, side in enumerate(("left", "right"), 2):
                measured = Pose6D(pos=view.pos_w[0, i].tolist(), quat_wxyz=view.quat_w[0, i].tolist())
                target = Pose6D(pos=targets[side][:3], quat_wxyz=targets[side][3:])
                assert measured.position_error(target) < 0.0002
                assert measured.orientation_error_rad(target) < 0.001
    finally:
        env.close()


def test_merge_task_layouts(tmp_path):
    a = DualBase(left=(-0.4, -0.72, -0.1), right=(0.4, -0.72, -0.1))
    b = DualBase(left=(-0.3, -0.62, 0), right=(0.3, -0.62, 0))
    path = tmp_path / "ur5e_wuji2.yaml"
    for name, layout in [("one", a), ("two", a), ("two", b)]:
        search_arm_base.save_layout(path, name, layout)
    assert load_dual_base("ur5e_wuji2", "one", tmp_path) == a
    assert load_dual_base("ur5e_wuji2", "two", tmp_path) == b
    assert load_dual_base("ur5e_wuji2", "three", tmp_path) is None
    assert load_dual_base("kuka_iiwa_14_wuji2", "two", tmp_path) is None
    for right in ((0.5, -0.72, -0.1), (0.4, -0.5, -0.1), (0.4, -0.72, 0)):
        with pytest.raises(ValueError, match="symmetric"):
            DualBase(left=a.left, right=right)


def test_single_wrist_and_no_solution(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="unit"):
        parse_poses({"operate": {"left": [1, 2, 3, 0, 0, 0, 0]}})
    monkeypatch.setattr(search_arm_base, "REPO_ROOT", tmp_path)
    args = [
        "search_arm_base.py",
        "--task",
        "test_pose",
        "--arm",
        "ur5e",
        "--spacing",
        ".82",
        "--y",
        "-.70",
        "--z",
        "-.2",
        "--right",
    ]
    good = [".236", "-.0665", ".132", ".5", ".5", "-.5", ".5"]
    monkeypatch.setattr(sys, "argv", args + good + ["--dry-run"])
    search_arm_base.main()
    assert not (tmp_path / "configs/dual").exists()
    monkeypatch.setattr(sys, "argv", args + good)
    search_arm_base.main()
    path = tmp_path / "configs/dual/ur5e_wuji2.yaml"
    before = path.read_text()
    monkeypatch.setattr(sys, "argv", args + ["5", *good[1:]])
    with pytest.raises(SystemExit):
        search_arm_base.main()
    assert path.read_text() == before
