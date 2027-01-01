"""Recess geometry, independent reversible holds and actual bimanual Motrix controls."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.registry import REPO_ROOT, load_robot_config
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import ActionCmd, FullSimState, Pose6D
from controller_bench.runners.task_runner import TaskDatasetBuilder
from controller_bench.runtime import TaskRuntime
from controller_bench.runtime.evaluation import EvaluationManager
from scripts.run_shape_placement_demo import record
from tracks.track5_functional.tasks.shape_placement.task import (
    TABLE_Z,
    ShapePlacementTask,
    _inside,
    shape_placement_seated,
)

TRACK = TrackId.TRACK5_FUNCTIONAL


@pytest.fixture
def ep():
    return ShapePlacementTask().build_episode(TRACK, seed=7)


def frame(ep):
    poses = {g.target_object_id: g.target_object_pose.model_copy(deep=True) for g in ep.goals}
    return FullSimState(
        step_index=0,
        sim_time_s=0,
        robot_qpos=[],
        robot_qvel=[],
        hand_pose=Pose6D(),
        object_poses=poses,
        object_linvels={k: [0] * 3 for k in poses},
        object_angvels={k: [0] * 3 for k in poses},
    )


def test_switch_to_sharpa_preserves_rig_pose(ep, tmp_path):
    builder = TaskDatasetBuilder(TRACK)
    selected = builder.build(task_id=ep.skill, seed=7, hand="sharpa")
    path = builder.save_dataset(selected, tmp_path / "dataset.json")
    scene = builder.load_dataset(path)[1][0].scene
    assert scene.robot_id == "ur5e_sharpa"
    assert scene.hand_mode == "bimanual"
    assert scene.initial_robot_base_pose == ep.scene.initial_robot_base_pose
    assert scene.objects == ep.scene.objects
    with pytest.raises(ValueError, match="spacing"):
        builder.build(task_id=ep.skill, hand_xy=(0, 0))


def test_dataset_and_initial_height(ep, tmp_path):
    builder = TaskDatasetBuilder(TRACK)
    assert builder.build(task_id="shape_placement", seed=7) == [ep]
    assert builder.build(task_id="shape_placement", seed=8)[0].scene.objects != ep.scene.objects
    assert builder.load_dataset(builder.save_dataset([ep], tmp_path / "dataset.json"))[1] == [ep]
    assert ep.scene.hand_mode == "bimanual"
    assert load_robot_config(ep.scene.robot_id, hand_mode=ep.scene.hand_mode).num_actuated_joints == 52
    assert "upright" in ep.prompt.language_instruction
    p = ep.prompt.functional_checker_params
    f = frame(ep)
    for o in ep.scene.objects:
        assert all((REPO_ROOT / part.mesh_path).is_file() for part in o.parts)
        f.object_poses[o.name] = pose = o.initial_pose
        assert np.sign(pose.pos[0]) == (-1 if o.name in ("star", "cross") else 1)
        rot = Rotation.from_quat(np.roll(pose.quat_wxyz, -1)).as_matrix()
        assert rot[2, 2] == pytest.approx(0 if o.name in ("cross", "hexagon") else 1)
        z = np.array(p["cells"][o.name]["outline"]) @ rot[2, :2] + pose.pos[2]
        assert min(z) + min(0, p["height"] * rot[2, 2]) == pytest.approx(TABLE_Z + 0.0002)
    assert not shape_placement_seated(f, ep)


def test_concavity_and_symmetry(ep):
    # All vertices are inside the U. The top edge bridges the notch.
    assert not _inside(
        np.array([[1, 1], [5, 1], [5, 5], [1, 5]]),
        np.array([[0, 0], [6, 0], [6, 6], [4, 6], [4, 2], [2, 2], [2, 6], [0, 6]]),
    )
    f = frame(ep)
    for n, angle in zip(("star", "triangle", "cross", "hexagon"), (72, 120, 90, 60)):
        f.object_poses[n].quat_wxyz = np.roll(
            Rotation.from_euler("z", angle, degrees=True).as_quat(), 1
        ).tolist()
    assert shape_placement_seated(f, ep)


@pytest.mark.parametrize("fault", ["wrong", "edge", "hover", "tilt", "yaw", "speed", "spin", "nan"])
def test_reject_partial_insertions(ep, fault):
    f = frame(ep)
    a = f.object_poses["star"]
    if fault == "wrong":
        a.pos = f.object_poses["cross"].pos
    elif fault == "edge":
        a.pos[0] += 0.009
    elif fault == "hover":
        a.pos[2] += 0.003
    elif fault in ("tilt", "yaw"):
        a.quat_wxyz = np.roll(Rotation.from_euler("x" if fault == "tilt" else "z", 0.5).as_quat(), 1).tolist()
    elif fault == "speed":
        f.object_linvels["star"][1] = 0.016
    elif fault == "spin":
        f.object_angvels["star"][1] = 0.26
    else:
        f.object_angvels["star"][1] = np.nan
    assert not shape_placement_seated(f, ep)


def evaluator(ep):
    task = ShapePlacementTask()
    task.reset(seed=7)
    ev = EvaluationManager()
    task.run_reward(ev, ep, 0.02)
    contacts = {o.name: True for o in ep.scene.objects}
    task._contacts = lambda env: contacts
    f = frame(ep)

    def sample(step):
        f.step_index = step
        f.sim_time_s = 0.02 * step
        ev.step(task.extract_signals(f, SimpleNamespace(episode=ep)), time_s=f.sim_time_s)
        return ev.result(truncated=True)

    return f, contacts, sample


def test_independent_holds_removal_and_recovery(ep):
    f, c, step = evaluator(ep)
    c["hexagon"] = False
    for i in range(15):
        assert step(i)["score_0_100"] == 0
    assert step(15)["score_0_100"] == 75
    f.object_poses["cross"].pos[2] += 0.02
    assert step(16)["score_0_100"] == 50
    f.object_poses["cross"].pos[2] -= 0.02
    c["hexagon"] = True
    for i in range(17, 32):
        assert step(i)["score_0_100"] == 50
    r = step(32)
    assert r["success"] and r["score_0_100"] == 100


@pytest.mark.parametrize("missing", ["object_poses", "object_linvels", "object_angvels", "contact"])
def test_last_piece_missing_even_when_first_unseated(ep, missing):
    f, c, step = evaluator(ep)
    c["star"] = False
    del (c if missing == "contact" else getattr(f, missing))["hexagon"]
    r = step(1)
    assert r["failure_reason"] == "missing_observation"
    assert r["success"] is None and r["score_0_100"] is None


def test_drop(ep):
    f, _c, step = evaluator(ep)
    f.object_poses["triangle"].pos[2] = 0.4
    assert step(1)["failure_reason"] == "dropped"


def test_motrix_idle_and_rim(ep):
    for blocked in (False, True):
        if blocked:
            pose = ep.goals[0].target_object_pose.model_copy(deep=True)
            pose.pos[0] += 0.024
            pose.pos[2] = TABLE_Z + 0.01
            ep.scene.objects[0].initial_pose = pose
        rt = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
        with rt.session(ep) as task:
            state = rt.scene_manager.initial_state
            cmd = ActionCmd(joint_targets=state.robot_qpos)
            for _ in range(55):
                state = rt.step(task, state, cmd)
            r = rt.evaluation_manager.result(truncated=True)
            assert r["failure_reason"] == "timeout" and r["score_0_100"] == 0
            assert not r["missing_signals"] and not r["metrics"]["star_ready"]
            for n in ("cross", "hexagon"):
                assert r["metrics"][n + "_tilt_rad"] == pytest.approx(np.pi / 2, abs=0.003)


@pytest.mark.parametrize("hand, width", [("wuji2", 26), ("sharpa", 28)])
def test_bimanual_motrix_rollout(tmp_path, hand, width):
    r = record(tmp_path, 7, hand)
    assert r["robot_id"] == f"ur5e_{hand}"
    assert r["success"] and r["seated_after_retreat"]
    assert [m["score"] for m in r["milestones"]] == [0, 25, 50, 75, 100]
    trace = json.loads((tmp_path / "trace.json").read_text())
    for offset in (0, width):
        assert np.ptp([f["qpos"][offset] for f in trace]) > 0.2
    for name in ("cross", "hexagon"):
        assert trace[1]["metrics"][name + "_tilt_rad"] > 1.5
        assert r["metrics"][name + "_tilt_rad"] < 0.01
        assert r["metrics"][name + "_contact"]
