"""Geometry, scoring and passive Motrix diagnostics for the ten large openings."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.registry import REPO_ROOT
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import ActionCmd, FullSimState, Pose6D
from controller_bench.runners.task_runner import TaskDatasetBuilder
from controller_bench.runtime import TaskRuntime
from controller_bench.runtime.evaluation import EvaluationManager
from scripts.run_tube_insert_demo import record, release_pose
from tracks.track4_language_atomic.tasks.tube_insert.task import (
    TubeInsertTask,
    tube_in_requested_slot,
)

TRACK = TrackId.TRACK4_LANGUAGE_ATOMIC


@pytest.fixture
def ep():
    return TubeInsertTask().build_episode(TRACK, seed=7)


def frame(pose):
    return FullSimState(
        step_index=0,
        sim_time_s=0,
        robot_qpos=[],
        robot_qvel=[],
        hand_pose=Pose6D(),
        object_poses={"tube": pose.model_copy(deep=True)},
        object_linvels={"tube": [0] * 3},
        object_angvels={"tube": [0] * 3},
    )


def test_seed_dataset_and_two_colliders(ep, tmp_path, monkeypatch):
    builder = TaskDatasetBuilder(TRACK)
    assert ep == builder.build(task_id="tube_insert", seed=7)[0]
    assert ep.scene.objects != TubeInsertTask().build_episode(TRACK, seed=8).scene.objects
    assert "row 2, column 1" in ep.prompt.language_instruction
    assert ep.scene.robot_id == "ur5e_wuji2"
    assert ep.goals[0].target_object_pose.pos == pytest.approx([0.051, 0.558, 0.780])
    tube = ep.scene.objects[0]
    assert not tube_in_requested_slot(frame(tube.initial_pose), ep)
    assert [(g.name, g.shape) for g in tube.parts if g.contype or g.conaffinity] == [
        ("body", "cylinder"),
        ("cap", "cylinder"),
    ]
    path = builder.save_dataset([ep], tmp_path / "dataset.json")
    monkeypatch.chdir(tmp_path)
    assert builder.load_dataset(path)[1] == [ep]
    for part in tube.parts:
        if part.mesh_path:
            assert (REPO_ROOT / part.mesh_path).is_file() and part.mass_fraction == 0


@pytest.mark.parametrize("index,seed", list(enumerate([2, 14, 1, 3, 13, 7, 0, 9, 17, 5])))
def test_motrix_insertion_every_slot(index, seed, tmp_path):
    result = record(tmp_path, seed)
    assert result["diagnostic_only"] and result["success"] and result["score_0_100"] == 100
    assert (result["row"], result["column"]) == (1 + index // 5, 1 + index % 5)
    assert result["metrics"]["rim_clearance_m"] > 0
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert not trace[0]["bottom_contact"] and not trace[-2]["success"]
    assert [s["held"] for s in trace[-26:]] == list(range(1, 27))
    assert all(s["bottom_contact"] for s in trace[-26:])
    assert trace[-1]["time_s"] - trace[-26]["time_s"] == pytest.approx(0.5)
    assert np.load(tmp_path / "approach.npy")[-1, -7:] == pytest.approx(
        result["release"]["pos"] + [1, 0, 0, 0]
    )


@pytest.mark.parametrize("offset", [None, 0.008, 0.036])
def test_motrix_idle_blocked_or_wrong_slot(ep, offset):
    obj = ep.scene.objects[0]
    if offset is not None:
        obj.initial_pose = release_pose(ep)
        obj.initial_pose.pos[0] += offset
    rt = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
    with rt.session(ep) as task:
        state = rt.scene_manager.initial_state
        cmd = ActionCmd(joint_targets=state.robot_qpos)
        for _ in range(60):
            state = rt.step(task, state, cmd)
        ev = rt.evaluation_manager
        assert not ev.done and not ev.missing_signals
        assert ev.result(truncated=True)["failure_reason"] == "timeout"
        if offset is None:
            assert np.allclose(state.object_poses["tube"].pos[:2], obj.initial_pose.pos[:2], atol=0.0001)
        elif offset == 0.008:
            assert state.object_poses["tube"].pos[2] >= 0.833 and not ev.metrics["bottom_contact"]
        else:
            assert ev.metrics["bottom_contact"] and not ev.metrics["fits_slot"]


@pytest.mark.parametrize(
    "dx,dz,tilt,valid",
    [
        (0, 0, 0, True),
        (0.0008, 0, 0, True),
        (0.0012, 0, 0, False),
        (0.036, 0, 0, False),
        (0, 0.002, 0, False),
        (0, -0.002, 0, False),
        (0, 0.054, 0, False),
        (0, 0, 180, False),
        (0, 0, 2, False),
        (-0.0018, 0.00045, 2, True),
        (-0.0036, 0, 4, False),
    ],
)
def test_full_cross_section_and_depth(ep, dx, dz, tilt, valid):
    pose = ep.goals[0].target_object_pose
    pos = np.array(pose.pos) + [dx, 0, dz]
    q = Rotation.from_euler("yz", [tilt, 0], degrees=True) * Rotation.from_euler("z", 1.4)
    assert tube_in_requested_slot(frame(Pose6D.from_pos_quat_xyzw(pos, q.as_quat())), ep) is valid


def tick(ep, state, ev, contact=True):
    state.step_index += 1
    signals = TubeInsertTask().extract_signals(state, SimpleNamespace(episode=ep))
    if contact is not None:
        signals["bottom_contact"] = contact
    ev.step(signals, time_s=0.02 * state.step_index)


@pytest.fixture
def ev(ep):
    ev = EvaluationManager()
    TubeInsertTask().run_reward(ev, ep, 0.02)
    return ev


@pytest.mark.parametrize("fault", ["contact", "object_linvels", "object_angvels"])
def test_interrupt_resets_hold(ep, ev, fault):
    state = frame(ep.goals[0].target_object_pose)
    for _ in range(25):
        tick(ep, state, ev)
    bad = state.model_copy(deep=True)
    if fault != "contact":
        getattr(bad, fault)["tube"][0] = 0.5
    tick(ep, bad, ev, contact=fault != "contact")
    state.step_index = bad.step_index
    assert ev.hold_start_s is None
    for _ in range(25):
        tick(ep, state, ev)
    assert not ev.done
    tick(ep, state, ev)
    assert ev.succeeded


@pytest.mark.parametrize("missing", ["contact", "object_poses", "object_linvels", "object_angvels"])
def test_missing_measurement(ep, ev, missing):
    state = frame(ep.goals[0].target_object_pose)
    if missing != "contact":
        getattr(state, missing).clear()
    tick(ep, state, ev, None if missing == "contact" else True)
    result = ev.result(truncated=True)
    assert result["failure_reason"] == "missing_observation"
    assert result["success"] is result["score_0_100"] is None


def test_drop(ep, ev):
    state = frame(ep.goals[0].target_object_pose)
    state.object_poses["tube"].pos[2] = ep.drop_height_m - 0.01
    tick(ep, state, ev)
    assert ev.failure_reason == "dropped"


def test_approach_clear_of_table_arm_and_rack(tmp_path):
    mj = pytest.importorskip("mujoco")
    record(tmp_path, 7)
    model = mj.MjModel.from_xml_path(str(tmp_path / "scene.xml"))
    data = mj.MjData(model)
    tube = model.body("tube").id
    for q in np.load(tmp_path / "approach.npy"):
        data.qpos[:] = q
        mj.mj_forward(model, data)
        assert all(tube not in model.geom_bodyid[c.geom] for c in data.contact)


def test_collision_edges_follow_visual_mesh(ep):
    """Every facet of every 50 mL opening has a box flush with its inner face."""
    import xml.etree.ElementTree as ET

    import trimesh

    xml = REPO_ROOT / ep.scene.background.mjcf_path
    rack = ET.parse(xml).find("worldbody/body[@name='tube_rack']")
    mesh = trimesh.load(xml.parent.parent / "meshes/dexbiolab/upper_plane_visual.obj")
    top = mesh.vertices[mesh.vertices[:, 2] == 30, :2] / 1000
    for i, site in enumerate(rack.findall("site")):
        center = np.fromstring(site.get("pos"), sep=" ")[:2]
        radius = ep.prompt.functional_checker_params["hole_radius_m"]
        rim = top[np.isclose(np.linalg.norm(top - center, axis=1), radius)]
        assert len(rim) == 29
        # Work in measured mesh coordinates, independently of the generator's vertex order.
        for j in range(29):
            box = rack.find(f"geom[@name='rim_{i}_{j}']")
            pos = np.fromstring(box.get("pos"), sep=" ")
            size = np.fromstring(box.get("size"), sep=" ")
            normal = Rotation.from_quat(np.roll(np.fromstring(box.get("quat"), sep=" "), -1)).as_matrix()[
                :2, 0
            ]
            distances = (pos[:2] - rim) @ normal - size[0]
            assert np.count_nonzero(np.abs(distances) < 1e-8) == 2
            assert distances.min() >= -1e-8
            assert pos[2] + size[2] == pytest.approx(0.030)
            assert pos[2] - size[2] == pytest.approx(0.026)
