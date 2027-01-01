"""Check the handle opening, real Motrix contacts and uninterrupted support."""

import json
from types import SimpleNamespace

import pytest

from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.scene import build_background_elements
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import ActionCmd, FullSimState, Pose6D
from controller_bench.runners.task_runner import TaskDatasetBuilder
from controller_bench.runtime import TaskRuntime
from controller_bench.runtime.evaluation import EvaluationManager
from scripts.run_mug_hanging_demo import record, release_pose
from tracks.track4_language_atomic.tasks.mug_hanging.task import (
    MugHangingTask,
    mug_handle_threaded,
)

TRACK = TrackId.TRACK4_LANGUAGE_ATOMIC


@pytest.fixture
def ep():
    return MugHangingTask().build_episode(TRACK, seed=7)


def frame(pose):
    return FullSimState(
        step_index=0,
        sim_time_s=0,
        robot_qpos=[],
        robot_qvel=[],
        hand_pose=Pose6D(),
        object_poses={"mug": pose},
        object_linvels={"mug": [0, 0, 0]},
        object_angvels={"mug": [0, 0, 0]},
    )


def test_dataset_and_assets(ep, tmp_path, monkeypatch):
    builder = TaskDatasetBuilder(TRACK)
    assert ep == builder.build(task_id="mug_hanging", seed=7)[0]
    assert ep.scene.objects != MugHangingTask().build_episode(TRACK, seed=8).scene.objects
    assert ep.scene.robot_id == "ur5e_wuji2"
    assert ep.scene.objects[0].initial_pose.quat_wxyz == [1, 0, 0, 0]
    assert not mug_handle_threaded(frame(ep.scene.objects[0].initial_pose), ep)
    path = builder.save_dataset([ep], tmp_path / "dataset.json")
    assert builder.load_dataset(path)[1] == [ep]
    monkeypatch.chdir(tmp_path)
    assets, world = build_background_elements(ep.scene.background)
    assert len([n for n in assets if n.tag == "mesh"]) == 3
    assert next(n for n in world if n.get("name") == "bench_table").get("material") == "walnut"
    assert len([n for n in world if n.get("name", "").startswith("bench_leg_")]) == 4


@pytest.mark.parametrize("branch", [1, 2, 3, 4])
def test_motrix_passive_release_on_each_branch(tmp_path, branch):
    row = record(tmp_path, 7, branch)
    assert row["diagnostic_only"] and row["success"] and row["score_0_100"] == 100
    assert row["metrics"]["support_index"] == row["metrics"]["peg_index"] == branch
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert not trace[0]["success"] and not trace[-2]["success"]
    assert [r["held"] for r in trace[-26:]] == list(range(1, 27))
    assert trace[-1]["time_s"] - trace[-26]["time_s"] == pytest.approx(0.5)
    assert all(r["robot_clear"] and r["other_support_clear"] for r in trace[-26:])


def test_motrix_resting_on_table(ep):
    rt = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
    with rt.session(ep) as task:
        s = rt.scene_manager.initial_state
        cmd = ActionCmd(joint_targets=s.robot_qpos)
        for _ in range(40):
            s = rt.step(task, s, cmd)
        ev = rt.evaluation_manager
        assert not ev.done and not ev.missing_signals
        assert not ev.metrics["other_support_clear"] and ev.metrics["support_index"] == 0
        assert ev.result(truncated=True)["score_0_100"] == 0


@pytest.mark.parametrize("offset", [0.122, 0.15, 0.19])
def test_tip_only_or_beyond_the_peg_is_not_threaded(ep, offset):
    peg = ep.prompt.functional_checker_params["pegs"][2]
    assert not mug_handle_threaded(frame(release_pose(peg, offset)), ep)


def test_peg_through_cup_wall_or_above_handle_fails(ep):
    peg = ep.prompt.functional_checker_params["pegs"][2]
    for dz in [0.028, -0.038]:
        pose = release_pose(peg)
        pose.pos[2] += dz
        assert not mug_handle_threaded(frame(pose), ep)


@pytest.fixture
def sample(ep):
    task = MugHangingTask()
    ev = EvaluationManager()
    task.run_reward(ev, ep, 0.02)
    state = frame(release_pose(ep.prompt.functional_checker_params["pegs"][2]))
    assert mug_handle_threaded(state, ep)

    def tick(n, **changes):
        for _ in range(n):
            state.step_index += 1
            m = task.extract_signals(state, SimpleNamespace(episode=ep))
            signals = dict(m, support_index=3, robot_clear=True, other_support_clear=True)
            signals.update(changes)
            ev.step(signals, time_s=state.step_index * 0.02)

    return state, ev, tick


@pytest.mark.parametrize(
    "fault",
    [{"support_index": 0}, {"support_index": 2}, {"robot_clear": False}, {"other_support_clear": False}],
)
def test_no_support_wrong_branch_hand_or_other_support_resets_hold(sample, fault):
    _, ev, tick = sample
    tick(25)
    tick(30, **fault)
    tick(25)
    assert not ev.done
    tick(1)
    assert ev.succeeded


@pytest.mark.parametrize("field", ["object_linvels", "object_angvels"])
def test_swing_resets_timer(sample, field):
    state, ev, tick = sample
    tick(25)
    getattr(state, field)["mug"][0] = 0.4
    tick(1)
    assert not ev.done and ev.hold_start_s is None


@pytest.mark.parametrize("field", ["object_poses", "object_linvels", "object_angvels", "contacts"])
def test_missing_signal_is_incomplete(sample, field):
    state, ev, tick = sample
    if field == "contacts":
        tick(1, support_index=None)
    else:
        getattr(state, field).clear()
        tick(1)
    result = ev.result(truncated=True)
    assert result["failure_reason"] == "missing_observation"
    assert result["success"] is result["score_0_100"] is None


def test_dropped(sample):
    state, ev, tick = sample
    state.object_poses["mug"].pos[2] = -0.08
    tick(1)
    assert ev.failure_reason == "dropped"


def test_actual_hand_contact_blocks_release(ep):
    # Isolated contact fixture at the open Wuji palm, never a benchmark start.
    ep.scene.objects[0].initial_pose.pos = [-0.18, 0.58, 0.448]
    rt = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
    with rt.session(ep) as task:
        state = rt.scene_manager.initial_state
        rt.step(task, state, ActionCmd(joint_targets=state.robot_qpos))
        assert rt.evaluation_manager.metrics["robot_clear"] is False
        assert not rt.evaluation_manager.succeeded


def test_demo_approaches_are_collision_free(ep, tmp_path):
    mj = pytest.importorskip("mujoco")
    from scripts.run_mug_hanging_demo import approach_frames

    record(tmp_path, 7, 3)
    model = mj.MjModel.from_xml_path(str(tmp_path / "scene.xml"))
    data = mj.MjData(model)
    import numpy as np

    data.qpos[:-7] = np.load(tmp_path / "approach.npy")[0, :-7]
    mug = model.body("mug").id
    for peg in ep.prompt.functional_checker_params["pegs"]:
        for pose in approach_frames(ep.scene.objects[0].initial_pose, peg):
            data.qpos[-7:] = pose
            mj.mj_forward(model, data)
            assert not any(mug in model.geom_bodyid[c.geom] for c in data.contact)
