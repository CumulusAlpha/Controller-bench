"""Synthetic predicates and Motrix reach checks."""

from math import cos, hypot, pi, sin
from types import SimpleNamespace

import numpy as np
import pytest

from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import EpisodeSpec, FullSimState, Pose6D
from controller_bench.runtime.evaluation import EvaluationManager
from controller_bench.tasks.kitchen import rotation
from controller_bench.tasks.pot_transport import PotTransportTask
from draft_scripts.probe_kitchen_reach import probe

TASKS = (PotTransportTask,)
TRACK = TrackId.TRACK5_FUNCTIONAL


@pytest.mark.parametrize("cls", TASKS)
def test_front_mount_and_replay(cls):
    task = cls()
    ep = task.build_episode(TRACK, seed=7)
    assert EpisodeSpec.model_validate_json(ep.model_dump_json()) == task.build_episode(TRACK, seed=7)
    assert ep.scene.objects != task.build_episode(TRACK, seed=8).scene.objects
    y_offset = 0.0
    assert ep.scene.initial_robot_base_pose.pos == pytest.approx([0, y_offset, -0.2])
    bg = ep.scene.background
    for side in ("left", "right"):
        foot = next(g for g in bg.static_props if g["name"] == side + "_foot")
        assert foot["pos"][1] == pytest.approx(-0.32 + y_offset)
        assert foot["pos"][1] + foot["size"][0] < bg.table_center_xy[1] - bg.table_size_xy[1] / 2


@pytest.mark.parametrize("cls", TASKS)
def test_motrix_approach(cls, tmp_path):
    r = probe(cls.task_id, tmp_path, 7)
    assert not r["arm_table_steps"]
    assert len(r["regions"]) == 2
    assert all(s["both_near"] for s in r["regions"])


def fixture(cls):
    task = cls()
    ep = task.build_episode(TRACK, seed=7)
    task.reset(seed=7)
    ev = EvaluationManager()
    task.run_reward(ev, ep, 0.02)
    c = dict.fromkeys(task.checks, False)
    task.contacts = SimpleNamespace(sample=lambda backend: c)
    env = SimpleNamespace(episode=ep, sim=SimpleNamespace(backend=None))
    poses = {o.name: o.initial_pose.model_copy(deep=True) for o in ep.scene.objects}
    f = FullSimState(
        step_index=0,
        sim_time_s=0.0,
        robot_qpos=[],
        robot_qvel=[],
        hand_pose=Pose6D(),
        object_poses=poses,
        object_linvels={k: [0] * 3 for k in poses},
        object_angvels={k: [0] * 3 for k in poses},
    )

    def step(n=1):
        for _ in range(n):
            f.step_index += 1
            f.sim_time_s = f.step_index * 0.02
            signals = task.extract_signals(f, env)
            ev.step(signals, time_s=f.sim_time_s)
        return ev.result(truncated=True)

    return f, c, step


@pytest.mark.parametrize("cls", TASKS)
def test_missing_contact_and_drop(cls):
    f, c, step = fixture(cls)
    assert step()["failure_reason"] == "timeout"
    del c["right"]
    assert step()["failure_reason"] == "missing_observation"
    f, c, step = fixture(cls)
    next(iter(f.object_poses.values())).pos[2] = -0.05
    assert step()["failure_reason"] == "dropped"


@pytest.mark.parametrize("side", ["left", "right"])
def test_pot_handle_neck_ends_inside_wall(side):
    (pot,) = PotTransportTask().build_episode(TRACK, seed=7).scene.objects
    parts = {g.name: g for g in pot.parts}
    neck, grip = parts[side + "_neck"], parts[side]
    wall = parts["wall0"]  # Both handles meet identical panels on the X axis.
    inner = abs(neck.pose.pos[0]) - neck.size[0]
    outer = abs(neck.pose.pos[0]) + neck.size[0]
    assert wall.pose.pos[0] - wall.size[0] < inner < wall.pose.pos[0] + wall.size[0]
    assert outer > abs(grip.pose.pos[0]) - grip.size[0]


@pytest.mark.parametrize("fault", ["one_hand", "low", "tilt", "slide", "edge", "speed", None])
def test_carry_history_and_hold(fault):
    f, c, step = fixture(PotTransportTask)
    pot = f.object_poses["pot"]
    c.update(left=True, right=fault != "one_hand", supported=fault == "slide")
    pot.pos[2] = 0.029 if fault == "low" else 0.03
    step()
    if fault == "tilt":
        pot.quat_wxyz = [cos(0.06), sin(0.06), 0, 0]
        step()
        pot.quat_wxyz = [1, 0, 0, 0]
    pot.pos = [0.021 if fault == "edge" else 0.02, 0.158, 0]
    if fault == "speed":
        f.object_linvels["pot"][0] = 0.016
    c.update(left=False, right=False, supported=True)
    assert not step(25)["success"]
    assert step()["success"] == (fault is None)
