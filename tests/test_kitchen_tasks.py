"""Synthetic predicates and Motrix reach checks."""

from math import cos, hypot, pi, sin
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from controller_bench.core.registry import REPO_ROOT
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import EpisodeSpec, FullSimState, Pose6D
from controller_bench.runtime.evaluation import EvaluationManager
from controller_bench.tasks.bottle_scanning import BottleScanningTask
from controller_bench.tasks.kitchen import rotation
from controller_bench.tasks.pan_stirring import PanStirringTask
from controller_bench.tasks.pot_transport import PotTransportTask
from draft_scripts.probe_kitchen_reach import probe

TASKS = (PotTransportTask, BottleScanningTask, PanStirringTask)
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
    assert len(r["regions"]) == (5 if cls is PanStirringTask else 2)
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


def test_bottle_label_follows_barrel_without_extra_collisions():
    ep = BottleScanningTask().build_episode(TRACK, seed=7)
    p = ep.prompt.functional_checker_params
    parts = {g.name: g for g in ep.scene.objects[0].parts}
    assert 0 < parts["pet"].rgba[3] < 0.5
    assert parts["cap"].rgba[3] == 1
    for name in ("label", "barcode"):
        g = parts[name]
        assert g.rgba[3] == 1
        assert g.shape == "mesh" and not (g.contype or g.conaffinity or g.mass_fraction)
        assert g.pose.pos == [0, 0, p["label"][2]]
        mesh = trimesh.load_mesh(REPO_ROOT / g.mesh_path)
        assert mesh.is_volume
        # The whole sheet, including its edges, must stay within 0.3 mm of the barrel.
        assert all(abs(hypot(x, y) - p["bottle_radius"]) < 0.0003 for x, y, _ in mesh.vertices)
        if name == "label":
            assert mesh.extents[1] > 2 * p["half_width_m"]
            assert mesh.extents[2] > 2 * p["half_height_m"]


def test_scan_needs_front_hit_and_uninterrupted_hold():
    f, c, step = fixture(BottleScanningTask)
    c.update(left=True, right=True)
    b, s = f.object_poses["bottle"], f.object_poses["scanner"]
    b.pos = [0, 0, 0.068]
    s.pos = [0.2365, 0.021, 0.05]
    assert not step(16)["success"]
    s.pos[1] = 0
    assert not step(15)["success"]
    c["right"] = False
    step()
    c["right"] = True
    assert not step(15)["success"]
    assert step()["success"]


def test_straight_turner_and_slotted_blade():
    ep = PanStirringTask().build_episode(TRACK, seed=7)
    spatula = next(o for o in ep.scene.objects if o.name == "spatula")
    parts = {g.name: g for g in spatula.parts}
    handle = parts["handle"].pose
    axis = rotation(handle)[:, 0]
    assert axis[0] > 0 and axis[2] > 0
    for name in ("grip", "collar", "ferrule", "shaft"):
        pose = parts[name].pose
        direction = rotation(pose)[:, 2 if name == "shaft" else 0]
        assert direction == pytest.approx(axis)
        assert np.linalg.norm(np.cross(np.subtract(handle.pos, pose.pos), axis)) < 1e-6

    blade = trimesh.load_mesh(REPO_ROOT / parts["silicone"].mesh_path)
    assert blade.is_volume and blade.euler_number == 2 - 2 * 3  # Three through slots.
    # Check the visible shank as well as the collision capsule.
    for x in (0.040, 0.070, 0.100):
        section = blade.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
        centre = section.bounds.mean(axis=0)
        assert np.linalg.norm(np.cross(handle.pos - centre, axis)) < 1e-5


@pytest.mark.parametrize("n", [0, 1, 2])
def test_full_sweep_needs_actual_food_contacts(n):
    f, c, step = fixture(PanStirringTask)
    c.update(left=True, right=True, carrot=n >= 1, pepper=n >= 2)
    x, y, _ = f.object_poses["pan"].pos
    for i in range(33):
        a = i * pi / 16
        f.object_poses["spatula"].pos = [x + 0.05 * cos(a), y + 0.05 * sin(a), 0.011]
        if i == 1:
            for food in ("carrot", "pepper"):
                f.object_poses[food].pos[0] += 0.021
        r = step()
        assert r["success"] == (i == 32 and n == 2)
