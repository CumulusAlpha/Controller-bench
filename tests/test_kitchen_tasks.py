"""Synthetic predicates, Motrix reach checks and D04-2 water activation."""

from math import cos, hypot, pi, sin
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from controller_bench.core.registry import REPO_ROOT
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import EpisodeSpec, FullSimState, Pose6D
from controller_bench.runtime.evaluation import EvaluationManager
from draft_scripts.probe_kitchen_reach import probe
from tracks.track5_functional.kitchen import rotation
from tracks.track5_functional.tasks.bottle_scanning import BottleScanningTask
from tracks.track5_functional.tasks.pan_stirring import PanStirringTask
from tracks.track5_functional.tasks.pot_transport import PotTransportTask
from tracks.track5_functional.tasks.water_filling.task import (
    CupWater,
    WaterFillingTask,
    flow,
)

TASKS = (PotTransportTask, BottleScanningTask, PanStirringTask, WaterFillingTask)
TRACK = TrackId.TRACK5_FUNCTIONAL


@pytest.mark.parametrize("cls", TASKS)
def test_front_mount_and_replay(cls):
    task = cls()
    ep = task.build_episode(TRACK, seed=7)
    assert EpisodeSpec.model_validate_json(ep.model_dump_json()) == task.build_episode(TRACK, seed=7)
    assert ep.scene.objects != task.build_episode(TRACK, seed=8).scene.objects
    layout = ep.scene.dual_base
    assert layout.left[0] == -layout.right[0]
    assert layout.left[1:] == layout.right[1:]
    if cls is not WaterFillingTask:
        assert layout.right == pytest.approx([0.41, -0.32, -0.20])
    bg = ep.scene.background
    for side in ("left", "right"):
        foot = next(g for g in bg.static_props if g["name"] == side + "_foot")
        assert foot["pos"][:2] == pytest.approx(getattr(layout, side)[:2])
        flange = next(g for g in bg.static_props if g["name"] == side + "_flange")
        assert flange["pos"][2] + flange["size"][1] == pytest.approx(layout.right[2])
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

    if cls is WaterFillingTask:
        water = CupWater()
        water.p = ep.prompt.functional_checker_params
        water.load = [0.0] * 6
        water.flowing = water.filled_at_close = False

    def step(n=1, *, volumes=(0, 0, 0)):
        for _ in range(n):
            f.step_index += 1
            f.sim_time_s = f.step_index * 0.02
            signals = task.extract_signals(f, env)
            if cls is WaterFillingTask and volumes is not None and "flow_ml_s" in signals:
                signals.update(water.meter(*volumes, signals["flow_ml_s"] > 0))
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


def test_wuji_glass_and_cross_handle():
    ep = WaterFillingTask().build_episode(TRACK, seed=7)
    cup, valve = ep.scene.objects
    p = ep.prompt.functional_checker_params
    glass = next(g for g in cup.parts if g.name == "glass")
    mesh = trimesh.load_mesh(REPO_ROOT / glass.mesh_path)
    assert mesh.is_volume
    assert mesh.extents == pytest.approx([0.063, 0.063, 0.120])
    assert not any(g.name == "grip" for g in cup.parts)
    assert not any(g.name.startswith(("tick", "mark")) for g in cup.parts)
    assert p["target_ml"] == 150
    assert valve.vertical_slide is None and valve.hinge.axis == (1, 0, 0)
    knobs = [g.pose.pos for g in valve.parts if g.name.startswith("knob")]
    assert len(knobs) == 4 and all(x == 0 for x, _, _ in knobs)
    assert valve.initial_pose.pos[1] == p["nozzle"][1]
    assert flow(0.045, p) == 0
    assert flow((0.045 + 0.94) / 2, p) == pytest.approx(29)
    assert flow(valve.hinge.travel_rad, p) == pytest.approx(58)


def open_valve(f):
    f.object_poses["cup"].pos = [-0.055, 0.045, 0]
    f.object_poses["valve"].quat_wxyz = [cos(0.5), sin(0.5), 0, 0]


@pytest.mark.parametrize("amount", [140, 150, 160])
def test_captured_water_requires_shutdown_and_uninterrupted_hold(amount):
    f, c, step = fixture(WaterFillingTask)
    c.update(left=True, right=True)
    open_valve(f)
    assert step()["metrics"]["flow_ml_s"] == 58
    assert not step(26, volumes=(amount, 0, 0))["success"]
    f.object_poses["valve"].quat_wxyz = [1, 0, 0, 0]
    assert not step(26, volumes=(amount, 0.1, 0))["success"]
    assert not step(25, volumes=(amount, 0, 0))["success"]
    f.object_linvels["cup"][0] = 0.016
    step(volumes=(amount, 0, 0))
    f.object_linvels["cup"][0] = 0
    assert not step(25, volumes=(amount, 0, 0))["success"]
    assert step(volumes=(amount, 0, 0))["success"]


@pytest.mark.parametrize("fault", ["unheld", "no_turn", "off_axis", "early_shut", "no_close", "lost_grip"])
def test_volume_alone_cannot_complete_episode(fault):
    f, c, step = fixture(WaterFillingTask)
    open_valve(f)
    c.update(left=fault != "unheld", right=fault != "no_turn")
    if fault == "off_axis":
        f.object_poses["cup"].pos[0] += 0.0181
    step()
    c.update(left=True, right=fault != "no_close")
    f.object_poses["cup"].pos[0] = -0.055
    f.object_poses["valve"].quat_wxyz = [1, 0, 0, 0]
    step(volumes=(139.9 if fault == "early_shut" else 150, 0, 0))
    if fault == "lost_grip":
        c["left"] = False
        step(volumes=(150, 0, 0))
        c["left"] = True
    assert not step(30, volumes=(150, 0, 0))["success"]


def test_spill_limit_overfill_and_missing_particles():
    _, _, step = fixture(WaterFillingTask)
    assert step(volumes=(0, 0, 5))["failure_reason"] == "timeout"
    assert step(volumes=(0, 0, 5.01))["failure_reason"] == "excess_spill"
    _, _, step = fixture(WaterFillingTask)
    assert step(volumes=(160.01, 0, 0))["failure_reason"] == "overfill"
    _, _, step = fixture(WaterFillingTask)
    missing = step(volumes=None)
    assert missing["failure_reason"] == "missing_observation"
    assert missing["score_0_100"] is None and missing["success"] is None


def test_motrix_water_activation_and_reset():
    """Verify the actual digit contacts in the scripted rollout, independently of scoring."""
    pytest.importorskip("wuji_bench.runtime.water")

    from controller_bench.core.base_env import BaseTaskEnv
    from controller_bench.runtime import TaskRuntime
    from draft_scripts.kitchen_demo import KitchenAgent
    from tracks.track5_functional.tasks.water_filling.policy import ScriptPolicy

    ep = WaterFillingTask().build_episode(TRACK, seed=7)
    rt = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
    policy = ScriptPolicy()
    with rt.session(ep) as task:
        state = rt.scene_manager.initial_state
        assert rt.plan_manager.plan(KitchenAgent(), state, task.available_skills)
        policy.reset(
            {
                "skill": ep.skill,
                "robot_id": ep.scene.robot_id,
                "action_schema": rt.robot_manager.action_schema(),
            }
        )
        water = rt.capability_managers["cup_water"]
        sim = rt.env.sim
        backend = sim.backend
        names = backend.get_geom_names()
        pairs = np.uint32(
            [
                (names.index("valve_stem"), names.index("valve_" + part))
                for part in ["hub", "horizontal", "vertical"]
            ]
        )
        assert not backend.model.get_contact_query(backend.data).is_colliding(pairs).any()
        hands = []
        for side in ("left", "right"):
            prefix = f"{side}_wuji2:{side[0]}_"
            hands.append(
                tuple(
                    backend.model.get_link(prefix + link)
                    for link in ("wrist", "thumb_proximal", "thumb_tip_sensor_frame")
                )
            )

        def check_hands():
            for wrist, thumb, tip in hands:
                # The palm normal is -local Y on the left, +local Y on the right.
                assert wrist.get_rotation_mat(backend.data).reshape(3, 3)[0, 1] < -cos(pi / 180)
                axis = (tip.get_position(backend.data) - thumb.get_position(backend.data)).reshape(3)
                assert axis[2] > np.linalg.norm(axis) * cos(5 * pi / 180)

        check_hands()
        transitions = []
        flowing = False
        # Keep the CPU-only smoke run short. The GPU run checks the full fill and reversal.
        complete = water.water.device.is_cuda
        for _ in range(ep.max_episode_steps if complete else 340):
            obs = rt.observation_manager.observe(state, policy)
            state = rt.step(task, state, policy.act(obs))
            check_hands()
            m = rt.evaluation_manager.metrics
            if (m["flow_ml_s"] > 0) != flowing:
                contacts = task.contacts
                pairs = contacts.pairs[contacts.sections["right"]]
                hits = backend.model.get_contact_query(backend.data).is_colliding(pairs)[0]
                transitions.append(set(contacts.fingers["right"][hits]))
                flowing = not flowing
            if state.step_index == 340:
                assert m["opened"] and m["valve_deg"] > 20
                assert m["cup_ml"] > 0 and m["incoming_ml"] > 0 and m["water_load_n"] > 0
                assert m["spill_ml"] == 0 and not rt.evaluation_manager.succeeded
            if rt.evaluation_manager.done:
                break
        assert transitions[0] == {"index"}
        if complete:
            assert transitions == [{"index"}, {"middle"}]
            assert rt.evaluation_manager.succeeded
        water.reset(seed=7)
        task.reset(seed=7)
        assert not task.opened and not water.water.count
        assert len(sim.before_substep) == 1
    assert not sim.before_substep
    policy.close()
