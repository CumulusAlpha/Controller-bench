"""Contract, anti-leakage, IPC socket, and UniLab[Motrix] end-to-end tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

from controller_bench.adapters.controller_api import (
    HoldController,
    ReactiveGraspController,
    S0SocketServer,
    SocketS0Controller,
)
from controller_bench.adapters.obs_filter import filter_observation_for_manifest
from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.registry import load_robot_config, load_sim_config
from controller_bench.core.taxonomy import ControllerManifest, GoalType, ObsModality, TrackId
from controller_bench.core.types import (
    BackgroundSpec,
    EpisodeSpec,
    FullSimState,
    GoalSpec,
    ObjectSpec,
    PerturbationEvent,
    Pose6D,
    SceneSpec,
)
from controller_bench.metrics.reporting import compute_robustness_auc
from controller_bench.runners.s0_runner import S0Runner


def _make_sample_episode(events: list[PerturbationEvent] | None = None, num_goals: int = 1) -> EpisodeSpec:
    robot = load_robot_config("wuji2")
    init_pose = Pose6D(pos=[0.0, 0.0, 0.30], quat_wxyz=[1.0, 0.0, 0.0, 0.0])
    goals = [
        GoalSpec(
            goal_id=f"g{i}",
            skill="in_hand_rotation",
            target_object_id="target_object",
            target_object_pose=Pose6D(pos=[0.0, 0.0, 0.30], quat_wxyz=[0.9238795, 0.0, 0.0, 0.3826834]),
            target_robot_qpos=list(robot.default_qpos),
            max_steps=15,
            hold_steps=2,
        )
        for i in range(num_goals)
    ]
    return EpisodeSpec(
        episode_id="test_ep_0001",
        track=TrackId.TRACK1_ATOMIC,
        source_dataset="unit_test",
        source_sequence="unit_seq",
        skill="in_hand_rotation",
        scene=SceneSpec(
            robot_id="wuji2",
            objects=[
                ObjectSpec(
                    object_id="cube_0",
                    name="target_object",
                    geometry_type="box",
                    size=[0.025, 0.025, 0.025],
                    initial_pose=init_pose,
                )
            ],
            background=BackgroundSpec(preset="tabletop", table_height=0.0),
            initial_hand_pose=Pose6D(pos=[0.0, 0.0, 0.22], quat_wxyz=[1.0, 0.0, 0.0, 0.0]),
            initial_robot_qpos=list(robot.default_qpos),
        ),
        goals=goals,
        events=events or [],
        max_episode_steps=15,
    )


def test_robot_configs_load() -> None:
    wuji = load_robot_config("wuji2")
    assert wuji.status == "active"
    assert wuji.num_actuated_joints == 20


def test_sim_config_is_applied_by_default() -> None:
    config = load_sim_config()
    env = BaseTaskEnv()
    assert env.backend_type == config["backend"]
    assert env.sim_dt == config["sim_dt"]
    assert env.substeps == config["substeps"]
    assert env.num_envs == config["num_envs"]
    assert env.gravity == config["gravity"]
    assert BaseTaskEnv(backend_type="motrix_gpu").backend_type == "motrix_gpu"


def test_obs_filter_prevents_information_leakage() -> None:
    state = FullSimState(
        step_index=3,
        sim_time_s=0.06,
        robot_qpos=[0.1] * 20,
        robot_qvel=[0.0] * 20,
        hand_pose=Pose6D(),
        object_poses={"target_object": Pose6D(pos=[0.01, 0.02, 0.30])},
        tactile_forces={"thumb": 0.8},
        camera_frames={"wrist_cam": "dummy_frame"},
    )
    goal = GoalSpec(
        goal_id="g0",
        target_object_pose=Pose6D(pos=[0.0, 0.0, 0.32]),
        target_robot_qpos=[0.2] * 20,
    )

    # Vision-based controller must NOT receive privileged object pose
    vis_manifest = ControllerManifest(
        name="vis_s0",
        goal_type=GoalType.OBJECT_CENTRIC,
        obs_modality=ObsModality.VISION_RGBD,
    )
    obs_vis = filter_observation_for_manifest(
        episode_id="e0", active_goal_index=0, state=state, goal=goal, manifest=vis_manifest
    )
    assert obs_vis.object_state is None
    assert obs_vis.tactile is None
    assert obs_vis.vision is not None
    assert "target_robot_qpos" not in obs_vis.goal

    # Tactile-only controller gets tactile, NOT privileged object pose or vision
    tac_manifest = ControllerManifest(
        name="tac_s0",
        goal_type=GoalType.HAND_CENTRIC,
        obs_modality=ObsModality.TACTILE,
    )
    obs_tac = filter_observation_for_manifest(
        episode_id="e0", active_goal_index=0, state=state, goal=goal, manifest=tac_manifest
    )
    assert obs_tac.object_state is None
    assert obs_tac.vision is None
    assert obs_tac.tactile is not None
    assert "target_object_pose" not in obs_tac.goal
    assert obs_tac.goal["target_robot_qpos"] == [0.2] * 20


def test_robustness_auc() -> None:
    assert abs(compute_robustness_auc({1.0: 1.0, 2.0: 1.0, 4.0: 1.0}) - 1.0) < 1e-9
    assert abs(compute_robustness_auc({0.0: 1.0, 1.0: 0.0}) - 0.5) < 1e-9


def test_unilab_motrix_env_and_events_e2e() -> None:
    ev_force = PerturbationEvent(
        event_id="ev_f",
        event_type="external_force",
        trigger_step=4,
        duration_steps=3,
        severity=2.0,
        params={"body_name": "target_object", "force_xyz": [2.0, 0.0, 0.0]},
    )
    ev_phys = PerturbationEvent(
        event_id="ev_p",
        event_type="physics_shift",
        trigger_step=0,
        severity=0.5,
        params={"friction_scale": 0.7, "mass_scale": 1.3, "kp_scale": 0.8},
    )
    ep = _make_sample_episode(events=[ev_phys, ev_force])
    env = BaseTaskEnv(backend_type="motrix")
    runner = S0Runner(env)
    ctrl = HoldController()
    try:
        res, records = runner.run_episode(ep, ctrl, max_steps_override=10)
        assert res.steps_taken > 0
        assert any("ev_f" in r.events_triggered for r in records)
    finally:
        env.close()


def test_unix_socket_s0_roundtrip_on_unilab_motrix() -> None:
    ep = _make_sample_episode()
    with tempfile.TemporaryDirectory() as td:
        sock_path = Path(td) / "s0.sock"
        server = S0SocketServer(ReactiveGraspController(), sock_path)
        server.start_background()
        client = SocketS0Controller(sock_path)
        env = BaseTaskEnv(backend_type="motrix")
        runner = S0Runner(env)
        try:
            assert client.manifest.name == "baseline_reactive_grasp"
            res, records = runner.run_episode(ep, client, max_steps_override=8)
            assert res.steps_taken > 0
            assert len(records) == res.steps_taken
        finally:
            client.close()
            env.close()
            server.stop()
