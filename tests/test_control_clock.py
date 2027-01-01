"""Integration coverage for separate scoring and policy clocks and filtered metadata."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from baselines.pose_agent import PoseAgent
from baselines.simtoolreal.prepare_lift import build
from controller_bench.adapters import HoldController
from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.taxonomy import ObsModality, TrackId
from controller_bench.core.types import (
    ActionCmd,
    PerturbationEvent,
    Pose6D,
    PromptContext,
)
from controller_bench.runners.s0_runner import S0Runner
from controller_bench.runners.task_runner import TaskDatasetBuilder, TaskEvaluator
from tracks.track4_language_atomic.tasks.mug_flipping.task import MugFlippingTask


class Probe(HoldController):
    def __init__(self, hz, *, state=False):
        super().__init__(
            obs_modality=ObsModality.STATE if state else ObsModality.PROPRIO_ONLY
        )
        self.manifest.control_dt = 1 / hz
        self.manifest.metadata["robot_frames"] = ["link7"]

    def reset(self, episode_meta):
        self.meta = episode_meta
        self.seen = []

    def act(self, obs):
        self.seen.append(obs)
        return ActionCmd(mode="joint_delta", joint_targets=[0.001] * 29)


@pytest.mark.parametrize("physics, rate", [(600, 20), (600, 50), (600, 60), (500, 60)])
def test_clock_preserves_event_time_and_hold(physics, rate):
    env = BaseTaskEnv(physics_hz=physics)
    ep = next(build())
    ep.track = TrackId.TRACK3_INTERACTIVE_ROBUSTNESS
    ep.events = [
        PerturbationEvent(event_id="e", event_type="support_removal", trigger_step=4)
    ]
    policy = Probe(rate)
    try:
        result, records = S0Runner(env).run_episode(ep, policy, max_steps_override=10)
        assert len(records) == 10 and records[3].events_triggered == ["e"]
        assert env.sim.get_full_state().sim_time_s == pytest.approx(0.2)
        assert len(policy.seen) == rate // 5
        if physics == 600:
            assert result.metadata["timing"]["measured_control_hz"] == pytest.approx(
                rate
            )
        assert (
            result.metadata["timing"]["max_deadline_error_s"] <= 0.5 / physics + 1e-10
        )
        for i, obs in enumerate(policy.seen):
            assert obs.step_index == i and obs.sim_time_s == pytest.approx(
                i / rate, abs=0.5 / physics
            )
            assert obs.object_state is None
            assert list(obs.proprio["robot_frames"]) == ["link7"]
        meta = policy.meta
        assert meta["control_dt"] == 1 / rate and meta[
            "evaluation_dt"
        ] == pytest.approx(0.02)
        assert meta["hand_mode"] == "single_left"
        schema = meta["observation_schema"]
        assert schema["joint_names"] == env.sim.actuator_joint_names
        assert schema["base_pose"]["pos"] == pytest.approx([0, 0.8, 0])
        assert "object_geometry" not in schema and "events" not in meta
    finally:
        env.close()


def test_robot_frame_access_is_not_an_object_pose_backdoor():
    env = BaseTaskEnv()
    policy = Probe(60)
    policy.manifest.metadata["robot_frames"] = ["mug"]
    try:
        with pytest.raises(ValueError, match="robot frame"):
            S0Runner(env).run_episode(next(build()), policy, max_steps_override=1)
    finally:
        env.close()


def test_delta_is_resolved_once_at_low_frequency():
    from controller_bench.runtime.control import ControlScheduler
    from controller_bench.runtime.robot import RobotManager

    env = BaseTaskEnv(physics_hz=600)
    ep = next(build())
    try:
        state = env.reset(ep)
        robot = RobotManager()
        robot.bind_env(env)
        policy = Probe(20)
        scheduler = ControlScheduler(robot, policy)
        scheduler.reset(ep, ep.skill)
        env.sim.step = Mock(wraps=env.sim.step)
        for _ in range(2):
            state = scheduler.advance(state, lambda _: SimpleNamespace(proprio={}))
        assert env.sim.step.call_count == 2
        assert (
            env.sim.step.call_args_list[0].args[0]
            == env.sim.step.call_args_list[1].args[0]
        )
        assert scheduler.calls == 1
    finally:
        env.close()


def test_language_plan_and_track4_clock():
    model = Mock()
    intent = {
        "skill": "mug_flipping",
        "object": "mug",
        "orientation": "upright",
        "translation": "keep_center",
    }
    model.create_chat_completion.return_value = {
        "choices": [{"message": {"content": json.dumps(intent)}}]
    }
    track = TrackId.TRACK4_LANGUAGE_ATOMIC
    ep = TaskDatasetBuilder(track).build(
        task_id=MugFlippingTask.task_id,
        arm="kuka_iiwa_14",
        hand="sharpa",
        hand_side="left",
        seed=7,
    )[0]
    policy = Probe(60, state=True)
    row = TaskEvaluator(track).evaluate(
        [ep],
        policy,
        agent=PoseAgent(model),
        single_pass=True,
        physics_hz=600,
        max_steps=5,
    )["episodes"][0]
    assert row["steps_taken"] == 5 and row["timing"]["policy_calls"] == 6
    assert row["simulation_time_s"] == pytest.approx(0.1)
    assert row["api_valid"] and row["llm_calls"] == 1
    assert policy.seen[0].goal["target_object_pose"]["quat_wxyz"] == [1, 0, 0, 0]
    schema = policy.meta["observation_schema"]
    assert schema["object_geometry"]["mug"]["shape"] == "compound"
    assert "initial_pose" not in json.dumps(schema)
    assert "checker" not in json.dumps(policy.meta)
    assert "functional_checker" not in str(model.create_chat_completion.call_args)


def test_malformed_model_output_and_invalid_clock():
    agent = PoseAgent(Mock())
    agent.model.create_chat_completion.return_value = {
        "choices": [{"message": {"content": "oops"}}]
    }
    state = SimpleNamespace(object_poses={"mug": Pose6D()})
    assert (
        agent.plan_goals(PromptContext(language_instruction="turn"), state, ["turn"])
        == []
    )
    with pytest.raises(ValueError, match="integral"):
        BaseTaskEnv(physics_hz=501)
