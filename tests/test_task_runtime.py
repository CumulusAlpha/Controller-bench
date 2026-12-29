"""Task-level evaluation using scripted Motrix states and the real manager stack."""

from unittest.mock import Mock

import pytest
from fixtures import task_plugin  # noqa: F401 - register test-only tasks
from fixtures.tool_agent import ObservedPoseAgent

from controller_bench.adapters.agent_api import BaseAgent
from controller_bench.adapters.controller_api import HoldController
from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import ActionCmd, FullSimState, PromptContext
from controller_bench.runtime.runtime import TaskRuntime
from controller_bench.tasks import get_task

T4 = TrackId.TRACK4_LANGUAGE_ATOMIC
T5 = TrackId.TRACK5_FUNCTIONAL
T6 = TrackId.TRACK6_VIDEO_CONDITIONED


class ScriptedEnv(BaseTaskEnv):
    """Start at the scene pose, then replay a sequence of measured object poses."""

    def __init__(self, pose_at_step):
        super().__init__()
        self.pose_at_step = pose_at_step
        self.closes = 0
        self.speed = 0.0

    def reset(self, episode):
        self.episode = episode
        self.steps = 0
        return self._state(episode.scene.objects[0].initial_pose)

    def step(self, action):
        self.steps += 1
        return self._state(self.pose_at_step(self.steps))

    def _state(self, pose):
        name = self.episode.scene.objects[0].name
        velocities = {name: [0.0] * 3} if pose is not None else {}
        return FullSimState(
            step_index=self.steps,
            sim_time_s=self.steps * self.sim_dt * self.substeps,
            robot_qpos=[0.0] * 20,
            robot_qvel=[0.0] * 20,
            hand_pose=self.episode.scene.initial_hand_pose,
            object_poses={name: pose} if pose is not None else {},
            object_linvels={name: [self.speed, 0.0, 0.0]} if pose is not None else {},
            object_angvels=velocities,
        )

    def close(self):
        self.closes += 1


class ScriptedAgent(BaseAgent):
    def __init__(self, goals):
        self.goals = goals

    def plan_goals(self, prompt, initial_state, available_skills):
        self.prompt = prompt
        return self.goals


def test_success_requires_consecutive_samples_and_resets_between_runs():
    ep = get_task("tip_block").build_episode(T4, seed=0)
    goal = ep.goals[0]
    start = ep.scene.objects[0].initial_pose
    env = ScriptedEnv(lambda step: start if step == 3 else goal.target_object_pose)
    runtime = TaskRuntime(env)
    controller = HoldController()
    controller.close = Mock()

    agent = ObservedPoseAgent()
    for _ in range(2):
        result = runtime.run_episode(ep, controller, agent=agent)
        assert result["success"] is True
        assert result["api_valid"] is True
        assert result["steps_taken"] == 3 + goal.hold_steps
        assert result["score_0_100"] == 100
    assert env.closes == 2
    controller.close.assert_not_called()


@pytest.mark.parametrize("track", [T4, T5])
def test_agent_goal_drives_s0_but_cannot_redefine_task_success(track):
    task = get_task("tip_block" if track == T4 else "seat_block")
    ep = task.build_episode(track, seed=0)
    original = ep.model_copy(deep=True)
    start = ep.scene.objects[0].initial_pose
    goal = ep.goals[0].model_copy(deep=True)
    goal.target_object_pose = start
    agent = ScriptedAgent([goal])
    controller = HoldController()
    controller.act = Mock(wraps=controller.act)

    result = TaskRuntime(ScriptedEnv(lambda step: start)).run_episode(
        ep, controller, agent=agent, max_steps=goal.hold_steps + 1
    )

    obs = controller.act.call_args.args[0]
    assert obs.goal["target_object_pose"] == start.model_dump(mode="json")
    assert obs.object_state is None
    assert result["api_valid"] is True
    assert result["success"] is False
    assert result["failure_reason"] == "timeout"
    assert ep == original


@pytest.mark.parametrize("track", [T5, T6])
def test_functional_tasks_share_scoring_and_expose_only_public_prompt(track, tmp_path):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"test path passed to the agent")
    ep = get_task("seat_block").build_episode(
        track, seed=0, demo_video_path=str(video) if track == T6 else None
    )
    ep.prompt.metadata["private"] = True
    ep.prompt.demo_stage_annotations = [{"start_s": 0.0, "end_s": 1.0}]
    agent = ScriptedAgent(ep.goals)
    env = ScriptedEnv(lambda step: ep.goals[0].target_object_pose)

    result = TaskRuntime(env).run_episode(ep, HoldController(), agent=agent)

    assert result["success"] is True
    assert result["score_0_100"] == 100
    if track == T6:
        assert agent.prompt == PromptContext(
            demo_video_path=str(video),
            demo_stage_annotations=ep.prompt.demo_stage_annotations,
        )
    else:
        assert agent.prompt == PromptContext(language_instruction=ep.prompt.language_instruction)


def test_slot_checker_requires_rest_even_at_the_exact_goal_pose():
    ep = get_task("seat_block").build_episode(T5, seed=0)
    goal = ep.goals[0]
    env = ScriptedEnv(lambda step: goal.target_object_pose)
    env.speed = 0.1
    result = TaskRuntime(env).run_episode(
        ep, HoldController(), agent=ObservedPoseAgent(), max_steps=goal.hold_steps
    )

    assert result["success"] is False
    assert result["failure_reason"] == "timeout"
    assert result["stage_points"] == {"near_slot": 25, "seated": 0}
    assert result["score_0_100"] == 25


@pytest.mark.parametrize("bad_plan", ["empty", "unknown_skill", "wrong_object", "nan_pose", "wrong_qpos"])
def test_invalid_plan_rejected_before_acting(bad_plan):
    ep = get_task("tip_block").build_episode(T4, seed=0)
    env = ScriptedEnv(lambda step: ep.goals[0].target_object_pose)
    controller = HoldController()
    controller.act = Mock(wraps=controller.act)

    goal = ep.goals[0].model_copy(deep=True)
    if bad_plan == "unknown_skill":
        goal.skill = "unknown"
    elif bad_plan == "wrong_object":
        goal.target_object_id = "absent"
    elif bad_plan == "nan_pose":
        goal.target_object_pose.pos[0] = float("nan")
    elif bad_plan == "wrong_qpos":
        goal.target_robot_qpos = [0.0] * 19
    agent = ScriptedAgent([] if bad_plan == "empty" else [goal])

    result = TaskRuntime(env).run_episode(ep, controller, agent=agent)

    assert result["failure_reason"] == "invalid_plan"
    assert result["api_valid"] is False
    assert result["steps_taken"] == 0
    controller.act.assert_not_called()
    assert env.closes == 1


def test_subgoals_advance_on_last_allowed_step_without_resetting_the_scene():
    ep = get_task("seat_block").build_episode(T5, seed=0)
    final = ep.goals[0]
    first = final.model_copy(deep=True)
    first.goal_id = "steady"
    first.target_object_pose = ep.scene.objects[0].initial_pose
    first.hold_steps = first.max_steps = 2
    agent = ScriptedAgent([first, final])
    env = ScriptedEnv(lambda step: first.target_object_pose if step <= 2 else final.target_object_pose)
    controller = HoldController()
    controller.act = Mock(wraps=controller.act)

    result = TaskRuntime(env).run_episode(ep, controller, agent=agent)

    assert result["success"] is True
    assert env.steps == 2 + final.hold_steps
    observations = [call.args[0] for call in controller.act.call_args_list]
    assert [obs.active_goal_index for obs in observations] == [0, 0] + [1] * final.hold_steps
    assert observations[2].goal["goal_id"] == final.goal_id


@pytest.mark.parametrize(
    "action",
    [
        ActionCmd(joint_targets=[0.0] * 19),
        ActionCmd(joint_targets=[float("nan")] * 20),
        ActionCmd(joint_targets=[0.0] * 20, mode="torque"),
    ],
)
def test_invalid_actions_do_not_reach_physics(action):
    ep = get_task("tip_block").build_episode(T4, seed=0)
    env = ScriptedEnv(lambda step: ep.goals[0].target_object_pose)
    controller = HoldController()
    controller.act = Mock(return_value=action)
    with pytest.raises(ValueError, match="joint"):
        TaskRuntime(env).run_episode(ep, controller, agent=ObservedPoseAgent())
    assert env.steps == 0
    assert env.closes == 1


def test_missing_checker_does_not_fall_back_to_pose_scoring():
    ep = get_task("seat_block").build_episode(T5, seed=0)
    ep.prompt.functional_checker_id = None
    env = ScriptedEnv(lambda step: ep.goals[0].target_object_pose)
    with pytest.raises(ValueError, match="checker"):
        TaskRuntime(env).run_episode(ep, HoldController(), agent=ObservedPoseAgent())


def test_video_must_still_exist_at_evaluation(tmp_path):
    path = tmp_path / "demo.mp4"
    path.write_bytes(b"temporary demo")
    ep = get_task("seat_block").build_episode(T6, seed=0, demo_video_path=str(path))
    path.unlink()
    env = ScriptedEnv(lambda step: ep.goals[0].target_object_pose)
    with pytest.raises(FileNotFoundError):
        TaskRuntime(env).run_episode(ep, HoldController(), agent=ObservedPoseAgent())


def test_missing_measurement_is_incomplete_not_success():
    ep = get_task("seat_block").build_episode(T5, seed=0)
    result = TaskRuntime(ScriptedEnv(lambda step: None)).run_episode(
        ep, HoldController(), agent=ObservedPoseAgent(), max_steps=1
    )
    assert result["status"] == "incomplete"
    assert result["success"] is None
    assert result["score_0_100"] is None


def test_controller_exception_releases_environment():
    ep = get_task("tip_block").build_episode(T4, seed=0)
    env = ScriptedEnv(lambda step: ep.goals[0].target_object_pose)
    controller = HoldController()
    controller.act = Mock(side_effect=RuntimeError("policy offline"))
    with pytest.raises(RuntimeError, match="policy offline"):
        TaskRuntime(env).run_episode(ep, controller, agent=ObservedPoseAgent())
    assert env.closes == 1


def test_optional_managers_reset_with_seed_contribute_signals_and_unwind(monkeypatch):
    from controller_bench.runtime.base import CapabilityManager

    calls = []

    class Sensor(CapabilityManager):
        capability_name = "sensor"

        def initialize(self, runtime):
            super().initialize(runtime)
            assert runtime.env.episode is self.episode
            calls.append("init")

        def reset(self, env_ids=None, seed=None):
            calls.append(seed)

        def extract_signals(self, state):
            return {"sensor_value": state.step_index}

        def close(self):
            calls.append("close")

    class FailingSensor(CapabilityManager):
        capability_name = "second"

        def reset(self, **kwargs):
            raise RuntimeError("sensor offline")

        def close(self):
            calls.append("close second")

    task = get_task("tip_block")
    ep = task.build_episode(T4, seed=42)
    env = ScriptedEnv(lambda step: ep.goals[0].target_object_pose)
    runtime = TaskRuntime(env)
    monkeypatch.setattr(type(task), "capabilities", (Sensor,))
    with runtime.session(ep) as active:
        runtime.evaluation_manager.metric("reading", "sensor_value")
        runtime.step(active, runtime.scene_manager.initial_state, ActionCmd(joint_targets=[0.0] * 20))
        assert runtime.evaluation_manager.metrics["reading"] == 1
    assert calls == ["init", 42, "close"]
    assert not runtime.capability_managers
    monkeypatch.setattr(type(task), "capabilities", (Sensor, FailingSensor))
    with pytest.raises(RuntimeError, match="sensor offline"):
        runtime.run_episode(ep, HoldController(), agent=ObservedPoseAgent())
    assert calls[-2:] == ["close second", "close"]
    assert env.closes == 2
    assert not runtime.capability_managers


@pytest.mark.parametrize("options", [{}, {"agent": None}, {"agent": "oracle"}])
def test_missing_or_legacy_agent_is_rejected_before_physics(options, monkeypatch):
    from controller_bench.runners import task_runner

    ep = get_task("tip_block").build_episode(T4)
    controller = HoldController()
    env = ScriptedEnv(lambda _: None)
    env.reset = Mock(side_effect=AssertionError("must not reset physics"))
    allocate = Mock(side_effect=AssertionError("must not create an environment"))
    monkeypatch.setattr(task_runner, "BaseTaskEnv", allocate)

    with pytest.raises(TypeError, match="agent"):
        TaskRuntime(env).run_episode(ep, controller, **options)
    with pytest.raises(TypeError, match="agent"):
        task_runner.TaskEvaluator(T4).evaluate([ep], controller, **options)
    env.reset.assert_not_called()
    allocate.assert_not_called()


def test_prepare_reload_and_aggregate_without_imputing_missing_samples(tmp_path, monkeypatch):
    import json

    from controller_bench.runners import task_runner

    builder = task_runner.TaskDatasetBuilder(T4)
    original = builder.build(task_id="tip_block", seed=7, num_episodes=2)
    _, episodes = builder.load_dataset(builder.save_dataset(original, tmp_path / "dataset.json"))
    assert episodes == original
    assert [ep.metadata["seed"] for ep in episodes] == [7, 8]
    env = ScriptedEnv(
        lambda step: episodes[0].goals[0].target_object_pose if env.episode is episodes[0] else None
    )
    monkeypatch.setattr(task_runner, "BaseTaskEnv", lambda **kwargs: env)
    evaluator = task_runner.TaskEvaluator(T4)
    report = evaluator.evaluate(episodes, HoldController(), agent=ObservedPoseAgent(), max_steps=6)
    summary = report["summary"]
    assert (
        summary["overall"]
        == summary["by_task"]["tip_block"]
        == {"count": 2, "incomplete": 1, "api_validity": 1, "success_rate": 1, "mean_score_0_100": 100}
    )
    path, markdown = evaluator.save_report(report, tmp_path)
    assert json.loads(path.read_text())["episodes"][1]["success"] is None
    assert "By Task" in markdown.read_text()
    with pytest.raises(ValueError):
        task_runner.TaskEvaluator(T5).evaluate(episodes, HoldController(), agent=ObservedPoseAgent())
    with pytest.raises(ValueError):
        builder.build(task_id="seat_block")


def test_final_functional_command_can_be_hand_only_without_changing_checker():
    ep = get_task("seat_block").build_episode(T5)
    command = ep.goals[0].model_copy(deep=True)
    command.target_object_pose = None
    command.target_robot_qpos = [0.0] * 20
    env = ScriptedEnv(lambda step: ep.goals[0].target_object_pose)
    from controller_bench.core.taxonomy import GoalType

    controller = HoldController(goal_type=GoalType.HAND_CENTRIC)
    controller.act = Mock(wraps=controller.act)
    result = TaskRuntime(env).run_episode(ep, controller, agent=ScriptedAgent([command]))
    assert result["success"] and result["api_valid"]
    assert controller.act.call_args.args[0].goal["target_robot_qpos"] == command.target_robot_qpos


def test_model_windows_do_not_count_steps_or_continuations():
    from controller_bench.adapters import PlanUpdate

    ep = get_task("tip_block").build_episode(T4)

    class Planner(ScriptedAgent):
        def plan_goals(self, *args):
            self.record_request(total_tokens=11, inference_time_s=0.1)
            return self.goals

        def replan(self, prompt, state, feedback):
            assert not prompt.functional_checker_params
            self.record_request(
                input_tokens=2,
                video_tokens=3,
                video_in_input=False,
                output_tokens=1,
                inference_time_s=0.2,
            )
            replacement = self.goals[0].model_copy(update={"goal_id": str(feedback["step"])})
            return PlanUpdate([replacement], "continuation" if feedback["step"] == 2 else "correction")

    runtime = TaskRuntime(ScriptedEnv(lambda _: ep.scene.objects[0].initial_pose))
    result = runtime.run_episode(
        ep,
        HoldController(),
        agent=Planner(ep.goals),
        closed_loop=True,
        feedback_interval=2,
        max_steps=6,
    )
    assert result["llm_calls"] == 3 and result["total_tokens"] == 23
    assert result["llm_inference_time_s"] == pytest.approx(0.5)
    assert (
        result["correction_count"] == 1 and result["agent_metrics"]["correction_events"][0]["step"] == 4
    )
    assert not result["first_pass_eligible"]


def test_single_pass_blocks_retry_before_send_and_resets():
    from controller_bench.metrics.agent_s0 import aggregate_agent_metrics

    ep = get_task("tip_block").build_episode(T4)

    class Planner(ScriptedAgent):
        retry = True

        def plan_goals(self, *args):
            with self.model_request() as log:
                log["usage"] = {"total_tokens": 90, "video_tokens": 30}
            if self.retry:
                with self.model_request(kind="repair"):
                    pytest.fail("second request must not be sent")
            return self.goals

    runtime = TaskRuntime(ScriptedEnv(lambda _: ep.goals[0].target_object_pose))
    agent = Planner(ep.goals)
    first = runtime.run_episode(ep, HoldController(), agent=agent, single_pass=True)
    assert first["steps_taken"] == 0 and first["failure_reason"] == "first_pass_request_limit"
    agent.retry = False
    second = runtime.run_episode(ep, HoldController(), agent=agent, single_pass=True)
    summary = aggregate_agent_metrics([first, second])
    assert summary["first_pass_success_rate"] == 50
    assert summary["functional_progress"] is None
    assert summary["total_tokens_sum"] == summary["tokens_per_success"] == 180
    assert summary["llm_calls"] == 1 and summary["correction_count"] is None
    assert second["task_completion_time_s"] >= second["llm_inference_time_s"] >= 0
