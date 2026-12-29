import json
from unittest.mock import Mock

import pytest
from test_task_runtime import T4, T6, ScriptedEnv

from controller_bench.adapters import HoldController, ToolAgent, ToolCall, ToolOptions
from controller_bench.adapters.chat_tools import ChatToolAgent
from controller_bench.metrics.agent_s0 import aggregate_agent_metrics
from controller_bench.runtime import TaskRuntime
from controller_bench.tasks import get_task


class Agent(ToolAgent):
    def __init__(self, *turns):
        self.turns = turns

    def begin_episode(self, prompt, tools, context):
        self.prompt = prompt
        self.tools = tools
        self.context = context
        self.inputs = []

    def next_turn(self, results):
        self.inputs.append(results)
        return self.turns[(len(self.inputs) - 1) % len(self.turns)]


@pytest.fixture
def rig():
    ep = get_task("tip_block").build_episode(T4)
    env = ScriptedEnv(lambda step: ep.goals[0].target_object_pose)
    return TaskRuntime(env), ep, HoldController()


def run(rig, agent, **options):
    rt, ep, ctrl = rig
    return rt.run_episode(
        ep, ctrl, agent=agent, tool_options=ToolOptions("s0", **options)
    )


def test_observation_and_control_schedule_and_early_success(rig):
    rt, ep, ctrl = rig
    call = ToolCall(
        "control_s0",
        {
            "skill": "tip_block",
            "target_object_id": "block",
            "steps": 3,
            "target_object_pose": ep.scene.objects[0].initial_pose.model_dump(),
        },
    )
    a = Agent(
        [
            ToolCall("get_robot_state", {}),
            ToolCall("get_object_state", {"object_id": "block"}),
        ],
        [call, ToolCall("wait", {"steps": 9}), call],
    )
    ctrl.act = Mock(wraps=ctrl.act)
    row = run(rig, a, observation="state")
    assert row["success"] and row["steps_taken"] == 5
    assert row["model_turns"] == 2 and row["tool_calls"] == 5
    assert [e["end_step"] for e in row["tool_events"]] == [0, 0, 3, 5]
    assert ctrl.act.call_count == 3
    assert row["llm_calls"] is None
    assert not {"correction_count", "correction_events", "feedback_events"} & row["agent_metrics"].keys()
    assert (
        a.inputs[0] == []
        and a.inputs[1][1]["pose"] == ep.scene.objects[0].initial_pose.model_dump()
    )
    assert not (
        {"metrics", "functional_success", "goal", "score"} & a.inputs[1][0].keys()
    )
    assert rt.env.closes == 1


def test_observation_only_agent_stops_and_may_not_claim_success(rig):
    row = run(rig, Agent([ToolCall("get_robot_state", {})]), max_turns=3)
    assert row["model_turns"] == 3 and row["steps_taken"] == 0
    assert row["failure_reason"] == "turn_budget" and row["success"] is False
    row = run(rig, Agent([ToolCall("finish", {}), ToolCall("wait", {"steps": 5})]))
    assert row["failure_reason"] == "agent_finished" and row["success"] is False
    assert row["steps_taken"] == 0


def test_invalid_tool_is_recoverable_and_skips_dependent_commands(rig):
    agent = Agent(
        [ToolCall("get_object_state", {"object_id": "block"}), ToolCall("finish", {})],
        [ToolCall("wait", {"steps": 5})],
    )
    row = run(rig, agent)
    assert row["success"] and not row["api_valid"]
    assert "error" in agent.inputs[-1][0] and "skipped" in agent.inputs[-1][1]["error"]
    assert len(row["tool_events"]) == 2


def test_missing_and_budget_and_incompatible_options(rig):
    rt, ep, ctrl = rig
    a = Agent([ToolCall("wait", {"steps": 10})])
    result = rt.run_episode(
        ep, ctrl, agent=a, max_steps=2, tool_options=ToolOptions("s0")
    )
    assert result["failure_reason"] == "timeout" and result["steps_taken"] == 2
    rt.env.pose_at_step = lambda n: None
    result = run(rig, a)
    assert (
        result["success"] is None and result["failure_reason"] == "missing_observation"
    )
    with pytest.raises(ValueError, match="feedback"):
        rt.run_episode(
            ep,
            ctrl,
            agent=a,
            closed_loop=True,
            feedback_interval=2,
            tool_options=ToolOptions("s0"),
        )
    with pytest.raises(ValueError):
        ToolOptions("s0", max_turns=0)
    with pytest.raises(ValueError, match="arm"):
        rt.run_episode(ep, ctrl, agent=a, tool_options=ToolOptions("ik"))
    assert rt.env.closes == 3


def test_video_is_only_public_prompt(tmp_path, rig):
    rt, _, ctrl = rig
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"prompt routing test")
    ep = get_task("seat_block").build_episode(T6, demo_video_path=str(video))
    ep.prompt.metadata["private"] = "not public"
    agent = Agent([ToolCall("finish", {})])
    run((rt, ep, ctrl), agent)
    assert agent.prompt.demo_video_path == str(video)
    assert (
        not agent.prompt.language_instruction and not agent.prompt.functional_checker_id
    )
    assert not agent.prompt.functional_checker_params and not agent.prompt.metadata


def test_empty_or_oversize_batch_rejected_before_actions(rig):
    wait = ToolCall("wait", {"steps": 2})
    for batch in ([], [wait, wait]):
        row = run(rig, Agent(batch), max_tools_per_turn=1)
        assert row["steps_taken"] == 0 and row["failure_reason"] == "invalid_tool_batch"


def test_chat_history_usage_and_turns_reset_per_episode(monkeypatch, rig):
    import io

    from controller_bench.adapters import chat_tools

    sent = []

    def stub(request, **kwargs):
        body = json.loads(request.data)
        messages = body["messages"]
        sent.append(messages)
        names = [tool["function"]["name"] for tool in body["tools"]]
        assert "control_s0" in names and "set_object_goal" not in names
        assert sum(m["role"] == "user" for m in messages) == 1
        first = len(messages) == 2
        call = {
            "id": "q",
            "type": "function",
            "function": {
                "name": "get_robot_state" if first else "wait",
                "arguments": "{}" if first else '{"steps": 5}',
            },
        }
        return io.BytesIO(
            json.dumps(
                {
                    "choices": [{"message": {"tool_calls": [call]}}],
                    "usage": {"total_tokens": 11},
                }
            ).encode()
        )

    monkeypatch.setenv("CBENCH_CHAT_URL", "http://localhost/test")
    monkeypatch.setenv("CBENCH_CHAT_MODEL", "stub")
    monkeypatch.setattr(chat_tools, "urlopen", stub)
    agent = ChatToolAgent()
    rows = [run(rig, agent) for _ in range(2)]
    assert [len(m) for m in sent] == [2, 4, 2, 4]
    assert sent[1][-1]["role"] == "tool" and "robot_qpos" in sent[1][-1]["content"]
    stats = aggregate_agent_metrics(rows)
    assert (
        stats["tokens_per_success"] == 22
        and stats["model_turns"] == stats["llm_calls"] == 2
    )
    assert stats["average_llm_latency_s"] == pytest.approx(
        stats["llm_inference_time_sum_s"] / 4
    )
    assert stats["simulation_time_s"] == pytest.approx(0.1)
    assert not {"correction_count", "correction_count_p90", "correction_valid_N"} & stats.keys()


def test_retry_is_an_extra_request_but_not_an_extra_turn(rig):
    class RetryingAgent(Agent):
        def next_turn(self, results):
            with self.model_request() as attempt:
                attempt["total_tokens"] = 3
            with self.model_request(retry=True) as retry:
                retry["total_tokens"] = 6
            return [ToolCall("wait", {"steps": 5})]

    agent = RetryingAgent()
    row = run(rig, agent)
    assert row["success"] and row["model_turns"] == 1
    assert row["llm_calls"] == 2 and row["total_tokens"] == 9
    rt, ep, ctrl = rig
    row = rt.run_episode(
        ep, ctrl, agent=agent, single_pass=True, tool_options=ToolOptions("s0")
    )
    assert row["failure_reason"] == "first_pass_request_limit"
    assert row["first_pass_request_count"] == 1 and row["steps_taken"] == 0


def test_model_chooses_observation_frequency_at_equal_physics_horizon(rig):
    fast = run(rig, Agent([ToolCall("wait", {"steps": 5})]))
    slow = run(
        rig, Agent([ToolCall("wait", {"steps": 1}), ToolCall("get_robot_state", {})])
    )
    assert fast["success"] and slow["success"]
    assert fast["steps_taken"] == slow["steps_taken"] == 5
    assert fast["model_turns"] == 1 and slow["model_turns"] == 5
    assert fast["tool_calls"] == 1 and slow["tool_calls"] == 10
    assert slow["tool_calls_attempted"] == 9


def test_hand_skill_delivered_through_manifest_without_object_pose(rig):
    from controller_bench.core.taxonomy import GoalType

    rt, ep, _ = rig
    controller = HoldController(goal_type=GoalType.HAND_CENTRIC)
    controller.act = Mock(wraps=controller.act)
    agent = Agent(
        [
            ToolCall(
                "control_s0",
                {
                    "skill": "tip_block",
                    "target_object_id": "block",
                    "target_robot_qpos": [0.1] * 20,
                    "steps": 10,
                },
            )
        ]
    )
    row = run((rt, ep, controller), agent)
    assert row["success"] and row["steps_taken"] == 5
    schema = next(t for t in agent.tools if t["name"] == "control_s0")
    assert "target_object_pose" not in schema["parameters"]["properties"]
    obs = controller.act.call_args.args[0]
    assert (
        obs.goal["target_robot_qpos"] == [0.1] * 20
        and "target_object_pose" not in obs.goal
    )


def test_tool_cli_report_omits_correction_fields(tmp_path, monkeypatch, capsys):
    from controller_bench.runners import task_cli, task_runner

    builder = task_runner.TaskDatasetBuilder(T4)
    episodes = builder.build(task_id="tip_block")
    dataset = builder.save_dataset(episodes, tmp_path / "dataset.json")
    env = ScriptedEnv(lambda _: episodes[0].scene.objects[0].initial_pose)
    monkeypatch.setattr(task_runner, "BaseTaskEnv", lambda **kwargs: env)
    monkeypatch.setattr(
        "sys.argv",
        [
            "cbench eval", "--agent", "fixtures.tool_agent:WaitProbe", "--tool-mode", "s0",
            "--dataset", str(dataset), "--max-steps", "2", "--output-dir", str(tmp_path),
        ],
    )

    task_cli.evaluate(T4)

    payload = (tmp_path / "eval_report.json").read_text()
    report = json.loads(payload)
    row = report["episodes"][0]
    assert row["agent"] == "WaitProbe" and row["api_valid"]
    assert row["failure_reason"] == "timeout" and row["steps_taken"] == 2
    assert row["model_turns"] == 1 and row["tool_calls"] == 2
    cli_output = capsys.readouterr().out
    for field in (
        "correction_count", "correction_count_p90", "correction_valid_N", "correction_events",
        "feedback_events",
    ):
        assert field not in payload
        assert field not in cli_output
    assert "Correction Count" not in (tmp_path / "eval_report.md").read_text()
