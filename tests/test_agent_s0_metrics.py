import sys

import pytest
from fixtures import task_plugin  # noqa: F401 - register test-only tasks

from controller_bench.core.taxonomy import TrackId
from controller_bench.metrics.agent_s0 import (
    AgentMetricsTracker,
    aggregate_agent_metrics,
)
from controller_bench.metrics.reporting import format_markdown_report


def test_request_usage_prefers_total_and_does_not_double_count_video():
    tracker = AgentMetricsTracker()
    tracker.record_request(
        {
            "request_id": "a",
            "total_tokens": 17,
            "input_tokens": 10,
            "video_tokens": 4,
            "output_tokens": 7,
        },
        inference_time_s=0.25,
    )
    tracker.record_request(
        {"request_id": "a", "total_tokens": 99},
        inference_time_s=1.0,
    )
    assert tracker.llm_calls == 1
    assert tracker.total_tokens == 17
    assert tracker.inference_time_s == 0.25


def test_missing_usage_is_not_imputed():
    tracker = AgentMetricsTracker()
    tracker.record_request({"request_id": "a"}, inference_time_s=0.1)
    assert tracker.llm_calls == 1
    assert tracker.total_tokens is None
    assert tracker.tokens_complete is False


def test_custom_agent_can_explicitly_report_zero_requests():
    tracker = AgentMetricsTracker()
    assert tracker.llm_calls is None
    tracker.mark_telemetry_known()
    assert tracker.llm_calls == tracker.total_tokens == tracker.inference_time_s == 0


def test_metrics_use_scored_denominators_and_missing_coverage():
    rows = [
        {
            "status": "ok",
            "track": "track4_language_atomic",
            "success": True,
            "score_0_100": 100,
            "total_tokens": 20,
            "llm_calls": 1,
            "correction_count": 0,
            "closed_loop": True,
            "first_pass_eligible": True,
            "task_completion_time_s": 2.0,
            "llm_inference_time_s": 0.4,
            "stage_points": {"stage": 100},
        },
        {
            "status": "ok",
            "track": "track5_functional",
            "success": False,
            "score_0_100": 25,
            "total_tokens": None,
            "llm_calls": None,
            "correction_count": 1,
            "closed_loop": True,
            "first_pass_eligible": True,
            "task_completion_time_s": None,
            "llm_inference_time_s": None,
            "stage_points": {"stage": 25},
        },
        {"status": "incomplete", "success": None, "score_0_100": None},
    ]
    report = aggregate_agent_metrics(rows)
    assert report["N"] == 2
    assert report["S"] == 1
    assert report["success_rate"] == 50.0
    assert report["functional_progress"] == 62.5
    assert report["total_tokens_coverage"] == 0.5
    assert report["tokens_per_success"] is None
    assert report["first_pass_N"] == 2
    assert report["task_completion_time_success_N"] == 1
    assert report["correction_count"] == 0.5
    assert report["correction_count_p90"] == pytest.approx(0.9)
    assert report["correction_valid_N"] == 2


def test_incomplete_tool_report_omits_correction_metrics():
    report = aggregate_agent_metrics([{"status": "incomplete", "tool_mode": "ik"}])
    assert report["incomplete_N"] == 1
    assert not {"correction_count", "correction_count_p90", "correction_valid_N"} & report.keys()


def test_markdown_includes_agent_metrics_table():
    text = format_markdown_report(
        {
            "track": "track5_functional",
            "controller": {},
            "summary": {},
            "agent_s0_metrics": {
                "success_rate": 50.0,
                "N": 2,
                "S": 1,
                "functional_progress": 50.0,
                "total_tokens": None,
                "total_tokens_valid_N": 0,
                "tokens_per_success": None,
                "llm_calls": None,
                "correction_count": None,
                "correction_valid_N": 0,
                "first_pass_success_rate": None,
                "first_pass_N": 0,
                "task_completion_time_p50_s": None,
                "task_completion_time_p95_s": None,
                "task_completion_time_success_N": 0,
                "llm_inference_time": None,
                "llm_inference_time_valid_N": 0,
            },
        }
    )
    assert "Track 4–6 Agent/S0 Metrics" in text
    assert "Success Rate" in text
    assert "N/A" in text


def test_cli_loads_in_process_controller_class():
    from controller_bench.runners.task_cli import _build_controller

    controller = _build_controller("tracks.track4_language_atomic.tasks.hammer_nail.policy:ScriptPolicy", None)
    try:
        assert controller.manifest.name == "hammer_nail_script"
    finally:
        controller.close()


@pytest.mark.parametrize("track", [
    TrackId.TRACK4_LANGUAGE_ATOMIC,
    TrackId.TRACK5_FUNCTIONAL,
    TrackId.TRACK6_VIDEO_CONDITIONED,
])
@pytest.mark.parametrize(
    ("flags", "message"),
    [([], "is required for evaluation"), (["--agent", "oracle"], "Use --agent module:AgentClass")],
)
def test_eval_cli_rejects_missing_or_retired_agent_before_loading_dataset(
    track, flags, message, monkeypatch, capsys
):
    from controller_bench.runners import task_cli

    def unexpected_load(*args):
        pytest.fail("agent must be validated before loading a dataset")

    monkeypatch.setattr(task_cli.TaskDatasetBuilder, "load_dataset", unexpected_load)
    monkeypatch.setattr(sys, "argv", ["cbench eval", *flags])
    with pytest.raises(SystemExit) as error:
        task_cli.evaluate(track)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(("flag", "expected"), [("--help", "--agent"), ("--list-tasks", "tip_block")])
def test_eval_cli_help_and_listing_need_no_agent(flag, expected, monkeypatch, capsys):
    from controller_bench.runners import task_cli

    monkeypatch.setattr(sys, "argv", ["cbench eval", flag])
    with pytest.raises(SystemExit) as error:
        task_cli.evaluate(TrackId.TRACK4_LANGUAGE_ATOMIC)
    assert error.value.code == 0
    assert expected in capsys.readouterr().out


def test_retired_agent_is_no_longer_defined_or_exported():
    from controller_bench import adapters
    from controller_bench.adapters import agent_api

    assert not hasattr(agent_api, "OracleAgent")
    assert not hasattr(adapters, "OracleAgent")
    assert "OracleAgent" not in adapters.__all__
