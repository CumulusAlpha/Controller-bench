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


def test_nine_metrics_use_scored_denominators_and_missing_coverage():
    rows = [
        {
            "status": "ok",
            "track": "track5_functional",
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

    controller = _build_controller("controller_bench.tasks.hammer_policy:ScriptPolicy", None)
    try:
        assert controller.manifest.name == "hammer_nail_script"
    finally:
        controller.close()
