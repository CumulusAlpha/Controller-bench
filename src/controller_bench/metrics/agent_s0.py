"""Request-level telemetry and Track 4-6 Agent/S0 metric aggregation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from statistics import mean, quantiles
from typing import Any


@dataclass(frozen=True)
class AgentRequest:
    """One actual model request. ``tokens`` is None when service usage was absent."""

    request_id: str
    tokens: int | None
    input_tokens: int | None = None
    video_tokens: int | None = None
    output_tokens: int | None = None
    inference_time_s: float | None = None
    retry: bool = False
    kind: str = "plan"


@dataclass
class AgentMetricsTracker:
    """Per-episode request telemetry with explicit missing-data handling."""

    requests: list[AgentRequest] = field(default_factory=list)
    correction_count: int = 0
    correction_events: list[dict[str, Any]] = field(default_factory=list)
    feedback_events: list[dict[str, Any]] = field(default_factory=list)
    token_missing_requests: int = 0
    _request_ids: set[str] = field(default_factory=set, repr=False)
    telemetry_available: bool = False

    def reset(self) -> None:
        self.requests.clear()
        self.correction_count = 0
        self.correction_events.clear()
        self.feedback_events.clear()
        self.token_missing_requests = 0
        self._request_ids.clear()
        self.telemetry_available = False

    @staticmethod
    def _number(value: Any) -> int | None:
        if isinstance(value, bool):
            return None
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value) or value < 0 or not value.is_integer():
            return None
        return int(value)

    @staticmethod
    def _duration(value: Any) -> float | None:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) and value >= 0 else None

    def record_request(
        self,
        usage: Mapping[str, Any] | Any | None = None,
        *,
        request_id: str | None = None,
        total_tokens: int | None = None,
        input_tokens: int | None = None,
        video_tokens: int | None = None,
        video_in_input: bool = True,
        output_tokens: int | None = None,
        inference_time_s: float | None = None,
        retry: bool = False,
        kind: str = "plan",
    ) -> bool:
        """Record one request, ignoring a repeated request id.

        A service-provided total is authoritative. When it is absent, input and
        output components are summed once. Set video_in_input=False when the
        provider reports video separately. Reasoning and cache are subdivisions.
        """
        if not isinstance(usage, Mapping):
            usage = getattr(usage, "usage", None) or getattr(usage, "model_usage", None) or usage
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump()
        elif not isinstance(usage, Mapping):
            usage = vars(usage) if hasattr(usage, "__dict__") else {}
        self.telemetry_available = True
        request_id = str(request_id or usage.get("request_id") or f"request-{len(self.requests) + 1}")
        if request_id in self._request_ids:
            return False

        def pick(*names: str, default: Any = None) -> Any:
            for name in names:
                if name in usage and usage[name] is not None:
                    return usage[name]
            return default

        total = self._number(total_tokens)
        if total is None:
            total = self._number(pick("total_tokens", "total_token_count", "total"))
        inp = self._number(input_tokens)
        if inp is None:
            inp = self._number(pick("input_tokens", "prompt_tokens", "input"))
        video = self._number(video_tokens)
        if video is None:
            video = self._number(pick("video_tokens", "video_input_tokens", "video"))
        out = self._number(output_tokens)
        if out is None:
            out = self._number(pick("output_tokens", "completion_tokens", "output"))
        # Missing components are not evidence of zero usage.
        if total is None and inp is not None and out is not None:
            total = inp + out
            if not video_in_input and video is not None:
                total += video
        duration = self._duration(inference_time_s)
        if duration is None:
            duration = self._duration(pick("inference_time_s", "latency_s", "duration_s"))
        item = AgentRequest(
            request_id=request_id,
            tokens=total,
            input_tokens=inp,
            video_tokens=video,
            output_tokens=out,
            inference_time_s=duration,
            retry=bool(retry),
            kind=str(kind),
        )
        self.requests.append(item)
        self._request_ids.add(request_id)
        if total is None:
            self.token_missing_requests += 1
        return True

    def mark_telemetry_known(self) -> None:
        """Record that request telemetry is available, even for an explicit zero-request run."""
        self.telemetry_available = True

    def record_correction(
        self,
        *,
        reason: str,
        step: int | None = None,
        plan_version: int,
        original: Any = None,
        replacement: Any = None,
    ) -> None:
        self.correction_count += 1
        self.correction_events.append(
            {
                "reason": reason,
                "step": step,
                "plan_version": plan_version,
                "original": original,
                "replacement": replacement,
            }
        )

    def record_feedback(self, *, step: int, reason: str) -> None:
        self.feedback_events.append({"step": int(step), "reason": str(reason)})

    @property
    def llm_calls(self) -> int | None:
        return len(self.requests) if self.telemetry_available else None

    @property
    def tokens_complete(self) -> bool:
        return self.telemetry_available and self.token_missing_requests == 0

    @property
    def total_tokens(self) -> int | None:
        if not self.tokens_complete:
            return None
        return sum(int(item.tokens or 0) for item in self.requests)

    @property
    def inference_time_s(self) -> float | None:
        durations = [item.inference_time_s for item in self.requests]
        if not durations:
            return 0.0 if self.telemetry_available else None
        if any(value is None for value in durations):
            return None
        return float(sum(durations))

    def as_dict(
        self,
        *,
        success: bool | None = None,
        score: float | None = None,
        include_plan_updates: bool = True,
    ) -> dict[str, Any]:
        result = {
            "requests": [asdict(request) for request in self.requests],
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
            "inference_time_s": self.inference_time_s,
            "token_usage_complete": self.tokens_complete,
            "token_missing_requests": self.token_missing_requests,
            "success": success,
            "score_0_100": score,
        }
        if include_plan_updates:
            result["feedback_events"] = list(self.feedback_events)
            result["correction_count"] = self.correction_count
            result["correction_events"] = list(self.correction_events)
        return result


def _valid_rows(rows: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if row.get("status") == "ok"]


def _mean_or_none(values: list[float]) -> float | None:
    return float(mean(values)) if values else None


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return float(values[0])
    return float(quantiles(values, n=100, method="inclusive")[int(p) - 1])


def aggregate_agent_metrics(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate Track 4–6 metrics with denominators for available observations."""
    scored = _valid_rows(rows)
    n = len(scored)
    successes = [row for row in scored if row.get("success") is True]
    s = len(successes)
    staged = [
        row
        for row in scored
        if row.get("track") in ("track5_functional", "track6_video_conditioned")
        and row.get("has_stage_scoring", bool(set(row.get("stage_points", {})) - {"completion"}))
    ]
    scores = [100.0 if row.get("success") else float(row["score_0_100"]) for row in staged]
    token_rows = [row for row in scored if row.get("total_tokens") is not None]
    known_tokens = [int(row["total_tokens"]) for row in token_rows]
    call_rows = [row for row in scored if row.get("llm_calls") is not None]
    call_values = [float(row["llm_calls"]) for row in call_rows]
    first_rows = [row for row in scored if row.get("first_pass_eligible")]
    first_successes = [row for row in first_rows if row.get("success") is True]
    successful_times = [
        float(row["task_completion_time_s"])
        for row in successes
        if row.get("task_completion_time_s") is not None
    ]
    inference_rows = [row for row in scored if row.get("llm_inference_time_s") is not None]

    result: dict[str, Any] = {
        "N": n,
        "S": s,
        "success_rate": None if n == 0 else 100.0 * s / n,
        "functional_progress_N": len(staged),
        "functional_failure_N":sum(row["success"] is False for row in staged),
        "functional_progress": _mean_or_none(scores),
        "failed_functional_progress": _mean_or_none(
            [
                float(row["score_0_100"])
                for row in staged
                if row.get("success") is False and row.get("score_0_100") is not None
            ]
        ),
        "total_tokens": _mean_or_none([float(value) for value in known_tokens])
        if len(token_rows) == n
        else None,
        "total_tokens_sum": sum(known_tokens) if n and len(token_rows) == n else None,
        "known_tokens_sum": sum(known_tokens) if known_tokens else None,
        "total_tokens_valid_N": len(token_rows),
        "total_tokens_coverage": None if n == 0 else len(token_rows) / n,
        "tokens_per_success": None if s == 0 or len(token_rows) != n else sum(known_tokens) / s,
        "llm_calls": _mean_or_none(call_values) if len(call_rows) == n else None,
        "llm_calls_sum": int(sum(call_values)) if n and len(call_rows) == n else None,
        "llm_calls_valid_N": len(call_rows),
        "llm_calls_coverage": len(call_rows) / n if n else None,
        "first_pass_success_rate": None
        if not first_rows
        else 100.0 * len(first_successes) / len(first_rows),
        "first_pass_S": len(first_successes),
        "first_pass_N": len(first_rows),
        "task_completion_time_p50_s": _percentile(successful_times, 50),
        "task_completion_time_p95_s": _percentile(successful_times, 95),
        "task_completion_time_success_N": len(successful_times),
        "llm_inference_time": _mean_or_none(
            [float(row["llm_inference_time_s"]) for row in inference_rows]
        )
        if len(inference_rows) == n
        else None,
        "llm_inference_time_sum_s": sum(float(row["llm_inference_time_s"]) for row in inference_rows)
        if n and len(inference_rows) == n
        else None,
        "llm_inference_time_valid_N": len(inference_rows),
        "llm_inference_time_coverage": None if n == 0 else len(inference_rows) / n,
        "incomplete_N": len(rows) - n,
    }
    if not rows or any(not row.get("tool_mode") for row in rows):
        corrections = [
            float(row["correction_count"])
            for row in scored
            if row.get("closed_loop")
            and not row.get("tool_mode")
            and row.get("correction_count") is not None
        ]
        result.update(
            correction_count=_mean_or_none(corrections),
            correction_count_p90=_percentile(corrections, 90),
            correction_valid_N=len(corrections),
        )
    if rows and all("model_turns" in row for row in rows):
        for key in ("model_turns", "tool_calls", "steps_taken", "end_to_end_time_s", "simulation_time_s"):
            result[key] = _mean_or_none([row[key] for row in scored])
        result["average_llm_latency_s"] = (
            result["llm_inference_time_sum_s"] / result["llm_calls_sum"]
            if result["llm_calls_sum"] and result["llm_inference_time_sum_s"] is not None else None
        )
    return result
