"""Reserved Part-II high-level Agent interfaces for Tracks 4, 5, and 6 (including OracleAgent)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Literal

from ..core.types import EpisodeSpec, FullSimState, GoalSpec, PromptContext
from ..metrics.agent_s0 import AgentMetricsTracker


@dataclass(frozen=True)
class PlanUpdate:
    """An explicitly classified replacement of the remaining plan at a feedback window."""

    goals: list[GoalSpec]
    kind: Literal["correction", "continuation"] = "correction"


class FirstPassLimit(RuntimeError):
    """An instrumented agent attempted a forbidden second request or repair."""


class BaseAgent(ABC):
    """High-level LLM / VLM / Video-conditioned Agent controlling a frozen S0 skill API.

    Agents that call a model should call :meth:`record_request` once for every
    actual request or wrap each transport attempt in model_request(). Without
    telemetry, usage and request latency remain unknown.
    """

    supports_closed_loop = True
    single_pass = False
    request_limit_exceeded = False

    @property
    def metrics(self) -> AgentMetricsTracker:
        tracker = getattr(self, "_agent_metrics", None)
        if tracker is None:
            tracker = AgentMetricsTracker()
            self._agent_metrics = tracker
        return tracker

    def reset_metrics(self) -> None:
        self.metrics.reset()
        self.request_limit_exceeded = False

    @contextmanager
    def model_request(self, *, kind: str = "plan", retry: bool = False) -> Iterator[dict[str, Any]]:
        """Time one transport attempt, including errors. Set log["usage"] to the response usage."""
        if self.single_pass and (self.metrics.requests or retry or kind != "plan"):
            self.request_limit_exceeded = True
            raise FirstPassLimit("Single-pass permits one initial request")
        log: dict[str, Any] = {}
        start = perf_counter()
        try:
            yield log
        finally:
            self.record_request(**log, kind=kind, retry=retry, inference_time_s=perf_counter() - start)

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
        added = self.metrics.record_request(
            usage,
            request_id=request_id,
            total_tokens=total_tokens,
            input_tokens=input_tokens,
            video_tokens=video_tokens,
            video_in_input=video_in_input,
            output_tokens=output_tokens,
            inference_time_s=inference_time_s,
            retry=retry,
            kind=kind,
        )

        if self.single_pass and added and (len(self.metrics.requests) > 1 or retry or kind != "plan"):
            self.request_limit_exceeded = True
            raise FirstPassLimit("Single-pass permits one initial request")
        return added

    def record_feedback(self, *, step: int, reason: str) -> None:
        self.metrics.record_feedback(step=step, reason=reason)

    @abstractmethod
    def plan_goals(
        self,
        prompt: PromptContext,
        initial_state: FullSimState,
        available_skills: list[str],
    ) -> list[GoalSpec]:
        """Translate language instruction (T4/T5) or human video (T6) into S0 GoalSpecs."""

    def replan(
        self,
        prompt: PromptContext,
        state: FullSimState,
        feedback: dict[str, Any],
    ) -> list[GoalSpec] | PlanUpdate | None:
        """Optional closed-loop replanning hook when an S0 step fails or stalls."""
        return None


class OracleAgent(BaseAgent):
    """Ground-truth Oracle Agent used in Track 4 to measure the Oracle-LLM Gap."""

    supports_closed_loop = False
    is_oracle = True

    def __init__(self, episode: EpisodeSpec) -> None:
        self._episode = episode

    def plan_goals(
        self,
        prompt: PromptContext,
        initial_state: FullSimState,
        available_skills: list[str],
    ) -> list[GoalSpec]:
        return list(self._episode.goals)
