"""Online task evaluation for Tracks 4–6.

Adapted from JasonZhw/wuji-bench at c8a5d9c, runtime/evaluation.py.
Tasks register predicates after each reset. Only this manager owns episode progress.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

from .base import BaseManager

Signal = float | bool | None
Predicate = Callable[[Mapping[str, Signal]], bool]


@dataclass
class _Stage:
    condition: Predicate
    points: float
    final: bool
    passed: bool = False


class EvaluationManager(BaseManager):
    """Apply task-defined checks to finite scalar signals at simulation time."""

    def __init__(self) -> None:
        super().__init__()
        self.reset()

    def reset(self, env_ids=None, seed=None) -> None:
        super().reset(env_ids=env_ids, seed=seed)
        self.success_check: Predicate | None = None
        self.failure_checks: dict[str, Predicate] = {}
        self.stages: dict[str, _Stage] = {}
        self.metric_sources: dict[str, tuple[str, bool]] = {}
        self.metrics: dict[str, Signal] = {}
        self.missing_signals: set[str] = set()
        self.hold_s = 0.0
        self.hold_start_s: float | None = None
        self.completion_time_s: float | None = None
        self.failure_reason: str | None = None
        self.sampled = False

    def check(self, condition: Predicate, *, hold_s: float = 0.0) -> None:
        if self.success_check is not None:
            raise ValueError("Only one success check can be registered per episode")
        if not isfinite(hold_s) or hold_s < 0:
            raise ValueError("hold_s must be finite and nonnegative")
        self.success_check = condition
        self.hold_s = hold_s

    def fail(self, name: str, condition: Predicate) -> None:
        self.failure_checks[name] = condition

    def score(self, name: str, condition: Predicate, points: float, *, final: bool = False) -> None:
        """Award points once a stage is reached, or only on the last sample if final."""
        if not isfinite(points) or points < 0:
            raise ValueError("points must be finite and nonnegative")
        self.stages[name] = _Stage(condition, float(points), final)

    def metric(self, name: str, signal: str, *, peak: bool = False) -> None:
        self.metric_sources[name] = (signal, peak)

    @property
    def succeeded(self) -> bool:
        return self.completion_time_s is not None

    @property
    def done(self) -> bool:
        return self.succeeded or self.failure_reason is not None

    def _test(self, predicate: Predicate, signals: Mapping[str, Signal], *, required: bool) -> bool:
        try:
            return bool(predicate(signals))
        except KeyError as error:
            if required:
                self.missing_signals.add(str(error.args[0]))
            return False

    def step(self, signals: Mapping[str, Signal], *, time_s: float) -> None:
        if self.done or self.success_check is None:
            return
        if not isfinite(time_s) or time_s < 0:
            raise ValueError("time_s must be finite and nonnegative")
        self.sampled = True
        valid = {
            key: value.item() if isinstance(value, np.generic) else value
            for key, value in signals.items()
            if isinstance(value, (Real, np.bool_)) and isfinite(value)
        }
        for name, (key, peak) in self.metric_sources.items():
            value = valid.get(key)
            if peak:
                if value is None:
                    continue
                value = max(value, self.metrics.get(name, value))
            self.metrics[name] = value

        for stage in self.stages.values():
            if not stage.passed or stage.final:
                stage.passed = self._test(stage.condition, valid, required=False)
        for reason, predicate in self.failure_checks.items():
            if self._test(predicate, valid, required=True):
                self.failure_reason = reason
                return

        if not self._test(self.success_check, valid, required=True):
            self.hold_start_s = None
        elif not self.missing_signals:
            if self.hold_start_s is None:
                self.hold_start_s = time_s
            if time_s - self.hold_start_s + 1e-9 >= self.hold_s:
                self.completion_time_s = time_s

    def result(self, *, truncated: bool) -> dict | None:
        if self.success_check is None:
            return None
        points = {k: stage.points if stage.passed else 0.0 for k, stage in self.stages.items()}
        score = min(100.0, sum(points.values(), 0.0))
        if self.succeeded:
            points["completion"] = points.get("completion", 0.0) + 100.0 - score
            score = 100.0
        reason = self.failure_reason
        incomplete = reason is None and (not self.sampled or bool(self.missing_signals))
        if incomplete:
            reason = "missing_observation"
        elif truncated and not self.done:
            reason = "timeout"
        return {
            "status": "incomplete" if incomplete else "ok",
            "success": None if incomplete else self.succeeded,
            "score_0_100": None if incomplete else score,
            "stage_points": points,
            "metrics": dict(self.metrics),
            "completion_time_s": self.completion_time_s,
            "failure_reason": reason,
            "missing_signals": sorted(self.missing_signals),
        }
