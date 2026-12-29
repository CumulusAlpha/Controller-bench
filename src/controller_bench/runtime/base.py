"""Single-environment manager lifecycle, adapted from wuji-bench runtime/managers.py."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..core.types import EpisodeSpec, FullSimState

if TYPE_CHECKING:
    from .runtime import TaskRuntime


class BaseManager:
    """The serialized EpisodeSpec serves as the concrete task definition."""

    episode: EpisodeSpec
    runtime: TaskRuntime

    def configure(self, episode: EpisodeSpec) -> None:
        self.episode = episode

    def initialize(self, runtime: TaskRuntime) -> None:
        self.runtime = runtime

    def reset(self, env_ids=None, seed: int | None = None) -> None:
        """Clear per-episode state. Controller-bench runs one environment at a time."""

    def close(self) -> None:
        """Release resources in reverse initialization order."""


class CapabilityManager(BaseManager):
    """Optional per-task extension, e.g. a sensor bound after the scene is built."""

    capability_name: str

    def extract_signals(self, state: FullSimState) -> dict[str, float | bool]:
        """Publish additional evaluation signals. They are private to the benchmark."""
        return {}
