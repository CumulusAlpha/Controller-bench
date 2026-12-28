"""Reserved Part-II high-level Agent interfaces for Tracks 4, 5, and 6 (including OracleAgent)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..core.types import EpisodeSpec, FullSimState, GoalSpec, PromptContext


class BaseAgent(ABC):
    """High-level LLM / VLM / Video-conditioned Agent controlling a frozen S0 skill API."""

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
    ) -> list[GoalSpec] | None:
        """Optional closed-loop replanning hook when an S0 step fails or stalls."""
        return None


class OracleAgent(BaseAgent):
    """Ground-truth Oracle Agent used in Track 4 to measure the Oracle-LLM Gap."""

    def __init__(self, episode: EpisodeSpec) -> None:
        self._episode = episode

    def plan_goals(
        self,
        prompt: PromptContext,
        initial_state: FullSimState,
        available_skills: list[str],
    ) -> list[GoalSpec]:
        return list(self._episode.goals)
