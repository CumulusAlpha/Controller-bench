"""Public, provider-independent contract for one conversation per episode."""

from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

from ..core.types import PromptContext
from .agent_api import BaseAgent


@dataclass(frozen=True)
class ToolOptions:
    mode: Literal["ik", "s0"]
    observation: Literal["proprio", "state", "vision"] = "proprio"
    max_turns: int = 32
    max_tools_per_turn: int = 8
    max_tool_steps: int = 100

    def __post_init__(self):
        if self.mode not in ("ik", "s0") or self.observation not in (
            "proprio",
            "state",
            "vision",
        ):
            raise ValueError("Unknown tool mode or observation")
        for value in (self.max_turns, self.max_tools_per_turn, self.max_tool_steps):
            if type(value) is not int or value < 1:
                raise ValueError("Tool budgets must be positive integers")


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


class ToolAgent(BaseAgent):
    """One next_turn return = one model response, possibly many ordered tool calls.

    Use model_request() for every actual transport attempt, including retries.
    Scripted adapters without request telemetry still have observable decision turns.
    """

    @abstractmethod
    def begin_episode(
        self, prompt: PromptContext, tools: list[dict], context: dict[str, Any]
    ) -> None:
        """Reset history and install public instructions. Do not issue requests here."""

    @abstractmethod
    def next_turn(self, results: list[dict]) -> list[ToolCall]:
        """Receive the last batch's public results ([] on first turn), then decide."""

    def plan_goals(self, *args, **kwargs):
        raise TypeError("ToolAgent requires ToolOptions or --tool-mode ik|s0")
