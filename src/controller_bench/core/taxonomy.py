"""Three-axis S0 controller taxonomy and cross-cutting generalization splits."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class TrackId(str, Enum):
    TRACK1_ATOMIC = "track1_atomic"
    TRACK2_COMPOSITIONAL = "track2_compositional"
    TRACK3_INTERACTIVE_ROBUSTNESS = "track3_interactive_robustness"
    TRACK4_LANGUAGE_ATOMIC = "track4_language_atomic"
    TRACK5_FUNCTIONAL = "track5_functional"
    TRACK6_VIDEO_CONDITIONED = "track6_video_conditioned"


class GoalType(str, Enum):
    """Axis 1: Goal specification consumed by an S0 controller."""

    OBJECT_CENTRIC = "object_centric"
    HAND_OBJECT = "hand_object"
    HAND_CENTRIC = "hand_centric"


class ObsModality(str, Enum):
    """Axis 2: Observation modality permitted for an S0 controller."""

    PROPRIO_ONLY = "proprio_only"
    STATE = "state"
    VISION_RGBD = "vision_rgbd"
    TACTILE = "tactile"
    VISUO_TACTILE = "visuo_tactile"


class GeneralistLevel(str, Enum):
    """Axis 3: Generalization scope declared by an S0 controller."""

    SINGLE_TASK = "single_task"
    MULTI_OBJECT = "multi_object"
    MULTI_SKILL = "multi_skill"
    GENERALIST = "generalist"


class SplitTag(str, Enum):
    """Cross-cutting generalization slice shared across all 6 tracks."""

    ID = "id"
    UNSEEN_OBJECT = "unseen_object"
    UNSEEN_GRASP = "unseen_grasp"
    UNSEEN_GOAL = "unseen_goal"
    UNSEEN_COMPOSITION = "unseen_composition"
    PHYSICS_SHIFT = "physics_shift"


class ControllerManifest(BaseModel):
    """Mandatory declaration submitted by every S0 controller for fair leaderboard grouping."""

    name: str
    version: str = "0.1.0"
    goal_type: GoalType = GoalType.OBJECT_CENTRIC
    obs_modality: ObsModality = ObsModality.STATE
    generalist_level: GeneralistLevel = GeneralistLevel.GENERALIST
    robot_id: str = "wuji2"
    control_dt: float = Field(default=0.02, gt=0, allow_inf_nan=False)
    requires_privileged_object_pose: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def leaderboard_bucket(self) -> str:
        return f"{self.obs_modality.value} | {self.goal_type.value} | {self.generalist_level.value}"
