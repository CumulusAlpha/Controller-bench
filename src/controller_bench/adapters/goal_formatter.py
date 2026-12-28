"""Project a canonical GoalSpec to the controller declared GoalType."""

from __future__ import annotations

from typing import Any

from ..core.taxonomy import ControllerManifest, GoalType
from ..core.types import GoalSpec


def format_goal_for_manifest(goal: GoalSpec, manifest: ControllerManifest) -> dict[str, Any]:
    """Strip goal fields that do not belong to `manifest.goal_type`."""
    base: dict[str, Any] = {
        "goal_id": goal.goal_id,
        "skill": goal.skill,
        "goal_type": manifest.goal_type.value,
        "target_object_id": goal.target_object_id,
    }
    if manifest.goal_type == GoalType.OBJECT_CENTRIC:
        base["target_object_pose"] = (
            goal.target_object_pose.model_dump(mode="json") if goal.target_object_pose else None
        )
    elif manifest.goal_type == GoalType.HAND_CENTRIC:
        base["target_hand_pose"] = (
            goal.target_hand_pose.model_dump(mode="json") if goal.target_hand_pose else None
        )
        base["target_robot_qpos"] = list(goal.target_robot_qpos) if goal.target_robot_qpos else None
        base["target_contact_fingers"] = list(goal.target_contact_fingers)
    elif manifest.goal_type == GoalType.HAND_OBJECT:
        base["target_object_pose"] = (
            goal.target_object_pose.model_dump(mode="json") if goal.target_object_pose else None
        )
        base["target_hand_pose"] = (
            goal.target_hand_pose.model_dump(mode="json") if goal.target_hand_pose else None
        )
        base["target_robot_qpos"] = list(goal.target_robot_qpos) if goal.target_robot_qpos else None
        base["target_contact_fingers"] = list(goal.target_contact_fingers)
    return base
