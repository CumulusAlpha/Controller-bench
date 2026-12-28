"""Strict taxonomy-enforced observation filtering to prevent privileged information leakage."""

from __future__ import annotations

from ..core.taxonomy import ControllerManifest, ObsModality
from ..core.types import FullSimState, GoalSpec, ObsPacket
from .goal_formatter import format_goal_for_manifest


def filter_observation_for_manifest(
    *,
    episode_id: str,
    active_goal_index: int,
    state: FullSimState,
    goal: GoalSpec,
    manifest: ControllerManifest,
) -> ObsPacket:
    """Project privileged `FullSimState` into an `ObsPacket` honoring `manifest.obs_modality`.

    Anti-leakage guarantees:
      - PROPRIO_ONLY: robot joint pos/vel + hand pose + fingertips ONLY (no object pose, no tactile, no vision).
      - STATE: proprio + privileged object 6D pose & velocities (no vision).
      - VISION_RGBD: proprio + camera frames ONLY (NO privileged object pose!).
      - TACTILE: proprio + tactile contact forces ONLY (NO privileged object pose!).
      - VISUO_TACTILE: proprio + camera frames + tactile contact forces (NO privileged object pose!).
    """
    proprio = {
        "robot_qpos": list(state.robot_qpos),
        "robot_qvel": list(state.robot_qvel),
        "hand_pose": state.hand_pose.model_dump(mode="json"),
        "fingertip_poses": {k: v.model_dump(mode="json") for k, v in state.fingertip_poses.items()},
    }

    object_state = None
    tactile = None
    vision = None

    mod = manifest.obs_modality
    if mod == ObsModality.STATE:
        object_state = {
            "object_poses": {k: v.model_dump(mode="json") for k, v in state.object_poses.items()},
            "object_linvels": {k: list(v) for k, v in state.object_linvels.items()},
            "object_angvels": {k: list(v) for k, v in state.object_angvels.items()},
        }
    elif mod == ObsModality.TACTILE:
        tactile = {"finger_forces": dict(state.tactile_forces)}
    elif mod == ObsModality.VISION_RGBD:
        vision = {"cameras": dict(state.camera_frames)}
    elif mod == ObsModality.VISUO_TACTILE:
        vision = {"cameras": dict(state.camera_frames)}
        tactile = {"finger_forces": dict(state.tactile_forces)}
    elif mod == ObsModality.PROPRIO_ONLY:
        pass

    formatted_goal = format_goal_for_manifest(goal, manifest)
    return ObsPacket(
        episode_id=episode_id,
        step_index=state.step_index,
        sim_time_s=state.sim_time_s,
        active_goal_index=active_goal_index,
        proprio=proprio,
        object_state=object_state,
        tactile=tactile,
        vision=vision,
        goal=formatted_goal,
    )
