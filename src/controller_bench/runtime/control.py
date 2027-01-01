"""Run a policy on its own clock while keeping the task sampling grid fixed."""

from __future__ import annotations

import math
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable

from ..adapters import S0Controller
from ..core.taxonomy import ObsModality
from ..core.types import EpisodeSpec, FullSimState, ObsPacket
from .robot import RobotManager


def _poses(source, names):
    view = source.pose_view()
    return {
        name: {
            "pos": view.pos_w[0, i].tolist(),
            "quat_wxyz": view.quat_w[0, i].tolist(),
        }
        for i, name in enumerate(names)
    }


class ControlScheduler:
    """One instance per episode. One advance() per evaluation/feedback interval."""

    def __init__(self, robot: RobotManager, controller: S0Controller):
        self.robot = robot
        self.env = robot.env
        self.controller = controller
        self.dt = controller.manifest.control_dt
        self.period = self.dt / self.env.sim_dt
        if not math.isfinite(self.period) or self.period < 1 - 1e-10:
            raise ValueError(
                "Controller period must be finite and at least one physics tick"
            )
        self.calls = self.ticks = self.next_tick = self.last_tick = 0
        self.inference_s = 0.0
        self.modes = set()
        self.frames = []
        self.command = None
        self.skill_done = False
        self.max_jitter_s = 0.0

    def reset(self, episode: EpisodeSpec, skill: str, num_goals: int | None = None):
        manifest = self.controller.manifest
        sim = self.env.sim
        cfg = getattr(sim, "robot_config", None)
        action_schema = self.robot.action_schema()
        joints = action_schema["modes"]["absolute_qpos"]
        schema = {
            "version": 1,
            "joint_names": joints["names"],
            "joint_units": joints["units"],
            "frame": "world",
            "length_unit": "m",
            "quaternion_order": "wxyz",
            "hand_body": getattr(cfg, "eef_body", None),
            "fingertip_bodies": dict(getattr(cfg, "fingertip_bodies", {})),
            "obs_modality": manifest.obs_modality.value,
            "goal_type": manifest.goal_type.value,
        }
        if getattr(cfg, "base_body", None) and hasattr(sim, "backend"):
            base = cfg.base_body
            schema["base_pose"] = _poses(sim.backend.bind_body_pose([base]), [base])[
                base
            ]
        # Only robot descendants are eligible for extra proprioceptive frames.
        requested = manifest.metadata.get("robot_frames", [])
        if not isinstance(requested, list) or not all(
            isinstance(n, str) for n in requested
        ):
            raise ValueError("robot_frames must be a list of robot body names")
        if requested:
            tree = ET.parse(sim.mjcf_path)
            root = next(
                (b for b in tree.iter("body") if b.get("name") == cfg.base_body), None
            )
            names = (
                {b.get("name") for b in root.iter("body")}
                if root is not None
                else set()
            )
            if not set(requested) <= names or len(set(requested)) != len(requested):
                raise ValueError("Unknown or duplicate robot frame")
            self.frames = list(requested)
            self.source = sim.backend.bind_body_pose(self.frames)
        schema["robot_frames"] = list(self.frames)
        if manifest.obs_modality == ObsModality.STATE:
            # No initial poses, task metadata, hidden targets or checker parameters.
            schema["object_geometry"] = {
                o.name: {
                    "category": o.category,
                    "shape": "compound" if o.parts else o.geometry_type,
                    "size": [] if o.parts else list(o.size),
                    "parts": [
                        {
                            "shape": p.shape,
                            "size": p.size,
                            "pose": p.pose.model_dump(mode="json"),
                        }
                        for p in o.parts
                        if p.contype or p.conaffinity
                    ],
                }
                for o in episode.scene.objects
            }
        self.controller.reset(
            {
                "episode_id": episode.episode_id,
                "track": episode.track.value,
                "skill": skill,
                "split": episode.split.value,
                "robot_id": episode.scene.robot_id,
                "hand_mode": episode.scene.hand_mode,
                **({"num_goals": num_goals} if num_goals is not None else {}),
                "control_dt": self.dt,
                "physics_dt": self.env.sim_dt,
                "evaluation_dt": self.env.sim_dt * self.env.substeps,
                "observation_schema": schema,
                "action_schema": action_schema,
            }
        )

    def advance(
        self, state: FullSimState, observe: Callable[[FullSimState], ObsPacket]
    ) -> FullSimState:
        end = self.ticks + self.env.substeps
        self.skill_done = False
        while self.ticks < end:
            if self.ticks == self.next_tick:
                obs = observe(state)
                obs.step_index = self.calls
                if self.frames:
                    obs.proprio["robot_frames"] = _poses(self.source, self.frames)
                start = time.perf_counter()
                action = self.controller.act(obs)
                self.inference_s += time.perf_counter() - start
                self.command = self.robot.resolve_action(action, state)
                self.modes.add(
                    action.mode
                    if action.wrist_pose_target is None
                    else f"{action.mode}+wrist"
                )
                self.skill_done |= action.metadata.get("skill_done") is True
                self.max_jitter_s = max(
                    self.max_jitter_s,
                    abs(self.ticks * self.env.sim_dt - self.calls * self.dt),
                )
                self.last_tick = self.ticks
                self.calls += 1
                # Round absolute deadlines, never round each interval independently.
                self.next_tick = round(self.calls * self.period)
            count = min(end, self.next_tick) - self.ticks
            if count == self.env.substeps:
                state = self.env.step(self.command)
            else:
                state = self.env.sim.step(self.command.joint_targets, substeps=count)
            self.ticks += count
        return state

    def report(self):
        return {
            "physics_hz": 1 / self.env.sim_dt,
            "evaluation_hz": 1 / (self.env.sim_dt * self.env.substeps),
            "control_hz": 1 / self.dt,
            "measured_control_hz": (
                (self.calls - 1) / (self.last_tick * self.env.sim_dt)
                if self.calls > 1
                else None
            ),
            "policy_calls": self.calls,
            "policy_inference_s": self.inference_s,
            "max_deadline_error_s": self.max_jitter_s,
            "active_time_s": self.ticks * self.env.sim_dt,
        }
