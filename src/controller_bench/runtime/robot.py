"""Wuji-style arm/hand action layouts for Controller-bench S0 controllers."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.types import ActionCmd, FullSimState, Pose6D
from ..tasks.base import valid_pose
from .base import BaseManager


def _rotation(pose: Pose6D) -> Rotation:
    if not valid_pose(pose):
        raise ValueError("Invalid end-effector pose")
    return Rotation.from_quat(np.roll(pose.quat_wxyz, -1))


def _rot6d(pose: Pose6D) -> np.ndarray:
    # Wuji Bench uses the two leading columns, concatenated in column order.
    return _rotation(pose).as_matrix().T[:2].flatten()


def _decode_rotation(columns: np.ndarray) -> Rotation:
    def unit(vector: np.ndarray) -> np.ndarray:
        length = np.linalg.norm(vector)
        if not np.isfinite(length) or length < 1e-6:
            raise ValueError("Degenerate end-effector rot6d columns")
        return vector / length

    x = unit(columns[:3])
    y = unit(columns[3:] - x * (x @ columns[3:]))
    return Rotation.from_matrix(np.column_stack((x, y, np.cross(x, y))))


class IKTargetError(ValueError):
    """An end-effector target rejected by IK before the simulation advanced."""


class RobotManager(BaseManager):
    """Translate absolute/delta qpos and world-space EEF commands into actuator positions."""

    def reset(self, env_ids=None, seed=None) -> None:
        self.bind_env(self.runtime.env)

    def bind_env(self, env) -> None:
        self.env = env
        self.last_joint_targets: list[float] | None = None
        self._last_target: Pose6D | None = None
        self._previous: dict[str, np.ndarray] = {}
        sim = self.env.sim
        cfg = getattr(sim, "robot_config", None)
        self.joint_names = list(getattr(sim, "actuator_joint_names", ()))
        self.arm_names = list(getattr(cfg, "arm_joint_names", ()))
        self.floating_wrist = getattr(cfg, "floating_wrist", False)
        self.wrist_names = list(cfg.joint_names[:6]) if self.floating_wrist else []
        self.hand_names = list(cfg.hand_joint_names) if self.arm_names else [
            name for name in self.joint_names if name not in self.wrist_names
        ]
        self.arm = [self.joint_names.index(n) for n in self.arm_names]
        self.hand = [self.joint_names.index(n) for n in self.hand_names]

    def action_schema(self) -> dict[str, Any]:
        """JSON-safe per-mode names in wire order, also used by socket workers."""
        joints = {
            "shape": [len(self.joint_names)],
            "names": list(self.joint_names),
            "units": ["m" if n in self.wrist_names[:3] else "rad" for n in self.joint_names],
        }
        modes = {"absolute_qpos": joints, "delta_qpos": joints}
        if self.arm:
            names = ["x", "y", "z", *(f"rot6d_{i}" for i in range(6)), *self.hand_names]
            eef = {
                "shape": [len(names)],
                "names": names,
                "frame": "world",
                "units": ["m"] * 3 + ["unitless"] * 6 + ["rad"] * len(self.hand),
            }
            modes.update(absolute_eef_pose=eef, delta_eef_pose=eef)
        scene = getattr(self.env.sim, "scene_spec", None)
        layout = getattr(scene, "dual_base", None)
        return {
            **({"dual_base": layout.model_dump(mode="json")} if layout else {}),
            **({"wrist_joint_names": self.wrist_names.copy()} if self.wrist_names else {}),
            "arm_joint_names": list(self.arm_names),
            "hand_joint_names": list(self.hand_names),
            "modes": modes,
        }

    def proprio(self, state: FullSimState) -> dict[str, Any]:
        if not self.arm:
            return {}
        q = np.asarray(state.robot_qpos)
        values = {
            "arm_qpos": q[self.arm],
            "hand_qpos": q[self.hand],
            "arm_eef_pos": np.asarray(state.hand_pose.pos),
            "arm_eef_rot6d": _rot6d(state.hand_pose),
        }
        packet = {
            key: {"absolute": value.tolist(), "delta": (value - self._previous.get(key, value)).tolist()}
            for key, value in values.items()
        }
        self._previous = values
        return packet

    def _eef_target(
        self, action: ActionCmd, values: np.ndarray, current: Pose6D, delta: bool
    ) -> tuple[Pose6D, np.ndarray]:
        reference = self._last_target or current
        if action.wrist_pose_target is not None:
            if action.mode not in ("joint_position", "joint_delta") or len(values) != len(self.hand):
                raise ValueError("wrist_pose_target requires one joint command per hand actuator")
            wrist = action.wrist_pose_target
            rot = _rotation(wrist)
            xyz = np.asarray(wrist.pos)
            if delta:
                rot = rot * _rotation(reference)
            fingers = values
        else:
            if len(values) != 9 + len(self.hand):
                raise ValueError("Expected xyz, rot6d and one joint target per hand actuator")
            xyz, columns, fingers = values[:3], values[3:9], values[9:]
            # Wuji delta EEF adds rotation columns before orthogonalization.
            rot = _decode_rotation(columns + _rot6d(reference) if delta else columns)
        if delta:
            xyz = xyz + reference.pos
        return Pose6D.from_pos_quat_xyzw(xyz.tolist(), rot.as_quat().tolist()), fingers

    def apply_action(self, action: ActionCmd, state: FullSimState) -> FullSimState:
        return self.env.step(self.resolve_action(action, state))

    def resolve_action(self, action: ActionCmd, state: FullSimState) -> ActionCmd:
        """Resolve deltas and IK once, even if a target spans several samples."""
        values = np.asarray(action.joint_targets, dtype=np.float64)
        q = np.asarray(state.robot_qpos, dtype=np.float64)
        if action.mode == "torque" or not np.isfinite(values).all():
            raise ValueError("Expected finite joint or pose commands, no torque mode")
        if self.arm and len(q) != len(self.joint_names):
            raise ValueError("Measured joint state does not match actuator layout")
        delta = action.mode in ("delta_qpos", "joint_delta", "delta_eef_pose")
        target = None
        if action.mode in ("absolute_eef_pose", "delta_eef_pose") or action.wrist_pose_target is not None:
            if not self.arm:
                raise ValueError("End-effector commands require actuated arm joints")
            target, fingers = self._eef_target(action, values, state.hand_pose, delta)
            sim = self.env.sim
            assert sim is not None
            try:
                arm = sim.solve_arm_ik(target, state.robot_qpos)
            except ValueError as exc:
                raise IKTargetError(str(exc)) from exc
            if len(arm) != len(self.arm):
                raise ValueError("IK output does not match arm joint layout")
            positions = q.copy()
            positions[self.arm] = arm
            positions[self.hand] = fingers + q[self.hand] if delta else fingers
        else:
            if values.shape != q.shape:
                raise ValueError("Expected one finite joint target per actuated joint")
            positions = q + values if delta else values
        if not np.isfinite(positions).all():
            raise ValueError("Nonfinite joint position target")
        command = ActionCmd(joint_targets=positions.tolist(), metadata=action.metadata)
        self.last_joint_targets = list(command.joint_targets)
        # After switching to qpos, the next EEF delta starts from the measured pose.
        self._last_target = target
        return command
