"""Read-only arm kinematics from UniSim world-frame site Jacobians."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from unisim import SimBackend

from .types import Pose6D, RobotConfig


def _solve_delta(
    position: np.ndarray,
    rotation: Rotation,
    axes: np.ndarray,
    points: np.ndarray,
    target: Pose6D,
    delta: np.ndarray,
) -> np.ndarray:
    """Fit a serial hinge chain by composing world rotations from root to palm."""
    xyz = np.asarray(target.pos, dtype=float)
    quat = np.asarray(target.quat_wxyz, dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("Expected a finite xyz end-effector position")
    if quat.shape != (4,) or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-8:
        raise ValueError("Invalid end-effector quaternion")
    relative = Rotation.from_quat(np.roll(quat, -1)) * rotation.inv()

    # Damped least squares on the measured screws. The prefix transform moves
    # each joint axis and pivot with its ancestors, without writing simulator state.
    axes_w, points_w = np.empty_like(axes), np.empty_like(points)
    for _ in range(64):
        r, t = np.eye(3), np.zeros(3)
        for i, step in enumerate(Rotation.from_rotvec(axes * delta[:, None]).as_matrix()):
            axes_w[i] = r @ axes[i]
            points_w[i] = r @ points[i] + t
            r = r @ step
            t = points_w[i] - r @ points[i]
        pos = r @ position + t
        error = np.concatenate((xyz - pos, (relative * Rotation.from_matrix(r).inv()).as_rotvec()))
        if np.linalg.norm(error) < 1e-6:
            return delta
        jac = np.column_stack((np.cross(axes_w, pos - points_w), axes_w)).T
        update = jac.T @ np.linalg.solve(jac @ jac.T + 1e-8 * np.eye(6), error)
        delta += update / max(1.0, np.linalg.norm(update) / 0.35)
    raise ValueError("End-effector IK did not converge")


class ArmKinematics:
    """Serial arm geometry and joint ordering for a composed UniSim scene."""

    def __init__(self, backend: SimBackend, mjcf: Path, robot: RobotConfig):
        root = ET.parse(mjcf).find(f"worldbody/body[@name='{robot.base_body}']")
        if root is None:
            raise ValueError("Missing robot base")
        bodies = list(root.iter("body"))
        names = [body.attrib["name"] for body in bodies]
        self.body_names = names
        self.eef = names.index(robot.eef_body)
        # XML tree order is proximal to distal, independent of actuator/config order.
        owners = [(joint.attrib["name"], body) for body in bodies for joint in body.findall("joint")]
        joints = [name for name, _ in owners]
        self.arm = np.array([joints.index(name) for name in robot.arm_joint_names])
        self.order = np.argsort(self.arm)
        subtrees = [set(parent.iter("body")) for _, parent in owners]
        self.ancestors = np.array([[body in tree for tree in subtrees] for body in bodies])
        if set(np.flatnonzero(self.ancestors[self.eef])) != set(self.arm):
            raise ValueError("Configured arm joints are not the end-effector chain")
        self.qpos = backend.get_joint_state_qpos_indices(robot.arm_joint_names)
        self.qvel = backend.get_joint_state_qvel_indices(joints)
        dofs = backend.get_joint_dof_indices(joints)
        # Each joint needs one Jacobian column, even when several fingers share it.
        self.branches = []
        pending = np.ones(len(joints), dtype=bool)
        for i in [self.eef] + [k for k, b in enumerate(bodies) if b.find(".//body") is None]:
            cols = np.flatnonzero(self.ancestors[i] & pending)
            if cols.size:
                site = backend.get_site_ids(["cbench_ik_" + names[i]])[0]
                self.branches.append((i, site, cols, dofs[cols]))
                pending[cols] = False
        self.body_ids = backend.get_body_ids(names)
        self.compensate = robot.eef_bias_compensation
        # Body gravcomp in the arm MJCF may already cancel gravity on some links.
        self.gravity_scale = np.array([1.0 - float(b.get("gravcomp", 0)) for b in bodies])

    def reset(self, backend: SimBackend) -> None:
        """Read the committed per-environment parameters after randomization."""
        if self.compensate:
            ids = self.body_ids
            self.mass = backend.get_reset_term_default("body_mass")[0, ids]
            self.com = backend.get_reset_term_default("body_ipos")[0, ids]
            self.gravity = backend.get_reset_term_default("gravity")[0]
            self.moments = backend.get_reset_term_default("body_inertia")[0, ids]
            iquat = backend.get_reset_term_default("body_iquat")[0, ids]
            self.inertial = Rotation.from_quat(np.roll(iquat, -1, axis=1))

    def solve(
        self,
        backend: SimBackend,
        target: Pose6D,
        seed: np.ndarray,
        pos: np.ndarray,
        quat: np.ndarray,
        actuator_indices: list[int],
    ) -> np.ndarray:
        rot = Rotation.from_quat(np.roll(quat, -1, axis=1))
        axes = np.zeros((len(self.qvel), 3))
        linear = np.zeros_like(axes)
        origins = np.zeros_like(axes)
        for i, site, cols, dofs in self.branches:
            jp, jr = backend.get_site_jacobian_w(site, dofs)
            axes[cols] = jr[0].T
            linear[cols] = jp[0].T
            origins[cols] = pos[i]
        # Jp = axis x (site - pivot). Any point along the axis is equivalent.
        points = origins + np.cross(axes, linear)
        if not np.allclose(np.linalg.norm(axes, axis=1), 1, atol=1e-5):
            raise ValueError("Expected revolute robot joints")
        chain = self.arm[self.order]
        state = backend.get_state_views(("qpos", "qvel"))
        measured = state["qpos"][0].cpu().numpy()[self.qpos].astype(float)
        measured[self.order] += _solve_delta(
            pos[self.eef],
            rot[self.eef],
            axes[chain],
            points[chain],
            target,
            (seed - measured)[self.order],
        )
        if self.compensate:
            kp = backend.get_reset_term_default("kp")[0, actuator_indices]
            if not np.isfinite(kp).all() or np.any(kp <= 0):
                raise ValueError("EEF bias compensation requires positive position gains")
            speed = state["qvel"][0].cpu().numpy()[self.qvel]
            measured += self._bias_force(pos, rot, axes, points, speed) / kp
        return measured

    def _bias_force(self, pos, rot, axes, points, speed) -> np.ndarray:
        """Project link inertial and gravity loads at zero joint acceleration onto the arm."""
        com = pos + rot.apply(self.com)
        jr = self.ancestors[:, :, None] * axes
        jp = np.cross(jr, com[:, None, :] - points)
        w, v = jr * speed[None, :, None], jp * speed[None, :, None]
        # Each joint carries the rotations and translations of its descendants.
        upstream = np.cumsum(w, axis=1) - w
        alpha = np.cross(upstream, w).sum(axis=1)
        acc = np.cross(2 * upstream + w, v).sum(axis=1)
        force = self.mass[:, None] * (acc - self.gravity_scale[:, None] * self.gravity)
        principal = rot * self.inertial
        omega = principal.inv().apply(w.sum(axis=1))
        torque = principal.apply(
            self.moments * principal.inv().apply(alpha) + np.cross(omega, self.moments * omega)
        )
        return (jp[:, self.arm] * force[:, None] + jr[:, self.arm] * torque[:, None]).sum(axis=(0, 2))
