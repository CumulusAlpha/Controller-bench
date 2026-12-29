"""Motrix CPU inverse kinematics, isolated from the live benchmark state."""

from __future__ import annotations

from typing import Any

import numpy as np

from .types import Pose6D


class MotrixArmIK:
    """Convert a world-space palm pose to position targets for a serial arm."""

    def __init__(self, model: Any, end_link: str, joint_names: list[str]) -> None:
        import motrixsim
        from motrixsim import ik

        self.model = model
        self.chain = ik.IkChain(model, end_link)
        self.data = motrixsim.SceneData(model)
        self.solver = ik.DlsSolver(tolerance=1e-5)
        # Chain order can differ from both actuator and config order.
        chain_names = [
            joint.name for i in range(self.chain.num_links) for joint in self.chain.get_link(i).joints()
        ]
        if self.chain.num_dof_pos != len(joint_names) or sorted(chain_names) != sorted(joint_names):
            raise ValueError("Configured arm joints are not the end-effector chain")
        self.indices = [model.get_joint(name).dof_pos_index for name in joint_names]
        self.to_config = [chain_names.index(name) for name in joint_names]

    def bias_force(self, data: Any) -> np.ndarray:
        """Read the stepped environment's generalized bias in configured arm order."""
        return self.chain.get_bias_force(data)[0][self.to_config]

    def solve(self, target: Pose6D, seed: np.ndarray) -> np.ndarray:
        quat = np.asarray(target.quat_wxyz, dtype=np.float64)
        xyz = np.asarray(target.pos, dtype=np.float64)
        if (
            quat.shape != (4,)
            or xyz.shape != (3,)
            or not np.isfinite(quat).all()
            or not np.isfinite(xyz).all()
        ):
            raise ValueError("Expected a finite xyz and wxyz end-effector pose")
        norm = np.linalg.norm(quat)
        if not np.isfinite(norm) or norm < 1e-8:
            raise ValueError("Invalid end-effector quaternion")
        # Motrix accepts XYZW. Controller-bench uses WXYZ in Pose6D.
        pose = np.concatenate((xyz, np.roll(quat / norm, -1))).astype(np.float32)
        qpos = self.data.dof_pos.copy()
        qpos[self.indices] = seed
        self.data.set_dof_pos(qpos, self.model)
        self.model.forward_kinematic(self.data)
        result = self.solver.solve(self.chain, self.data, pose)
        if not np.isfinite(result).all() or result[1] > 1e-4:
            raise ValueError(f"End-effector IK did not converge (residual={result[1]:.6g})")
        return result[2:][self.to_config]
