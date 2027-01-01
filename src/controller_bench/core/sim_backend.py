"""UniLab[Motrix] simulation wrapper built on `unisim.create_backend`."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import unisim
from scipy.spatial.transform import Rotation
from unisim.dr.types import TensorResetRandomizationPayload
from unisim.scene import SceneCfg

from .arm_ik import ArmKinematics
from .scene import compose_scene_mjcf
from .types import FullSimState, Pose6D, RobotConfig, SceneSpec


class UniLabSimWrapper:
    """Thin, contract-driven wrapper over `unisim.SimBackend` (default: `motrix`).

    Switchable to `motrix_gpu` (`mtxwarp`), `mujoco`, or `mjwarp` via `backend_type`.
    """

    def __init__(
        self,
        scene_spec: SceneSpec,
        *,
        backend_type: str = "motrix",
        num_envs: int = 1,
        sim_dt: float = 0.002,
        substeps: int = 10,
        gravity: list[float] | None = None,
        robot_config: RobotConfig | None = None,
    ) -> None:
        self.scene_spec = scene_spec
        self.backend_type = backend_type
        self.num_envs = num_envs
        self.sim_dt = sim_dt
        self.substeps = substeps
        self.control_dt = sim_dt * substeps

        self._tmpdir = tempfile.TemporaryDirectory(prefix="cbench_unilab_")
        mjcf_path = Path(self._tmpdir.name) / "scene.xml"
        self.mjcf_path, self.robot_config = compose_scene_mjcf(
            scene_spec,
            mjcf_path,
            sim_dt=sim_dt,
            gravity=gravity,
            robot_config=robot_config,
        )

        self.backend = unisim.create_backend(
            backend_type,
            SceneCfg(model_file=str(self.mjcf_path)),
            num_envs=num_envs,
            sim_dt=sim_dt,
            base_name=self.robot_config.base_body,
        )

        self.actuator_joint_names = list(self.backend.get_actuator_joint_names())
        self.num_actuators = int(self.backend.num_actuators)
        if self.robot_config.bimanual and self.actuator_joint_names != self.robot_config.joint_names:
            raise ValueError("Dual arm actuator order must match the left and right chain configurations")
        self.ctrl_low, self.ctrl_high = self._resolve_ctrl_limits()
        self._arm_ik: ArmKinematics | None = None
        self._reset_complete = False
        self._arm_indices: list[int] = []
        if self.robot_config.arm_joint_names:
            joints = self.robot_config.arm_joint_names + self.robot_config.hand_joint_names
            if (
                len(set(joints)) != len(joints)
                or len(joints) != self.robot_config.num_actuated_joints
                or sorted(joints) != sorted(self.actuator_joint_names)
            ):
                raise ValueError("Arm and hand joint partitions must cover every actuator exactly once")
            self._arm_indices = [
                self.actuator_joint_names.index(name) for name in self.robot_config.arm_joint_names
            ]

        # Bind body poses for robot palm, fingertips, and manipulated objects
        self.object_names = [o.name for o in scene_spec.objects]
        self.eef_body = self.robot_config.eef_body or self.robot_config.base_body
        if self._arm_indices and backend_type == "motrix":
            self._arm_ik = ArmKinematics(self.backend, self.mjcf_path, self.robot_config)
        self.tracked_body_names = list(self._arm_ik.body_names) if self._arm_ik else [self.eef_body]
        for tip_body in self.robot_config.fingertip_bodies.values():
            if self._has_body(tip_body) and tip_body not in self.tracked_body_names:
                self.tracked_body_names.append(tip_body)
        for obj_name in self.object_names:
            if self._has_body(obj_name) and obj_name not in self.tracked_body_names:
                self.tracked_body_names.append(obj_name)

        self._body_pose_source = self.backend.bind_body_pose(self.tracked_body_names)
        self._body_name_to_idx = {n: i for i, n in enumerate(self.tracked_body_names)}

        self._robot_qpos_idx = self._resolve_robot_qpos_indices()
        self._robot_qvel_idx = self._resolve_robot_qvel_indices()
        self._object_free_slices = self._resolve_object_free_slices()
        self.before_substep: list[Callable[[], None]] = []
        self._hinges = {
            obj.name: (
                int(self.backend.get_joint_state_qvel_indices([f"{obj.name}_hinge"])[0]),
                np.asarray(obj.hinge.axis),
            )
            for obj in scene_spec.objects if obj.hinge
        }
        self._hinge_positions = {
            obj.name: int(self.backend.get_joint_state_qpos_indices([f"{obj.name}_hinge"])[0])
            for obj in scene_spec.objects if obj.hinge
        }
        self._slides = {
            obj.name: int(self.backend.get_joint_state_qvel_indices([f"{obj.name}_slide"])[0])
            for obj in scene_spec.objects if obj.vertical_slide
        }
        self._advances = {
            obj.name: int(self.backend.get_joint_state_qvel_indices([f"{obj.name}_advance"])[0])
            for obj in scene_spec.objects if obj.hinge and obj.hinge.lead_m_per_turn
        }

        self._default_qpos = np.asarray(self.backend.get_default_qpos(), dtype=np.float32)
        self._default_qvel = np.asarray(self.backend.get_init_qvel(), dtype=np.float32)
        self._gain_scale = np.ones(self.num_actuators, dtype=np.float32)
        self._physics_ticks = 0

    def solve_arm_ik(self, target: Pose6D, robot_qpos: list[float]) -> list[float]:
        """Return arm-only values in configured joint order, without stepping the scene."""
        if not self._arm_indices:
            raise ValueError("No arm configured for end-effector control")
        if self._arm_ik is None:
            raise NotImplementedError("End-effector IK requires the Motrix CPU backend")
        if len(robot_qpos) != self.num_actuators or not np.isfinite(robot_qpos).all():
            raise ValueError("Expected a finite full actuator vector as the IK seed")
        if not self._reset_complete:
            raise RuntimeError("Reset the simulation before requesting IK")
        indices = self._arm_indices
        pose = self._body_pose_source.pose_view()
        n = len(self._arm_ik.body_names)
        solution = self._arm_ik.solve(
            self.backend, target, np.asarray(robot_qpos)[indices],
            pose.pos_w[0, :n].cpu().numpy(), pose.quat_w[0, :n].cpu().numpy(), indices,
        )
        if not np.isfinite(solution).all():
            raise ValueError("Nonfinite arm setpoint")
        if np.any(solution < self.ctrl_low[indices]) or np.any(solution > self.ctrl_high[indices]):
            raise ValueError("End-effector IK solution exceeds arm position limits")
        return solution.tolist()

    def _has_body(self, name: str) -> bool:
        try:
            self.backend.get_body_id(name)
            return True
        except Exception:
            return False

    def _resolve_ctrl_limits(self) -> tuple[np.ndarray, np.ndarray]:
        try:
            cr = np.asarray(self.backend.get_actuator_ctrl_range(), dtype=np.float32)
            if cr.ndim == 2 and cr.shape == (self.num_actuators, 2):
                return cr[:, 0].copy(), cr[:, 1].copy()
        except (AttributeError, NotImplementedError):
            if self.robot_config.arm_joint_names:
                raise
        if self.robot_config.arm_joint_names:
            raise ValueError("Expected position limits for every arm and hand actuator")
        return (
            np.full(self.num_actuators, -1.5, dtype=np.float32),
            np.full(self.num_actuators, 1.5, dtype=np.float32),
        )

    def _resolve_robot_qpos_indices(self) -> list[int]:
        try:
            idx = self.backend.get_joint_state_qpos_indices(self.actuator_joint_names)
            return [int(i) for i in idx]
        except Exception:
            if self._arm_indices:
                raise
            return list(range(self.num_actuators))

    def _resolve_robot_qvel_indices(self) -> list[int]:
        try:
            idx = self.backend.get_joint_state_qvel_indices(self.actuator_joint_names)
            return [int(i) for i in idx]
        except Exception:
            if self._arm_indices:
                raise
            return list(range(self.num_actuators))

    def _resolve_object_free_slices(self) -> dict[str, tuple[int, int]]:
        """Locate (qpos_start, qvel_start) for each freejoint object appended after robot DOFs."""
        slices: dict[str, tuple[int, int]] = {}
        sv = self.backend.get_state_views()
        nq = int(sv["qpos"].shape[1])
        nv = int(sv["qvel"].shape[1])
        robot_nq = len(self._robot_qpos_idx)
        robot_nv = len(self._robot_qvel_idx)
        q_start, v_start = robot_nq, robot_nv
        for obj in self.scene_spec.objects:
            if obj.vertical_slide or obj.hinge:
                width = 2 if obj.hinge and obj.hinge.lead_m_per_turn else 1
                q_start += width
                v_start += width
                continue
            name = obj.name
            if q_start + 7 <= nq and v_start + 6 <= nv:
                slices[name] = (q_start, v_start)
            q_start += 7
            v_start += 6
        return slices

    def reset(
        self,
        *,
        robot_qpos: list[float] | None = None,
        object_poses: dict[str, Pose6D] | None = None,
        randomization: TensorResetRandomizationPayload | None = None,
    ) -> FullSimState:
        """Reset simulation state (optionally applying UniSim DR payload for Track 3 physics shifts)."""
        self._physics_ticks = 0
        self._reset_complete = False
        self._gain_scale = np.ones(self.num_actuators, dtype=np.float32)

        qpos = np.tile(self._default_qpos[None, :], (self.num_envs, 1))
        qvel = np.tile(self._default_qvel[None, :], (self.num_envs, 1))

        init_q = robot_qpos if robot_qpos is not None else (self.robot_config.default_qpos or None)
        if (self._arm_indices or self.robot_config.bimanual) and init_q is not None:
            if len(init_q) != self.num_actuators or not np.isfinite(init_q).all():
                raise ValueError("Arm reset requires one finite position per actuator")
            if robot_qpos is None and self._arm_indices:
                names = self.robot_config.arm_joint_names + self.robot_config.hand_joint_names
                defaults = dict(zip(names, init_q, strict=True))
                init_q = [defaults[name] for name in self.actuator_joint_names]
        if init_q is not None and len(init_q) == len(self._robot_qpos_idx):
            for k, qi in enumerate(self._robot_qpos_idx):
                qpos[:, qi] = float(init_q[k])

        if object_poses:
            for name, pose in object_poses.items():
                if name in self._object_free_slices:
                    qs, _ = self._object_free_slices[name]
                    qpos[:, qs : qs + 3] = np.asarray(pose.pos, dtype=np.float32)
                    qpos[:, qs + 3 : qs + 7] = np.asarray(pose.quat_wxyz, dtype=np.float32)

        env_ids = torch.arange(self.num_envs, dtype=torch.int64)
        self.backend.set_state_tensor(
            env_ids,
            torch.from_numpy(qpos),
            torch.from_numpy(qvel),
            randomization=randomization,
        )
        # Forward kinematics settle without advancing time
        self.backend.step_tensor(torch.from_numpy(qpos[:, self._robot_qpos_idx]), nsteps=1)
        if self._arm_ik is not None:
            self._arm_ik.reset(self.backend)
        self._reset_complete = True
        return self.get_full_state(env_idx=0)

    def step(self, joint_targets: np.ndarray | list[float], *, substeps: int | None = None) -> FullSimState:
        """Advance physics by `substeps` using position targets (respecting active actuator faults)."""
        targets = np.asarray(joint_targets, dtype=np.float32).reshape(-1)
        if targets.shape[0] != self.num_actuators:
            if self._arm_indices or self.robot_config.bimanual:
                raise ValueError("Arm controls require one position per actuator")
            padded = np.zeros(self.num_actuators, dtype=np.float32)
            n = min(targets.shape[0], self.num_actuators)
            padded[:n] = targets[:n]
            targets = padded

        if (self._arm_indices or self.robot_config.bimanual) and not np.isfinite(targets).all():
            raise ValueError("Nonfinite arm or hand controls")
        # Apply actuator gain degradation (Track 3C fault model) by attenuating delta from current qpos
        if not np.allclose(self._gain_scale, 1.0):
            cur_q = self._current_robot_qpos(env_idx=0)
            targets = cur_q + self._gain_scale * (targets - cur_q)

        targets = np.clip(targets, self.ctrl_low, self.ctrl_high)
        ctrl = torch.from_numpy(np.tile(targets[None, :], (self.num_envs, 1)))
        nsteps = substeps if substeps is not None else self.substeps
        if self.before_substep:
            for _ in range(nsteps):
                for callback in self.before_substep:
                    callback()
                self.backend.step_tensor(ctrl, nsteps=1)
        else:
            self.backend.step_tensor(ctrl, nsteps=nsteps)
        self._physics_ticks += nsteps
        return self.get_full_state(env_idx=0)

    def _current_robot_qpos(self, env_idx: int = 0) -> np.ndarray:
        sv = self.backend.get_state_views()
        q = sv["qpos"][env_idx].detach().cpu().numpy()
        return np.asarray([q[i] for i in self._robot_qpos_idx], dtype=np.float32)

    def apply_external_force(
        self,
        body_name: str,
        force_xyz: list[float],
        torque_xyz: list[float] | None = None,
    ) -> None:
        """Apply external wrench via UniSim `apply_body_force` (Track 3B)."""
        bid = self.backend.get_body_id(body_name)
        body_ids = np.asarray([bid], dtype=np.int32)
        force = np.tile(np.asarray(force_xyz, dtype=np.float32)[None, None, :], (self.num_envs, 1, 1))
        t_vec = torque_xyz or [0.0, 0.0, 0.0]
        torque = np.tile(np.asarray(t_vec, dtype=np.float32)[None, None, :], (self.num_envs, 1, 1))
        self.backend.apply_body_force(body_ids, force, torque)

    def apply_actuator_fault(self, gain_scale: float, actuator_indices: list[int] | None = None) -> None:
        """Degrade actuator gains (uses backend native call if supported, else command attenuation)."""
        ids = actuator_indices if actuator_indices is not None else list(range(self.num_actuators))
        for idx in ids:
            if 0 <= idx < self.num_actuators:
                self._gain_scale[idx] = float(np.clip(gain_scale, 0.0, 2.0))
        try:
            self.backend.set_actuator_gain_scale(ids, float(gain_scale))
        except NotImplementedError:
            pass

    def build_physics_shift_payload(
        self,
        *,
        mass_scale: float = 1.0,
        friction_scale: float = 1.0,
        kp_scale: float = 1.0,
        gravity_scale: float = 1.0,
    ) -> TensorResetRandomizationPayload:
        """Build a UniSim `TensorResetRandomizationPayload` for Track 3C physics shifts."""
        kwargs: dict[str, Any] = {}
        if not np.isclose(gravity_scale, 1.0):
            base_g = np.asarray(self.backend.get_gravity(), dtype=np.float32)
            kwargs["gravity"] = torch.from_numpy(np.tile((base_g * gravity_scale)[None, :], (self.num_envs, 1)))
        if not np.isclose(mass_scale, 1.0):
            try:
                bm = np.asarray(self.backend.get_body_mass(), dtype=np.float32)
                kwargs["body_mass"] = torch.from_numpy(np.tile((bm * mass_scale)[None, :], (self.num_envs, 1)))
            except Exception:
                pass
        if not np.isclose(friction_scale, 1.0):
            try:
                gf = np.asarray(self.backend.get_geom_friction(), dtype=np.float32)
                scaled = gf.copy()
                try:
                    contype, conaffinity = self.backend.get_geom_contact_masks()
                    colliding = (np.asarray(contype) != 0) | (np.asarray(conaffinity) != 0)
                except Exception:
                    colliding = np.ones(gf.shape[0], dtype=bool)
                scaled[colliding, 0] *= float(friction_scale)
                kwargs["geom_friction"] = torch.from_numpy(np.tile(scaled[None, ...], (self.num_envs, 1, 1)))
            except Exception:
                pass
        if not np.isclose(kp_scale, 1.0):
            try:
                kp, _ = self.backend.get_actuator_gains()
                kp_arr = np.asarray(kp, dtype=np.float32) * float(kp_scale)
                kwargs["kp"] = torch.from_numpy(np.tile(kp_arr[None, :], (self.num_envs, 1)))
            except Exception:
                pass
        return TensorResetRandomizationPayload(**kwargs)

    def render_cameras(self) -> dict[str, Any]:
        """Reserved hook for Vision-based S0 and Tracks 4-6 via `unilab[render]` / `uniraster`."""
        return {}

    def get_full_state(self, env_idx: int = 0) -> FullSimState:
        """Read full ground-truth physics state from UniSim views."""
        sv = self.backend.get_state_views()
        qpos = sv["qpos"][env_idx].detach().cpu().numpy()
        qvel = sv["qvel"][env_idx].detach().cpu().numpy()
        pv = self._body_pose_source.pose_view()
        pos_w = pv.pos_w[env_idx].detach().cpu().numpy()
        quat_w = pv.quat_w[env_idx].detach().cpu().numpy()

        def _body_pose(name: str) -> Pose6D:
            i = self._body_name_to_idx[name]
            return Pose6D(pos=pos_w[i].tolist(), quat_wxyz=quat_w[i].tolist())

        hand_pose = _body_pose(self.eef_body)
        fingertips: dict[str, Pose6D] = {}
        for finger, body_name in self.robot_config.fingertip_bodies.items():
            if body_name in self._body_name_to_idx:
                fingertips[finger] = _body_pose(body_name)

        obj_poses: dict[str, Pose6D] = {}
        obj_linvels: dict[str, list[float]] = {}
        obj_angvels: dict[str, list[float]] = {}
        for name in self.object_names:
            if name in self._body_name_to_idx:
                obj_poses[name] = _body_pose(name)
            elif name in self._object_free_slices:
                qs, _ = self._object_free_slices[name]
                obj_poses[name] = Pose6D(
                    pos=qpos[qs : qs + 3].tolist(),
                    quat_wxyz=qpos[qs + 3 : qs + 7].tolist(),
                )
            if name in self._hinges and name in obj_poses:
                index, axis = self._hinges[name]
                quat = obj_poses[name].quat_wxyz
                world_axis = Rotation.from_quat(np.roll(quat, -1)).apply(axis)
                advance = qvel[self._advances[name]] if name in self._advances else 0.0
                obj_linvels[name] = (world_axis * advance).tolist()
                obj_angvels[name] = (world_axis * qvel[index]).tolist()
            if name in self._slides:
                # A world-Z prismatic joint has no lateral or rotational DOFs.
                obj_linvels[name] = [0.0, 0.0, -float(qvel[self._slides[name]])]
                obj_angvels[name] = [0.0, 0.0, 0.0]
            if name in self._object_free_slices:
                _, vs = self._object_free_slices[name]
                obj_linvels[name] = qvel[vs : vs + 3].tolist()
                obj_angvels[name] = qvel[vs + 3 : vs + 6].tolist()

        # Lightweight proximity-based tactile proxy (can be upgraded to UniSim TactileSensor)
        tactile: dict[str, float] = {}
        if obj_poses and fingertips:
            primary_obj = next(iter(obj_poses.values()))
            obj_p = np.asarray(primary_obj.pos, dtype=np.float64)
            for finger, tip_pose in fingertips.items():
                dist = float(np.linalg.norm(np.asarray(tip_pose.pos, dtype=np.float64) - obj_p))
                tactile[finger] = max(0.0, 1.0 - dist / 0.08)

        return FullSimState(
            step_index=self._physics_ticks // self.substeps,
            sim_time_s=self._physics_ticks * self.sim_dt,
            robot_qpos=[float(qpos[i]) for i in self._robot_qpos_idx],
            robot_qvel=[float(qvel[i]) for i in self._robot_qvel_idx],
            hand_pose=hand_pose,
            fingertip_poses=fingertips,
            object_poses=obj_poses,
            object_linvels=obj_linvels,
            object_angvels=obj_angvels,
            object_hinge_angles={k: float(qpos[i]) for k, i in self._hinge_positions.items()},
            tactile_forces=tactile,
            camera_frames={},
        )

    def close(self) -> None:
        try:
            self._body_pose_source.close()
        except Exception:
            pass
        self._reset_complete = False
        self._tmpdir.cleanup()
