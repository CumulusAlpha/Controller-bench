"""Unified raw dataset loaders for Controller-bench Tracks 1-3.

Attribution:
  - `DexterHand`: pku-mocca/DexterHand (Apache-2.0)
  - `DexHOI`: Leiyao-Cui/DexHOI (CC-BY-NC-4.0, lightweight hand+object+mesh subset)
  - `h2r-bench set2-v0.0` (OakInk-v2 & TACO curated segment lists & preprocessing pipeline):
    derived from DexRetargetBench/h2r-bench (https://github.com/DexRetargetBench/h2r-bench,
    Apache-2.0, Copyright 2026 Mingrui Yu). Raw OakInk-v2 and TACO keep their upstream licenses.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.types import ObjectSpec, Pose6D

DEFAULT_PALM_POS = [0.0, 0.0, 0.22]
DEFAULT_INHAND_OBJ_POS = [0.0, 0.0, 0.30]


@dataclass
class TrajectoryClip:
    """Canonical in-memory representation of a continuous human/object manipulation clip."""

    clip_id: str
    source_dataset: str
    source_sequence: str
    skill: str
    hand_mode: str  # single_right | single_left | bimanual
    object_spec: ObjectSpec
    fps: float
    obj_positions: np.ndarray  # (T, 3)
    obj_quats_wxyz: np.ndarray  # (T, 4)
    metadata: dict[str, Any] = field(default_factory=dict)


def _quat_xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    out = np.empty_like(q)
    out[..., 0] = q[..., 3]
    out[..., 1:] = q[..., :3]
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    return out / norms


def pose_delta_rad_and_m(p0: Pose6D, p1: Pose6D) -> tuple[float, float]:
    return p0.orientation_error_rad(p1), p0.position_error(p1)


def relative_goal_pose(
    init_pos: np.ndarray,
    init_quat_wxyz: np.ndarray,
    goal_pos: np.ndarray,
    goal_quat_wxyz: np.ndarray,
    *,
    anchor_pos: list[float] = DEFAULT_INHAND_OBJ_POS,
    max_translation_m: float = 0.08,
) -> tuple[Pose6D, Pose6D]:
    """Re-anchor an empirical (init -> goal) segment into the benchmark hand workspace.

    Preserves the exact relative rotation R_rel = R_goal * R_init^{-1} and clamped
    relative translation delta so physical initial states align cleanly with Wuji Hand 2.
    """
    r0 = Rotation.from_quat([init_quat_wxyz[1], init_quat_wxyz[2], init_quat_wxyz[3], init_quat_wxyz[0]])
    r1 = Rotation.from_quat([goal_quat_wxyz[1], goal_quat_wxyz[2], goal_quat_wxyz[3], goal_quat_wxyz[0]])
    r_rel = r1 * r0.inv()

    delta_t = np.asarray(goal_pos, dtype=np.float64) - np.asarray(init_pos, dtype=np.float64)
    norm_t = float(np.linalg.norm(delta_t))
    if norm_t > max_translation_m and norm_t > 1e-8:
        delta_t = delta_t * (max_translation_m / norm_t)

    start_pose = Pose6D(pos=[float(v) for v in anchor_pos], quat_wxyz=[1.0, 0.0, 0.0, 0.0])
    q_xyzw = r_rel.as_quat()
    goal_pose = Pose6D.from_pos_quat_xyzw(
        [float(anchor_pos[i] + delta_t[i]) for i in range(3)],
        q_xyzw.tolist(),
    )
    return start_pose, goal_pose


def sample_axis_rotation_pose(
    base_pose: Pose6D,
    axis: list[float],
    angle_rad: float,
    translation_delta: list[float] | None = None,
) -> Pose6D:
    """Create a reachable target pose by rotating `base_pose` around `axis` by `angle_rad`."""
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / (np.linalg.norm(ax) or 1.0)
    r_base = Rotation.from_quat(
        [base_pose.quat_wxyz[1], base_pose.quat_wxyz[2], base_pose.quat_wxyz[3], base_pose.quat_wxyz[0]]
    )
    r_new = Rotation.from_rotvec(ax * float(angle_rad)) * r_base
    dt = translation_delta or [0.0, 0.0, 0.0]
    new_pos = [float(base_pose.pos[i] + dt[i]) for i in range(3)]
    return Pose6D.from_pos_quat_xyzw(new_pos, r_new.as_quat().tolist())


def _dexterhand_object_spec(obj_class: str, obj_size: list[float], name: str) -> ObjectSpec:
    cls_low = obj_class.lower()
    if cls_low in {"cuboid", "rubikscube"}:
        hx, hy, hz = [max(0.008, float(s) * 0.5) for s in obj_size[:3]]
        return ObjectSpec(
            object_id=name,
            name="target_object",
            category=cls_low,
            geometry_type="box",
            size=[hx, hy, hz],
            mass=0.08,
        )
    if cls_low in {"cylinder", "plate", "prism", "ring"}:
        radius = max(0.012, float(obj_size[0]) * 0.5)
        half_h = max(0.005, float(obj_size[1]) * 0.5) if len(obj_size) > 1 else 0.03
        return ObjectSpec(
            object_id=name,
            name="target_object",
            category=cls_low,
            geometry_type="cylinder",
            size=[radius, half_h],
            mass=0.08,
        )
    return ObjectSpec(
        object_id=name,
        name="target_object",
        category=cls_low,
        geometry_type="box",
        size=[0.03, 0.03, 0.03],
        mass=0.08,
    )


def load_dexterhand_clips(
    raw_dir: Path,
    *,
    prefer_fps: int = 20,
    min_valid_frames: int = 60,
) -> list[TrajectoryClip]:
    """Load continuous valid clips from `pku-mocca/DexterHand` `.npz` files."""
    if not raw_dir.exists():
        return []
    npz_files = sorted(raw_dir.rglob(f"*-fps_{prefer_fps}.npz"))
    if not npz_files:
        npz_files = sorted(raw_dir.rglob("*.npz"))

    clips: list[TrajectoryClip] = []
    for path in npz_files:
        data = np.load(path, allow_pickle=True)
        meta = data["metadata"].item() if "metadata" in data.files else {}
        session = str(meta.get("mocap_session_name", path.stem))
        obj_class = str(meta.get("object_class", "Cuboid"))
        obj_size = [float(x) for x in meta.get("object_size", [0.06, 0.06, 0.06])]
        fps = float(meta.get("fps", prefer_fps))
        invalid_val = np.asarray(meta.get("invalid_point_value", [-1000.0, -1000.0, -1000.0]), dtype=np.float64)
        init_frames = [int(i) for i in meta.get("index_init_frame", [0])]

        obj_t = np.asarray(data["object_translations"], dtype=np.float64)
        obj_q_xyzw = np.asarray(data["object_orientations_quat_xyzw"], dtype=np.float64)
        total_t = obj_t.shape[0]
        boundaries = sorted(set(init_frames + [total_t]))

        for seg_idx in range(len(boundaries) - 1):
            s0, s1 = boundaries[seg_idx], boundaries[seg_idx + 1]
            if s1 - s0 < min_valid_frames:
                continue
            seg_t = obj_t[s0:s1]
            seg_q = obj_q_xyzw[s0:s1]
            valid = (
                np.all(np.isfinite(seg_t), axis=1)
                & np.all(np.isfinite(seg_q), axis=1)
                & (np.linalg.norm(seg_t - invalid_val[None, :], axis=1) > 1.0)
                & (np.linalg.norm(seg_q, axis=1) > 1e-3)
            )
            valid_idx = np.flatnonzero(valid)
            if len(valid_idx) < min_valid_frames:
                continue
            seg_t = seg_t[valid_idx]
            seg_q_wxyz = _quat_xyzw_to_wxyz(seg_q[valid_idx])

            obj_spec = _dexterhand_object_spec(obj_class, obj_size, session)
            clips.append(
                TrajectoryClip(
                    clip_id=f"dexterhand_{session}_seg{seg_idx}",
                    source_dataset="dexterhand",
                    source_sequence=f"{path.name}[{s0}:{s1}]",
                    skill="in_hand_rotation",
                    hand_mode="single_left",
                    object_spec=obj_spec,
                    fps=fps,
                    obj_positions=seg_t,
                    obj_quats_wxyz=seg_q_wxyz,
                    metadata={"object_class": obj_class, "object_size": obj_size, "session": session},
                )
            )
    return clips


def _dexhoi_task_to_skill_and_geom(task_name: str) -> tuple[str, str, list[float]]:
    low = task_name.lower()
    if "nut_twisting" in low:
        return "grasp_type_transfer", "cylinder", [0.022, 0.015]
    if "pen_spinning" in low:
        return "in_hand_rotation", "capsule", [0.007, 0.075]
    if "prism" in low:
        return "in_hand_rotation", "box", [0.024, 0.024, 0.06]
    if "cylinder" in low:
        return "in_hand_rotation", "cylinder", [0.022, 0.06]
    if "ball" in low and "in_hand" in low:
        return "in_hand_rotation", "sphere", [0.022]
    if "flicking" in low or "tossing" in low:
        return "in_hand_translation", "box", [0.025, 0.025, 0.025]
    return "in_hand_rotation", "box", [0.025, 0.025, 0.025]


def load_dexhoi_clips(
    raw_dir: Path,
    *,
    max_clips: int = 80,
    stride: int = 8,
    min_frames: int = 30,
) -> list[TrajectoryClip]:
    """Load real object 6D pose clips from `Leiyao-Cui/DexHOI` lightweight subset."""
    if not raw_dir.exists():
        return []
    clips: list[TrajectoryClip] = []
    subject_dirs = sorted([p for p in raw_dir.glob("subject_*") if p.is_dir()])

    for sub_dir in subject_dirs:
        task_dirs = sorted([p for p in sub_dir.iterdir() if p.is_dir()])
        for task_dir in task_dirs:
            if len(clips) >= max_clips:
                return clips
            obj_dir = task_dir / "object_pose"
            if not obj_dir.exists():
                continue
            npz_list = sorted(obj_dir.glob("*.npz"))
            if not npz_list:
                continue
            obj_npz = npz_list[0]
            try:
                data = np.load(obj_npz, allow_pickle=True)
            except Exception:
                continue
            if "Ts_obj_to_world" not in data.files:
                continue
            mats = np.asarray(data["Ts_obj_to_world"], dtype=np.float64)[::stride]
            if mats.ndim != 3 or mats.shape[0] < min_frames or mats.shape[1:] != (4, 4):
                continue
            finite = np.all(np.isfinite(mats.reshape(mats.shape[0], -1)), axis=1)
            mats = mats[finite]
            if mats.shape[0] < min_frames:
                continue

            positions = mats[:, :3, 3]
            rot_mats = mats[:, :3, :3]
            quats_xyzw = Rotation.from_matrix(rot_mats).as_quat()
            quats_wxyz = _quat_xyzw_to_wxyz(quats_xyzw)

            skill, geom_type, size = _dexhoi_task_to_skill_and_geom(task_dir.name)
            glb_list = sorted(obj_dir.glob("*.glb"))
            mesh_path = str(glb_list[0]) if glb_list else None
            obj_spec = ObjectSpec(
                object_id=f"{task_dir.name}_{obj_npz.stem}",
                name="target_object",
                category=obj_npz.stem,
                geometry_type=geom_type,  # analytic primitive matched to mesh for fast MotrixSim contact
                size=size,
                mesh_path=mesh_path,
                mass=0.07,
            )
            clips.append(
                TrajectoryClip(
                    clip_id=f"dexhoi_{sub_dir.name}_{task_dir.name}",
                    source_dataset="dexhoi",
                    source_sequence=f"{sub_dir.name}/{task_dir.name}/{obj_npz.name}",
                    skill=skill,
                    hand_mode="single_right",
                    object_spec=obj_spec,
                    fps=400.0 / stride,
                    obj_positions=positions,
                    obj_quats_wxyz=quats_wxyz,
                    metadata={"subject": sub_dir.name, "task": task_dir.name, "object_name": obj_npz.stem},
                )
            )
    return clips


def load_h2r_set2_oakink2(
    h2r_suite_dir: Path,
    *,
    max_records: int = 300,
) -> list[dict[str, Any]]:
    """Load curated `included` OakInk-v2 stages from `DexRetargetBench/h2r-bench` `set2-v0.0`."""
    seg_path = h2r_suite_dir / "preprocess" / "oakink2" / "segments" / "segments.jsonl"
    if not seg_path.exists():
        return []
    records: list[dict[str, Any]] = []
    with seg_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("status") != "included":
                continue
            records.append(item)
            if len(records) >= max_records:
                break
    return records


def load_h2r_set2_taco(
    h2r_suite_dir: Path,
    *,
    max_records: int = 300,
) -> list[dict[str, Any]]:
    """Load curated `included` TACO bimanual sequences from `DexRetargetBench/h2r-bench` `set2-v0.0`."""
    seg_path = h2r_suite_dir / "preprocess" / "taco" / "segments" / "segments.jsonl"
    if not seg_path.exists():
        return []
    records: list[dict[str, Any]] = []
    with seg_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("status") != "included":
                continue
            records.append(item)
            if len(records) >= max_records:
                break
    return records
