"""Source adapters for the Atomic Skill curation pass."""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass, field
from hashlib import file_digest
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Pose:
    position: np.ndarray
    rotation: np.ndarray
    valid: np.ndarray


@dataclass
class Recording:
    dataset: str
    sequence: str
    group: str
    fps: float
    hand: Pose
    objects: dict[str, Pose]
    boundaries: list[int]
    frame: str
    hand_side: str
    files: list[Path]
    hand_joints_rad: np.ndarray
    context: str = "in_hand"
    notes: dict = field(default_factory=dict)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def dexterhand_files(root: Path):
    sources: dict[str, list[tuple[int, Path]]] = {}
    for path in sorted(root.glob("*.npz")):
        match = re.fullmatch(r"(.+)-fps_(\d+)\.npz", path.name)
        if match:
            session, fps = match.groups()
            sources.setdefault(session, []).append((int(fps), path))
    for session, variants in sorted(sources.items()):
        fps, path = min(variants, key=lambda item: (item[0] != 20, -item[0]))
        yield session, path, fps, [other.name for _, other in variants if other != path]


def read_dexterhand(path: Path, session: str, fps: int, alternatives: list[str]) -> Recording:
    # Only metadata in the known official release is pickled. All numeric arrays are loaded separately.
    with np.load(path, allow_pickle=True) as archive:
        metadata = archive["metadata"].item()
    if metadata["mocap_session_name"] != session or metadata["fps"] != fps or fps <= 0:
        raise ValueError("session name or sampling rate disagrees with source metadata")
    with np.load(path, allow_pickle=False) as archive:
        hand_pos = archive["hand_translations"]
        hand_rotvec = archive["hand_orientations_axis_angle"]
        hand_joints = archive["hand_poses"]
        obj_pos = archive["object_translations"]
        obj_quat = archive["object_orientations_quat_xyzw"]

    count = len(hand_pos)
    shapes = [(array.shape, (count, width)) for array, width in (
        (hand_pos, 3), (hand_rotvec, 3), (hand_joints, 45), (obj_pos, 3), (obj_quat, 4)
    )]
    if any(actual != expected for actual, expected in shapes):
        raise ValueError("hand/object arrays have incompatible dimensions")
    starts = metadata["index_init_frame"]
    if (not len(starts) or any(not isinstance(i, (int, np.integer)) for i in starts)
            or list(starts) != sorted(set(starts)) or starts[0] != 0 or starts[-1] >= count):
        raise ValueError("invalid index_init_frame boundaries")
    sentinel = np.asarray(metadata["invalid_point_value"], dtype=float)
    if sentinel.shape != (3,) or not np.isfinite(sentinel).all():
        raise ValueError("invalid object sentinel")
    object_size = np.asarray(metadata["object_size"], dtype=float)
    if object_size.ndim != 1 or not object_size.size or not np.isfinite(object_size).all() or (object_size <= 0).any():
        raise ValueError("invalid object size")

    obj_valid = np.isfinite(obj_pos).all(axis=1) & ~np.isclose(obj_pos, sentinel, rtol=0, atol=1e-9).all(axis=1)
    norms = np.linalg.norm(obj_quat, axis=1)
    obj_valid &= np.isfinite(norms) & (np.abs(norms - 1.0) <= 0.01)
    hand_valid = (
        np.isfinite(hand_pos).all(axis=1) & np.isfinite(hand_rotvec).all(axis=1)
        & np.isfinite(hand_joints).all(axis=1)
    )
    # As in H2R-Bench's DexterHand reader, rotate the source -Z-up world to +Z-up.
    basis = np.diag([1.0, -1.0, -1.0])
    hand_rot = np.full((count, 3, 3), np.nan)
    obj_rot = np.full_like(hand_rot, np.nan)
    hand_rot[hand_valid] = basis @ Rotation.from_rotvec(hand_rotvec[hand_valid]).as_matrix()
    obj_rot[obj_valid] = basis @ Rotation.from_quat(obj_quat[obj_valid]).as_matrix()
    return Recording(
        "dexterhand", session, session, float(fps), Pose(hand_pos @ basis, hand_rot, hand_valid),
        {session: Pose(obj_pos @ basis, obj_rot, obj_valid)}, [*map(int, starts), count],
        "dexterhand_z_up", "left", [path], hand_joints,
        "articulated_object" if metadata["object_class"] == "RubiksCube" else "in_hand",
        {"object_class": metadata["object_class"], "object_size_m": object_size.tolist(),
         "alternate_clock_files": alternatives},
    )


def transform_pose(matrix: np.ndarray, count: int) -> Pose:
    if matrix.shape != (count, 4, 4):
        raise ValueError(f"expected {count} synchronized 4x4 transforms, got {matrix.shape}")
    valid = np.isfinite(matrix).all(axis=(1, 2))
    valid &= np.isclose(matrix[:, 3, :], [0, 0, 0, 1], atol=1e-5, rtol=0).all(axis=1)
    rotations = matrix[:, :3, :3].astype(float)
    finite = rotations[valid]
    proper = np.max(np.abs(finite.transpose(0, 2, 1) @ finite - np.eye(3)), axis=(1, 2)) <= 0.002
    proper &= np.abs(np.linalg.det(finite) - 1.0) <= 0.002
    valid[np.flatnonzero(valid)] = proper
    return Pose(matrix[:, :3, 3].astype(float), rotations, valid)


def check_glb(path: Path) -> None:
    with path.open("rb") as model:
        header = model.read(12)
    if len(header) != 12:
        raise ValueError(f"short GLB header: {path.name}")
    magic, version, length = struct.unpack("<4sII", header)
    if magic != b"glTF" or version != 2 or length != path.stat().st_size:
        raise ValueError(f"invalid GLB header: {path.name}")


def read_dexhoi(directory: Path) -> Recording:
    task_id = int(directory.name.split("_", 1)[0])
    subject = directory.parent.name
    mano = directory / "hand_reconstruction" / "right_hand_mano.npz"
    with np.load(mano, allow_pickle=False) as archive:
        hand_matrix = archive["global_pose"]
        hand_joints = archive["pose_params"]
    count = len(hand_matrix)
    if not count or hand_joints.shape != (count, 45):
        raise ValueError("MANO articulation does not match the hand timeline")
    hand = transform_pose(hand_matrix, count)
    hand.valid &= np.isfinite(hand_joints).all(axis=1)
    object_dir = directory / "object_pose"
    poses = {p.stem: p for p in sorted(object_dir.glob("*.npz"))}
    meshes = {p.stem: p for p in sorted(object_dir.glob("*.glb"))}
    if not poses or poses.keys() != meshes.keys():
        raise ValueError("object pose/mesh pairs are incomplete")
    files = [mano]
    objects = {}
    for name, path in poses.items():
        check_glb(meshes[name])
        with np.load(path, allow_pickle=False) as archive:
            objects[name] = transform_pose(archive["Ts_obj_to_world"], count)
        files.extend((path, meshes[name]))

    # Task annotation is a prior. In particular, 11–14 are grip conditions across recordings.
    context = "in_hand" if task_id in {*range(5, 15), 16} else "dynamic_contact"
    return Recording(
        "dexhoi", f"{subject}/{directory.name}", subject, 400.0, hand, objects, [0, count],
        "dexhoi_world", "right", files, hand_joints, context,
        {"task_id": task_id, "task": directory.name, "mesh_unit_to_m": 0.001,
         "clock_basis": "DexHOI release nominal capture rate"},
    )


def archive_members(root: Path, filename: str) -> tuple[set[str], str]:
    path = root / filename
    if not path.is_file():
        return set(), "missing"
    try:
        with ZipFile(path) as archive:
            return set(archive.namelist()), "indexed"
    except (OSError, BadZipFile):
        return set(), "unreadable"


def taco_files(root: Path, record: dict, archives: dict[str, set[str]]) -> list[str]:
    config = record["config"]
    clip = f'{config["triplet"]}/{config["sequence"]}'
    ids = config["object_profile"]
    files = {
        "Object_Poses.zip": [f"Object_Poses/{clip}/{obj}.npy" for obj in ids],
        "Hand_Poses.zip": [
            f"Hand_Poses/{clip}/{side}_{kind}.pkl"
            for side in ("left", "right") for kind in ("hand", "hand_shape")
        ],
        "Object_Models.zip": [f"object_models_released/{obj.rsplit('_', 1)[1]}_cm.obj" for obj in ids],
    }
    return [name for name, paths in files.items() if any(
        not (root / path).is_file() and path not in archives[name] for path in paths
    )]


def oakink_files(root: Path, record: dict) -> list[str]:
    sequence = record["seq_key"].replace("/", "++")
    checks = {
        f"anno_preview/{sequence}.pkl": root / "anno_preview" / f"{sequence}.pkl",
        f"program/program_info/{sequence}.json": root / "program" / "program_info" / f"{sequence}.json",
        "object_repair/obj_desc.json": root / "object_repair" / "obj_desc.json",
        "object_affordance": root / "object_affordance",
    }
    return [name for name, path in checks.items() if not path.exists()]


def h2r_inventory(suite: Path, root: Path, dataset: str, stats: dict):
    source = suite / "preprocess" / dataset / "segments" / "segments.jsonl"
    archive_index = {}
    stats["catalog_present"] = source.is_file()
    if dataset == "taco":
        for name in ("Object_Poses.zip", "Hand_Poses.zip", "Object_Models.zip"):
            archive_index[name], stats[name] = archive_members(root, name)
    if not source.is_file():
        return
    stats["catalog_sha256"] = digest(source)

    with source.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            status = record["status"]
            row = {"dataset": dataset, "profile": record["profile"], "upstream_status": status,
                   "upstream_reason": record.get("reason")}
            if record.get("seq_key"):
                row.update(source_sequence=record["seq_key"], start=record["start"], stop=record["end"],
                           primitive=record.get("primitive"), hand_ranges=record.get("hand_ranges"))
            if record.get("config", {}).get("sequence"):
                row["source_sequence"] = record["config"]["sequence"]
                row["triplet"] = record["config"]["triplet"]
            if status == "included":
                missing = taco_files(root, record, archive_index) if dataset == "taco" else oakink_files(root, record)
                row.update(status="blocked_inputs" if missing else "pending_preprocess", missing=missing)
            else:
                row["status"] = "upstream_excluded"
            yield row
