"""DexHOI single-rigid-object reader for H2R-Bench's native demo pipeline."""

from pathlib import Path

import numpy as np
from h2r_bench.preprocess.bundle import frame_window
from h2r_bench.preprocess.datasets import configured_profile as physical_profile
from h2r_bench.preprocess.datasets import roots
from h2r_bench.preprocess.mano import hand_mean, metadata, to_common
from h2r_io.files import sha256, write_json
from h2r_io.mano import rest_wrist
from scipy.spatial.transform import Rotation

__all__ = ["export_visual", "extra_inputs", "load_mesh", "mesh_paths", "physical_profile", "read_sequence", "roots"]

SOURCE_HZ = 400.0
MESH_UNIT_M = 0.001
# DexHOI's official viewer uses -Z up. A half-turn about X maps it to H2R's +Z.
WORLD = np.diag([1.0, -1.0, -1.0, 1.0])


def source_paths(root, sequence, object_id):
    sequence = Path(sequence)
    if (sequence.is_absolute() or len(sequence.parts) != 2 or ".." in sequence.parts
            or Path(object_id).name != object_id or object_id in {"", ".", ".."}):
        raise ValueError("Invalid DexHOI source sequence or object ID")
    source = root / sequence
    objects = source / "object_pose"
    return (source / "hand_reconstruction" / "right_hand_mano.npz",
            objects / f"{object_id}.npz", objects / f"{object_id}.glb")


def native_motion(root, sequence, object_id):
    hand_path, object_path, _ = source_paths(root, sequence, object_id)
    with np.load(hand_path, allow_pickle=False) as hand, np.load(object_path, allow_pickle=False) as obj:
        flat = hand["flat_hand_mean"]
        if flat.shape != () or flat.dtype.kind != "b":
            raise ValueError("DexHOI flat_hand_mean must be a boolean")
        hand_pose = hand["global_pose"].astype(float)
        object_pose = obj["Ts_obj_to_world"].astype(float)
        angles = hand["pose_params"].astype(float)
        shape = hand["shape_params"].astype(float)
    count = len(hand_pose)
    if hand_pose.shape != (count, 4, 4) or object_pose.shape != hand_pose.shape:
        raise ValueError("DexHOI hand and object transforms must share a frame clock")
    if angles.shape != (count, 45) or shape.shape != (10,) or not np.isfinite(shape).all():
        raise ValueError("Invalid DexHOI MANO parameters")
    return hand_pose, object_pose, angles, shape, bool(flat)


def validate_motion(hand, obj, angles):
    if not all(np.isfinite(x).all() for x in (hand, obj, angles)):
        raise ValueError("Nonfinite DexHOI motion in selected window")
    for pose in (hand, obj):
        rotation = pose[:, :3, :3]
        if (not np.allclose(pose[:, 3, :], [0, 0, 0, 1], rtol=0, atol=1e-5)
                or not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), rtol=0, atol=0.002)
                or not np.allclose(np.linalg.det(rotation), 1, rtol=0, atol=0.002)):
            raise ValueError("Invalid DexHOI rigid transform in selected window")


def read_sequence(root, config, mano_dir):
    sequence, object_id = config["sequence"], config["object_id"]
    hand, obj, angles, shape, flat = native_motion(root, sequence, object_id)
    count = len(hand)
    start, end = frame_window(config["start"], config["end"], count)
    hand, obj, angles = hand[start:end], obj[start:end], angles[start:end]
    validate_motion(hand, obj, angles)

    hand_rot = Rotation.from_matrix(hand[:, :3, :3])
    if not flat:
        angles = angles + hand_mean(mano_dir, "right")
    finger = Rotation.from_rotvec(angles.reshape(-1, 3)).as_quat(scalar_first=True)
    hand_quat = np.concatenate((hand_rot.as_quat(scalar_first=True)[:, None], finger.reshape(-1, 15, 4)), axis=1)
    # The DexHOI viewer uses uncentered MANO vertices before applying global_pose.
    wrist = hand_rot.apply(rest_wrist(mano_dir, "right", shape)) + hand[:, :3, 3]
    quat, trans = to_common(mano_dir, "right", hand_quat, wrist, shape, translation="wrist", transform=WORLD)
    obj = WORLD @ obj
    obj_quat = Rotation.from_matrix(obj[:, :3, :3]).as_quat(scalar_first=True)
    frames = np.arange(start, end)
    hand_path, object_path, _ = source_paths(root, sequence, object_id)
    inputs = {name: {"path": str(path), "sha256": sha256(path)}
              for name, path in {"mano_parameters": hand_path, "object_pose": object_path}.items()}
    reference = {
        "dataset": "dexhoi", "profile": config["profile"], "sequence": sequence,
        "source_frame_range": [start, end], "source_frame_count": count,
        "source_hz": SOURCE_HZ, "reference_hz": SOURCE_HZ, "speed": 1.0,
        "coordinates": {"units": "metres", "quaternion": "wxyz", "source_up": "-z", "benchmark_up": "+z",
                        "source_to_benchmark": WORLD.tolist(), "benchmark_to_source": WORLD.tolist()},
        "mano": metadata(sides=["right"], source="DexHOI right MANO as decoded by its official viewer"),
        "object_geometry": {"part_order": [object_id], "source_ids": {object_id: object_id},
                            "mesh_unit_to_m": MESH_UNIT_M},
        "inputs": inputs,
    }
    arrays = {"source_frame": frames, "source_time_s": frames / SOURCE_HZ, "time_s": (frames - start) / SOURCE_HZ,
              "part_pos_m": obj[:, None, :3, 3], "part_quat_wxyz": obj_quat[:, None, :],
              "right_mano_quat": quat, "right_mano_trans": trans, "right_mano_shape": shape}
    return reference, arrays


def mesh_paths(root, reference):
    return {uid: source_paths(root, reference["sequence"], uid)[2]
            for uid in reference["object_geometry"]["part_order"]}


def load_mesh(path):
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError(f"Invalid DexHOI GLB: {path}")
    mesh.apply_scale(MESH_UNIT_M)
    return mesh


def export_visual(source, mesh, destination, *, scale=1.0, fallback=None):
    from h2r_bench.preprocess.appearance import validate_display_material

    mesh.export(destination, include_texture=False, include_color=False)
    record = {"format": "h2r-mesh-appearance-v1", "source_glb_sha256": sha256(source),
              "mesh_sha256": sha256(destination), "unit_to_m": MESH_UNIT_M * scale,
              "status": "untextured", "has_source_material": False, "has_vertex_colors": False,
              "reason": "Visual mesh exported from GLB geometry for the H2R task"}
    if fallback is not None:
        record.update(display_material=validate_display_material(fallback), display_material_source="benchmark_authored")
    write_json(destination.with_suffix(".appearance.json"), record)


def extra_inputs(root, source_paths):
    return {}
