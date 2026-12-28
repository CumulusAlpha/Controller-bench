"""Build a read-only raw-data audit and Atomic Skill candidate catalog."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from .curation_sources import (
    Pose,
    Recording,
    dexterhand_files,
    digest,
    h2r_inventory,
    read_dexhoi,
    read_dexterhand,
)


@dataclass(frozen=True)
class Thresholds:
    minimum_segment_s: float
    window_s: float
    stride_s: float
    endpoint_s: float
    max_adjacent_translation_m: float
    max_adjacent_rotation_deg: float
    max_hand_origin_distance_m: float
    min_in_hand_translation_m: float
    max_translation_rotation_deg: float
    min_in_hand_rotation_deg: float

    def __post_init__(self) -> None:
        if not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in asdict(self).values()):
            raise ValueError("thresholds must be positive finite numbers")
        if 2 * self.endpoint_s >= self.window_s or self.stride_s > self.window_s:
            raise ValueError("endpoint/stride durations must fit the window")
        if not self.max_translation_rotation_deg < self.min_in_hand_rotation_deg <= 180:
            raise ValueError("translation and rotation angle thresholds must be disjoint")


def angle_deg(relative: np.ndarray) -> np.ndarray:
    cosine = (np.trace(relative, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def jump_boundaries(pose: Pose, limits: Thresholds) -> np.ndarray:
    left = np.flatnonzero(pose.valid[:-1] & pose.valid[1:])
    right = left + 1
    step = np.linalg.norm(pose.position[right] - pose.position[left], axis=1)
    turn = angle_deg(pose.rotation[left].transpose(0, 2, 1) @ pose.rotation[right])
    return right[(step > limits.max_adjacent_translation_m) | (turn > limits.max_adjacent_rotation_deg)]


def clean_spans(record: Recording, limits: Thresholds) -> tuple[list[tuple[int, int]], dict]:
    entities = {"hand": record.hand, **record.objects}
    valid = np.logical_and.reduce([pose.valid for pose in entities.values()])
    changes = np.flatnonzero(np.diff(valid, prepend=False, append=False))
    jumps = {name: jump_boundaries(pose, limits) for name, pose in entities.items()}
    edges = np.union1d(record.boundaries, changes)
    for indexes in jumps.values():
        edges = np.union1d(edges, indexes)
    minimum = math.ceil(record.fps * limits.minimum_segment_s) + 1
    spans = []
    short_frames = 0
    for start, stop in pairwise(edges):
        if not valid[start]:
            continue
        if stop - start < minimum:
            short_frames += stop - start
        else:
            spans.append((int(start), int(stop)))
    return spans, {
        "source_frames": len(valid),
        "invalid_frames": int(np.count_nonzero(~valid)),
        "invalid_frames_by_entity": {name: int(np.count_nonzero(~pose.valid)) for name, pose in entities.items()},
        "jump_edges_by_entity": {name: indexes.tolist() for name, indexes in jumps.items() if len(indexes)},
        "short_span_frames": int(short_frames),
        "retained_frames": sum(stop - start for start, stop in spans),
    }


def continuous_quaternions(rotation: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(rotation).as_quat()
    signs = np.where(np.sum(q[:-1] * q[1:], axis=-1) < 0, -1, 1)
    q[1:] *= np.cumprod(signs)[:, None]
    return q[:, [3, 0, 1, 2]]


def export_segment(record: Recording, segment: slice, path: Path) -> dict:
    hand_pos = record.hand.position[segment]
    hand_rot = record.hand.rotation[segment]
    # Orthogonalize only after source matrices pass the rigid-transform check.
    hand_rot = Rotation.from_matrix(hand_rot).as_matrix()
    obj_pos = np.stack([obj.position[segment] for obj in record.objects.values()], axis=1)
    obj_rot = np.stack([
        Rotation.from_matrix(obj.rotation[segment]).as_matrix() for obj in record.objects.values()
    ], axis=1)
    hand_from_world = hand_rot.transpose(0, 2, 1)[:, None]
    in_hand_pos = (hand_from_world @ (obj_pos - hand_pos[:, None])[..., None])[..., 0]
    in_hand_rot = hand_from_world @ obj_rot
    ids = np.arange(segment.start, segment.stop)
    np.savez_compressed(
        path, source_frame=ids, time_s=ids / record.fps,
        hand_origin_pos_m=hand_pos, hand_quat_wxyz=continuous_quaternions(hand_rot),
        hand_joint_rotvec_rad=record.hand_joints_rad[segment],
        object_pos_m=obj_pos,
        object_quat_wxyz=np.stack([continuous_quaternions(r) for r in obj_rot.swapaxes(0, 1)], axis=1),
        hand_relative_object_pos_m=in_hand_pos,
        hand_relative_object_quat_wxyz=np.stack([
            continuous_quaternions(r) for r in in_hand_rot.swapaxes(0, 1)
        ], axis=1),
    )
    return {"in_hand_pos": in_hand_pos, "in_hand_rot": in_hand_rot, "world_pos": obj_pos}


def classify_window(record: Recording, evidence: dict, local: slice, limits: Thresholds) -> dict:
    if record.context != "in_hand":
        return {"status": "needs_review", "reason": record.context}
    if len(record.objects) != 1:
        if record.notes.get("task_id") in range(11, 15):
            return {"status": "needs_review", "reason": "tool_or_support_requires_contact_review",
                    "review_skill_ids": ["S6", "S7"]}
        return {"status": "needs_review", "reason": "multiple_objects", "review_skill_ids": ["S6"]}

    p = evidence["in_hand_pos"][local, 0]
    r = evidence["in_hand_rot"][local, 0]
    world = evidence["world_pos"][local, 0]
    count = max(1, min(round(limits.endpoint_s * record.fps), (len(p) - 1) // 2))
    start_r = Rotation.from_matrix(r[:count]).mean().as_matrix()
    end_r = Rotation.from_matrix(r[-count:]).mean().as_matrix()
    translation = float(np.linalg.norm(np.median(p[-count:], axis=0) - np.median(p[:count], axis=0)))
    world_translation = float(np.linalg.norm(np.median(world[-count:], axis=0) - np.median(world[:count], axis=0)))
    rotation = float(angle_deg(start_r.T @ end_r))
    excursion = float(np.max(angle_deg(start_r.T @ r)))
    distance = float(np.max(np.linalg.norm(p, axis=1)))
    measurements = {
        "hand_relative_translation_m": translation, "world_translation_m": world_translation,
        "hand_relative_rotation_deg": rotation, "hand_relative_peak_rotation_deg": excursion,
        "max_distance_from_hand_origin_m": distance,
    }
    row = {"measurements": measurements, "status": "needs_review"}
    if distance > limits.max_hand_origin_distance_m:
        return {**row, "reason": "outside_hand_proximity"}
    if rotation >= limits.min_in_hand_rotation_deg:
        return {**row, "status": "candidate", "skill_id": "S6", "reason": "hand_relative_rotation"}
    if translation >= limits.min_in_hand_translation_m and excursion <= limits.max_translation_rotation_deg:
        return {**row, "status": "candidate", "skill_id": "S5", "reason": "hand_relative_translation"}
    return {**row, "reason": "motion_below_or_between_thresholds"}


def windows(length: int, fps: float, limits: Thresholds):
    count = math.ceil(limits.window_s * fps) + 1
    last = length - count
    if last < 0:
        return
    stride = max(1, round(limits.stride_s * fps))
    for start in range(0, last + 1, stride):
        yield slice(start, start + count)
    if last % stride:
        yield slice(last, length)


def put(stream, row: dict) -> None:
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def process_record(record: Recording, root: Path, output: Path, limits: Thresholds, skills: dict,
                   segments, window_rows, counts: dict) -> dict:
    spans, quality = clean_spans(record, limits)
    paths = [{"path": path.relative_to(root).as_posix(), "sha256": digest(path)} for path in record.files]
    source = {"dataset": record.dataset, "sequence": record.sequence, "split_group": record.group}
    for start, stop in spans:
        segment_id = f"{record.dataset}/{record.sequence}/{start}-{stop}"
        target = Path("trajectories") / f"{segment_id}.npz"
        (output / target).parent.mkdir(parents=True, exist_ok=True)
        evidence = export_segment(record, slice(start, stop), output / target)
        put(segments, {
            **source, "segment_id": segment_id, "path": target.as_posix(),
            "start": start, "stop": stop, "fps": record.fps, "world_frame": record.frame,
            "hand_side": record.hand_side, "hand_frame": "source_mano_root",
            "object_ids": list(record.objects),
        })
        counts["segments"][record.dataset] += 1
        for window in windows(stop - start, record.fps, limits):
            result = classify_window(record, evidence, window, limits)
            if skill := result.get("skill_id"):
                result["skill"] = skills[skill]
                counts["candidates"][record.dataset][skill] += 1
            else:
                counts["review_reasons"][record.dataset][result["reason"]] += 1
            put(window_rows, {
                **source, "segment_id": segment_id, "start": start + window.start,
                "stop": start + window.stop, **result,
            })
            counts["windows"][record.dataset] += 1
    return {
        **source, "status": "cleaned" if spans else "no_clean_span", "quality": quality,
        "assets": paths, "notes": record.notes,
    }


def curate(args: argparse.Namespace, output: Path, policy: dict, limits: Thresholds) -> dict:
    root = args.data_root.resolve()
    h2r_root = root / "h2r_set2" / "raw"
    summary = {
        "schema_version": 1, "taxonomy_source": policy["taxonomy_source"], "skills": policy["skills"],
        "thresholds": asdict(limits), "source_data_root": str(root),
        "h2r_suite_path": str(args.h2r_suite.resolve()), "h2r_inputs": {},
        "sources": {dataset: Counter() for dataset in ("dexterhand", "dexhoi")},
        "segments": Counter(), "windows": Counter(),
        "candidates": {dataset: Counter() for dataset in ("dexterhand", "dexhoi")},
        "review_reasons": {dataset: Counter() for dataset in ("dexterhand", "dexhoi")},
        "h2r_catalog": {},
    }
    raw = root / "raw"
    dexter = raw / "dexterhand"
    dexhoi = raw / "dexhoi"
    with (
        (output / "sources.jsonl").open("w", encoding="utf-8") as source_rows,
        (output / "segments.jsonl").open("w", encoding="utf-8") as segments,
        (output / "windows.jsonl").open("w", encoding="utf-8") as window_rows,
        (output / "h2r_segments.jsonl").open("w", encoding="utf-8") as h2r_rows,
    ):
        jobs = (
            ("dexterhand", read_dexterhand, (
                (session, path, (path, session, fps, alternatives))
                for session, path, fps, alternatives in dexterhand_files(dexter)
            )),
            ("dexhoi", read_dexhoi, (
                (directory.relative_to(dexhoi).as_posix(), directory, (directory,))
                for directory in sorted(dexhoi.glob("subject_*/[0-9][0-9]_*")) if directory.is_dir()
            )),
        )
        for dataset, reader, entries in jobs:
            for sequence, path, inputs in entries:
                try:
                    record = reader(*inputs)
                except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as error:
                    row = {"dataset": dataset, "sequence": sequence, "status": "rejected",
                           "path": path.relative_to(root).as_posix(), "reason": str(error)}
                else:
                    row = process_record(
                        record, root, output, limits, policy["skills"], segments, window_rows, summary,
                    )
                summary["sources"][dataset][row["status"]] += 1
                put(source_rows, row)
        for dataset in ("oakink2", "taco"):
            inputs = summary["h2r_inputs"][dataset] = {}
            counts = summary["h2r_catalog"][dataset] = Counter()
            for row in h2r_inventory(args.h2r_suite, h2r_root / dataset, dataset, inputs):
                counts[row["status"]] += 1
                put(h2r_rows, row)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--h2r-suite", type=Path, default=Path.home() / "h2r-bench/suites/set2-v0.0")
    parser.add_argument("--policy", type=Path, default=Path("configs/atomic_curation.json"))
    parser.add_argument("--output", type=Path, required=True, help="new directory for the curation run")
    args = parser.parse_args()
    root = args.data_root.resolve()
    output = args.output.resolve()
    if not root.is_dir():
        parser.error(f"data root does not exist: {root}")
    if output.exists() or output.is_relative_to(root / "raw") or output.is_relative_to(root / "h2r_set2"):
        parser.error("output must be a new directory outside the raw inputs")
    with args.policy.open(encoding="utf-8") as stream:
        policy = json.load(stream)
    limits = Thresholds(**policy["thresholds"])
    if set(policy["skills"]) != {f"S{i}" for i in range(1, 9)}:
        parser.error("policy must contain skill IDs S1–S8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".atomic-curation-", dir=output.parent) as tmp:
        staging = Path(tmp) / "run"
        staging.mkdir()
        result = curate(args, staging, policy, limits)
        with (staging / "summary.json").open("w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        staging.rename(output)
    print(output / "summary.json")


if __name__ == "__main__":
    main()
