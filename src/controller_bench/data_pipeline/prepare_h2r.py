"""Stage H2R-Bench Set 2 configs from the Atomic Skill curation catalog."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
from collections import Counter
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from h2r_bench.preprocess.dexterhand.assets import load_mesh as dexterhand_mesh
from h2r_bench.preprocess.dexterhand.dataset import (
    read_metadata,
    segments,
    session_path,
)
from h2r_bench.preprocess.resample import time_grid
from omegaconf import OmegaConf

from . import h2r_dexhoi

SET2 = "set2-v0.0"
ASSET_VERSION = "v0.4"
DATASETS = ("dexterhand", "dexhoi")
DEXTERHAND_TO_Z_UP = np.diag([1.0, -1.0, -1.0])
DEXHOI_DEFAULTS = {
    "defaults": ["/scene_defaults@_global_", "/processing_defaults@_global_", "_self_"],
    "dataset": "dexhoi", "profile": None, "object_profile": None, "sequence": None, "object_id": None,
    "reference_only": False, "task": {"hand_sides": ["right"]}, "physical": None, "evidence": {},
    "input": {"dexhoi_root": "${oc.env:H2R_DEXHOI_ROOT,null}", "mano_root": "${oc.env:H2R_MANO_ROOT,null}",
              "physics_source": "benchmark_nominal"},
    "collision_check": {"enabled": True},
}


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_config(path, data, *, global_package=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = OmegaConf.to_yaml(OmegaConf.create(data))
    path.write_text(("# @package _global_\n" if global_package else "") + contents, encoding="utf-8")


def verify_sources(data, source):
    for asset in source["assets"]:
        path = data / asset["path"]
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != asset["sha256"]:
                raise ValueError(f"Curation source changed: {asset['path']}")


def nominal_table(hand_positions, object_positions, radius):
    # A catch surface for in-hand motion, with clearance below the recorded hand and object.
    lower = np.minimum(hand_positions.min(axis=0), object_positions.min(axis=0) - radius)
    upper = np.maximum(hand_positions.max(axis=0), object_positions.max(axis=0) + radius)
    return {"height_m": float(lower[2] - 0.30), "center_xy_m": ((upper + lower)[:2] / 2).tolist(),
            "size_xy_m": ((upper - lower)[:2] + 0.60).tolist()}


def dexterhand_source(data, preprocess, sequence, source):
    root = data / "raw" / "dexterhand"
    native_path = session_path(root, sequence, fps=20)
    path = session_path(root, sequence, fps=60)
    meta60, count = read_metadata(path)
    meta20, count20 = read_metadata(native_path)
    starts = segments(meta60, count)
    if (meta60["fps"] != 60 or meta20["fps"] != 20 or count != 3 * count20
            or starts != [3 * start for start in segments(meta20, count20)]
            or native_path.relative_to(data).as_posix() != source["assets"][0]["path"]):
        raise ValueError("DexterHand native and interpolated clocks disagree")
    spec = OmegaConf.to_container(OmegaConf.load(preprocess / "dexterhand" / "objects" / f"{sequence}.yaml"))
    [(body, physical)] = spec["physical"]["bodies"].items()
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != physical["source_mesh_sha256"]:
            raise ValueError("DexterHand source differs from H2R's pinned primitive")
    radius = float(np.linalg.norm(dexterhand_mesh(path).vertices, axis=1).max())
    with np.load(path, allow_pickle=False) as values:
        hand = values["hand_translations"] @ DEXTERHAND_TO_Z_UP
        obj = values["object_translations"] @ DEXTERHAND_TO_Z_UP
        quat = values["object_orientations_quat_xyzw"]
        valid = np.isfinite(hand).all(axis=1) & np.isfinite(obj).all(axis=1)
        valid &= np.isfinite(values["hand_orientations_axis_angle"]).all(axis=1)
        valid &= np.isfinite(values["hand_poses"]).all(axis=1)
        shapes = values["hand_shapes"]
        valid &= np.isfinite(shapes).all(axis=1)
        valid &= np.isclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-5, rtol=0)
    sentinel = np.asarray(meta60["invalid_point_value"]) @ DEXTERHAND_TO_Z_UP
    valid &= ~np.isclose(obj, sentinel, atol=1e-9, rtol=0).all(axis=1)

    def profile(window, segment):
        start, end = 3 * window["start"], 3 * (window["stop"] - 1) + 1
        if (segment["fps"] != 20 or end > count or not valid[start:end].all()
                or any(start < boundary < end for boundary in starts)):
            raise ValueError("DexterHand 60 Hz window contains invalid frames or crosses a source boundary")
        if not np.allclose(shapes[start:end], shapes[start], atol=1e-5, rtol=0):
            raise ValueError("DexterHand MANO shape varies within the 60 Hz window")
        return {
            "defaults": ["/dexterhand/dexterhand_defaults@_global_",
                         {"/dexterhand/objects@_global_": sequence}, "_self_"],
            "object_profile": sequence, "sequence": sequence, "start": start, "end": end,
            "physical": rigid_object(body),
            "scene": {"table": nominal_table(hand[start:end], obj[start:end], radius)},
        }, 60.0

    return profile


def rigid_object(body, spec=None):
    result = {
        "roots": [body], "joints": {}, "scoring_parts": [body], "excluded_source_ids": [],
        "validation": {"max_fk_position_m": 0.01, "max_fk_rotation_deg": 1.0, "max_table_penetration_m": 0.01},
        "basis": {"variant": "in_hand_single_rigid_object"},
    }
    if spec is not None:
        result["bodies"] = {body: spec}
    return result


def dexhoi_source(data, sequence, object_id):
    root = data / "raw" / "dexhoi"
    hand, obj, angles, _, _ = h2r_dexhoi.native_motion(root, sequence, object_id)
    _, _, mesh_path = h2r_dexhoi.source_paths(root, sequence, object_id)
    mesh = h2r_dexhoi.load_mesh(mesh_path)
    radius = float(np.linalg.norm(mesh.vertices, axis=1).max())
    hull = mesh.convex_hull
    mass = 0.08
    spec = {"source_id": object_id, "mass_kg": mass, "com_m": hull.center_mass.tolist(),
            "inertia_kg_m2": (hull.moment_inertia * (mass / hull.mass)).tolist(),
            "provenance": "benchmark_nominal",
            "basis": "80 g nominal mass with uniform convex-hull inertia. DexHOI does not report physical parameters.",
            "source_mesh_sha256": h2r_dexhoi.sha256(mesh_path)}

    def profile(window, segment):
        start, end = window["start"], window["stop"]
        if segment["fps"] != h2r_dexhoi.SOURCE_HZ or end > len(hand):
            raise ValueError("DexHOI source clock or extent differs from the curation window")
        h2r_dexhoi.validate_motion(hand[start:end], obj[start:end], angles[start:end])
        basis = h2r_dexhoi.WORLD[:3, :3]
        return {
            "defaults": ["/dexhoi/dexhoi_defaults@_global_", "_self_"],
            "sequence": sequence, "object_id": object_id, "start": start, "end": end,
            "physical": rigid_object("target", spec),
            "scene": {"table": nominal_table(hand[start:end, :3, 3] @ basis, obj[start:end, :3, 3] @ basis, radius)},
        }, h2r_dexhoi.SOURCE_HZ

    return profile


def checkout(h2r, destination):
    revision = subprocess.check_output(["git", "-C", str(h2r), "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "clone", "--quiet", "--no-hardlinks", "--no-checkout", str(h2r), str(destination)], check=True)
    subprocess.run(["git", "-C", str(destination), "checkout", "--quiet", "--detach", revision], check=True)
    registry = destination / "src" / "h2r_bench" / "preprocess" / "datasets.py"
    old = registry.read_text()
    new, changes = re.subn(r'(?m)^NAMES = \(([^\n]+)\)$', r'NAMES = (\1, "dexhoi")', old)
    if changes != 1 or '"dexhoi"' in old or registry.with_name("dexhoi.py").exists():
        raise ValueError("H2R dataset registry differs from the supported Set 2 checkout")
    registry.write_text(new)
    shutil.copy2(Path(h2r_dexhoi.__file__), registry.with_name("dexhoi.py"))
    return revision


def stage(h2r, data, curation, output, limit):
    clone = output / "h2r-bench"
    revision = checkout(h2r, clone)
    version = clone / "suites" / SET2
    preprocess = version / "preprocess"
    frequency = float(OmegaConf.load(preprocess / "config.yaml").sampling.frequency_hz)
    step = float(OmegaConf.load(version / "physics" / "mujoco.yaml").timestep_s)
    if not math.isclose(frequency, 30.0) or not math.isclose(step, 1.0 / 300.0):
        raise ValueError("Unexpected Set 2 reference rate or physics timestep")
    dexter = clone / "suites" / ASSET_VERSION / "preprocess" / "dexterhand"
    shutil.copytree(dexter / "objects", preprocess / "dexterhand" / "objects")
    shutil.copy2(dexter / "dexterhand_defaults.yaml", preprocess / "dexterhand" / "dexterhand_defaults.yaml")
    write_config(preprocess / "dexhoi" / "dexhoi_defaults.yaml", DEXHOI_DEFAULTS, global_package=True)

    sources = {(row["dataset"], row["sequence"]): row for row in jsonl(curation / "sources.jsonl")}
    segments_by_id = {row["segment_id"]: row for row in jsonl(curation / "segments.jsonl")}
    profiles = {dataset: [] for dataset in DATASETS}
    counts = Counter()
    source_key, make_profile = None, None
    with (output / "profiles.jsonl").open("w", encoding="utf-8") as manifest:
        for window in jsonl(curation / "windows.jsonl"):
            dataset, sequence = window["dataset"], window["sequence"]
            if dataset not in DATASETS or window["status"] != "candidate" or window["skill_id"] not in {"S5", "S6"}:
                continue
            skill = window["skill_id"]
            if limit is not None and counts[dataset, skill, "staged"] >= limit:
                continue
            segment = segments_by_id[window["segment_id"]]
            if not (dataset == segment["dataset"] and sequence == segment["sequence"]
                    and segment["start"] <= window["start"] < window["stop"] <= segment["stop"]
                    and len(segment["object_ids"]) == 1):
                raise ValueError(f"Invalid curation window: {window}")
            if source_key != (dataset, sequence):
                source_key = (dataset, sequence)
                source = sources[source_key]
                verify_sources(data, source)
                make_profile = (dexterhand_source(data, preprocess, sequence, source) if dataset == "dexterhand"
                                else dexhoi_source(data, sequence, segment["object_ids"][0]))
            name = f'{sequence.replace("/", "__")}__{window["start"]}_{window["stop"]}__{skill.lower()}'
            if not re.fullmatch(r"[A-Za-z0-9_]+", name):
                raise ValueError(f"Unsafe profile name: {name}")
            record = {"dataset": dataset, "profile": name, "skill_id": skill, "sequence": sequence,
                      "curation_frame_range": [window["start"], window["stop"]], "split_group": window["split_group"]}
            try:
                profile, fps = make_profile(window, segment)
                ids = np.arange(profile["start"], profile["end"])
                time, *_ = time_grid(ids / fps, frequency)
            except ValueError as error:
                record.update(status="rejected", reason=str(error))
            else:
                profile.update(profile=name, evidence={
                    "curation": {"skill_id": skill, "status": "candidate", "window": record["curation_frame_range"],
                                 "split_group": record["split_group"], "source_sequence": sequence},
                    "table": {"source": "benchmark_nominal",
                              "note": "Catch surface 0.30 m below the hand origin or object bounds."},
                })
                write_config(preprocess / dataset / "sequences" / f"{name}.yaml", profile, global_package=True)
                profiles[dataset].append(name)
                record.update(status="staged", h2r_source_frame_range=[profile["start"], profile["end"]],
                              h2r_source_hz=fps, reference_frames=len(time), duration_s=float(time[-1]))
            counts[dataset, skill, record["status"]] += 1
            manifest.write(json.dumps(record, allow_nan=False) + "\n")

    for dataset, names in profiles.items():
        write_config(preprocess / dataset / "sequences.yaml", {"included": names})
    included = {dataset: "included" for dataset, names in profiles.items() if names}
    if not included:
        raise ValueError("No H2R candidate profiles were staged")
    official = OmegaConf.to_container(OmegaConf.load(version / "suite" / "default.yaml"))
    for name, datasets in (("atomic", included), ("with_atomic", {**official["datasets"], **included})):
        write_config(version / "suite" / f"{name}.yaml",
                     {**official, "name": f"h2r_set2_{name}", "title": "Controller-bench Atomic Skill candidates",
                      "datasets": datasets})
    report = {"h2r_commit": revision, "suite_version": SET2, "reference_hz": frequency,
              "physics_hz": 1 / step, "staged_profiles": {ds: len(names) for ds, names in profiles.items()},
              "counts": [{"dataset": ds, "skill_id": skill, "status": status, "count": value}
                         for (ds, skill, status), value in sorted(counts.items())]}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h2r", type=Path, default=Path.home() / "h2r-bench")
    parser.add_argument("--data", type=Path, default=Path("datasets"))
    parser.add_argument("--curation", type=Path, default=Path("datasets/processed/atomic_curation/v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-per-skill", type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    data = args.data.resolve()
    if (output.exists() or output.is_relative_to((data / "raw").resolve())
            or output.is_relative_to(args.h2r.resolve())):
        parser.error("output must be a new directory outside the raw inputs and H2R checkout")
    if args.limit_per_skill is not None and args.limit_per_skill < 1:
        parser.error("the profile limit must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stage-h2r-", dir=output.parent) as temp:
        staging = Path(temp) / "staged"
        staging.mkdir()
        stage(args.h2r.resolve(), data, args.curation.resolve(), staging, args.limit_per_skill)
        staging.rename(output)
    print(output / "summary.json")


if __name__ == "__main__":
    main()
