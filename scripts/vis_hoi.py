#!/usr/bin/env python3
"""Interactive Viser viewer for H2R human-object-interaction demos.

The viewer accepts an H2R demo directory, a task/suite directory, or a demo
plus a controller-bench dataset JSON file.  The latter supplies Track 2 goals
and Track 3 events without coupling the viewer to a particular track schema.

Examples
--------
    uv run --extra visualization python scripts/vis_hoi.py /path/to/demo
    uv run --extra visualization python scripts/vis_hoi.py \
        datasets/processed/atomic_curation/v2 --skill S6 --index 0 --start-paused
    uv run --extra visualization python scripts/vis_hoi.py /path/to/suite \
        --case dexhoi/subject_001__07_in_hand_rotation_thick_square_prism__0_401__s6/vw_free_sharpa_wave
    uv run --extra visualization python scripts/vis_hoi.py /path/to/demo \
        --metadata datasets/processed/track3_interactive_robustness/dataset.json \
        --episode-id t3a_switch_0000

The script deliberately keeps rendering data separate from track metadata.
Future rollout formats can provide ``part_pos_m``, ``part_quat_wxyz`` and
``<side>_vertices_m`` in an NPZ file through ``--trajectory``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np


IDENTITY = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
OBJECT_COLOR = (224, 112, 58)
GOAL_COLOR = (72, 184, 132)
HAND_COLOR = (82, 157, 255)
EVENT_COLOR = (242, 171, 84)


@dataclass
class DemoData:
    root: Path
    reference_hz: float
    times: np.ndarray
    part_names: tuple[str, ...]
    part_positions: np.ndarray
    part_quaternions: np.ndarray
    hand_vertices: dict[str, np.ndarray]
    hand_faces: dict[str, np.ndarray]
    hand_positions: dict[str, np.ndarray]
    hand_quaternions: dict[str, np.ndarray]
    object_meshes: dict[str, tuple[np.ndarray, np.ndarray]]
    object_dimensions: dict[str, tuple[float, float, float]]
    scene: dict[str, Any]

    @property
    def frame_count(self) -> int:
        return len(self.times)


def _json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _resolve_file(path: Path, name: str) -> Path:
    candidate = path / name
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"{name} was not found in {path}")


def _parse_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the vertices and triangulated faces from an OBJ visual mesh."""
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v" and len(fields) >= 4:
            vertices.append([float(fields[1]), float(fields[2]), float(fields[3])])
        elif fields[0] == "f" and len(fields) >= 4:
            indices = []
            for token in fields[1:]:
                index = int(token.split("/", 1)[0])
                indices.append(index - 1 if index > 0 else len(vertices) + index)
            for index in range(1, len(indices) - 1):
                faces.append([indices[0], indices[index], indices[index + 1]])
    if not vertices or not faces:
        raise ValueError(f"OBJ mesh has no drawable triangles: {path}")
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.uint32)


def _box_mesh(dimensions: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Create a centered box mesh for curated trajectories without visual assets."""
    half = np.asarray(dimensions, dtype=np.float32) / 2.0
    vertices = np.asarray([
        [-half[0], -half[1], -half[2]], [half[0], -half[1], -half[2]],
        [half[0], half[1], -half[2]], [-half[0], half[1], -half[2]],
        [-half[0], -half[1], half[2]], [half[0], -half[1], half[2]],
        [half[0], half[1], half[2]], [-half[0], half[1], half[2]],
    ], dtype=np.float32)
    faces = np.asarray([
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
        [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
    ], dtype=np.uint32)
    return vertices, faces


def _find_demo(path: Path, case: str | None) -> Path:
    path = path.expanduser().resolve()
    if (path / "reference.json").is_file():
        return path
    if (path / "demo.json").is_file():
        return path
    if (path / "task.json").is_file():
        task = _json(path / "task.json")
        demo = task.get("demo", {})
        demo_path = demo.get("path") if isinstance(demo, dict) else None
        if demo_path:
            candidate = (path / demo_path).resolve()
            if (candidate / "reference.json").is_file():
                return candidate
            candidate = (path.parent / demo_path).resolve()
            if (candidate / "reference.json").is_file():
                return candidate
        for candidate in path.rglob("reference.json"):
            return candidate.parent
        raise FileNotFoundError(f"task has no resolvable demo: {path}")
    if (path / "suite.json").is_file():
        suite = _json(path / "suite.json")
        cases = suite.get("cases", [])
        if not cases:
            raise ValueError(f"suite contains no cases: {path}")
        selected = next((row for row in cases if row.get("case_id") == case), None)
        if selected is None:
            if case:
                raise KeyError(f"case not found in suite: {case}")
            selected = cases[0]
        task_path = path / selected["task"]
        return _find_demo(task_path, None)
    raise ValueError(
        f"cannot identify {path}. Pass an H2R demo directory, task directory, or suite directory"
    )


def _load_demo(path: Path) -> DemoData:
    reference = _json(_resolve_file(path, "reference.json"))
    scene = _json(_resolve_file(path, "scene.json"))
    values = np.load(_resolve_file(path, "reference.npz"), allow_pickle=False)
    part_names = tuple(reference["object_geometry"]["part_order"])
    positions = np.asarray(values["part_pos_m"], dtype=np.float32)
    quaternions = np.asarray(values["part_quat_wxyz"], dtype=np.float32)
    if positions.ndim != 3 or positions.shape[1:] != (len(part_names), 3):
        raise ValueError("reference.npz has an unexpected part_pos_m shape")
    if quaternions.shape != (len(positions), len(part_names), 4):
        raise ValueError("reference.npz has an unexpected part_quat_wxyz shape")
    hands: dict[str, np.ndarray] = {}
    hand_faces: dict[str, np.ndarray] = {}
    for side in reference["task"]["hand_sides"]:
        vertex_key = f"{side}_vertices_m"
        faces_key = f"{side}_faces"
        if vertex_key in values and faces_key in values:
            hands[side] = np.asarray(values[vertex_key], dtype=np.float32)
            hand_faces[side] = np.asarray(values[faces_key], dtype=np.uint32)
    times = np.asarray(values["time_s"], dtype=np.float64)
    meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for part in part_names:
        visual = scene.get("resources", {}).get(part, {}).get("visual")
        if not visual:
            continue
        mesh_path = path / visual
        if mesh_path.is_file() and mesh_path.suffix.lower() == ".obj":
            meshes[part] = _parse_obj(mesh_path)
    return DemoData(
        root=path,
        reference_hz=float(reference["reference_hz"]),
        times=times,
        part_names=part_names,
        part_positions=positions,
        part_quaternions=quaternions,
        hand_vertices=hands,
        hand_faces=hand_faces,
        hand_positions={},
        hand_quaternions={},
        object_meshes=meshes,
        object_dimensions={},
        scene=scene,
    )


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _find_mano_root(explicit: Path | None, curation_root: Path) -> Path | None:
    candidates = []
    if explicit:
        candidates.append(explicit.expanduser())
    if os.environ.get("H2R_MANO_ROOT"):
        candidates.append(Path(os.environ["H2R_MANO_ROOT"]))
    candidates.append(Path(__file__).resolve().parents[1] / "assets/mano/meshes/models")
    for parent in (curation_root, *curation_root.parents):
        candidates.extend((parent / "body_models/mano_v1_2/models", parent / "mano_v1_2/models"))
    candidates.append(Path.home() / "body_models/mano_v1_2/models")
    for candidate in candidates:
        candidate = candidate.resolve()
        if (candidate / "MANO_LEFT.pkl").is_file() and (candidate / "MANO_RIGHT.pkl").is_file():
            return candidate
    return None


def _load_mano_model(model_root: Path, side: str, flat_hand_mean: bool = True) -> Any:
    import inspect
    import smplx

    aliases = dict(bool=bool, int=int, float=float, complex=complex, object=object, unicode=str, str=str)
    added = {key: value for key, value in aliases.items() if key not in np.__dict__}
    old = getattr(inspect, "getargspec", None)
    try:
        for key, value in added.items():
            setattr(np, key, value)
        if old is None:
            inspect.getargspec = inspect.getfullargspec
        return smplx.MANO(str(model_root), is_rhand=side == "right", use_pca=False,
                          flat_hand_mean=flat_hand_mean, create_transl=False).eval()
    finally:
        for key in added:
            delattr(np, key)
        if old is None:
            delattr(inspect, "getargspec")


def _mano_vertices(model_root: Path, side: str, quat: np.ndarray, trans: np.ndarray,
                   shape: np.ndarray, pose_mean: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Decode MANO vertices while keeping the viewer independent of h2r-bench imports."""
    import torch

    hand = _load_mano_model(model_root, side, flat_hand_mean=True)
    quat = np.asarray(quat, dtype=np.float32)
    trans = np.asarray(trans, dtype=np.float32)
    angles = _rotation_vectors(quat).reshape(len(quat), 48)
    if pose_mean is not None:
        angles[:, 3:] += pose_mean
    betas = np.broadcast_to(np.asarray(shape, dtype=np.float32), (len(quat), 10)).copy()
    with torch.inference_mode():
        output = hand(
            global_orient=torch.as_tensor(angles[:, :3]),
            hand_pose=torch.as_tensor(angles[:, 3:]),
            betas=torch.as_tensor(betas),
        )
        wrist = output.joints[:, :1]
        vertices = output.vertices - wrist + torch.as_tensor(trans[:, None, :])
    return vertices.cpu().numpy().astype(np.float32), hand.faces.astype(np.uint32)


def _rotation_vectors(quat: np.ndarray) -> np.ndarray:
    quat = np.where(quat[..., :1] < 0, -quat, quat)
    norm = np.linalg.norm(quat[..., 1:], axis=-1, keepdims=True)
    angle = 2 * np.arctan2(norm, quat[..., :1])
    return quat[..., 1:] * np.divide(angle, norm, out=np.full_like(norm, 2.0), where=norm > 1e-12)


def _decode_curated_hand(root: Path, row: dict[str, Any], source_frame: np.ndarray,
                         keep: np.ndarray, mano_root: Path | None) -> tuple[str, np.ndarray, np.ndarray] | None:
    if mano_root is None:
        return None
    datasets_root = next((parent for parent in (root, *root.parents) if parent.name == "datasets"), None)
    if datasets_root is None:
        return None
    dataset, sequence = row.get("dataset"), row.get("sequence", "")
    side = row.get("hand_side", "right")
    indices = source_frame[keep].astype(int)
    from scipy.spatial.transform import Rotation
    if dataset == "dexterhand":
        raw_path = datasets_root / "raw/dexterhand" / f"{sequence}-fps_20.npz"
        if not raw_path.is_file():
            return None
        with np.load(raw_path, allow_pickle=False) as raw:
            root_rot = raw["hand_orientations_axis_angle"][indices]
            finger_rot = raw["hand_poses"][indices].reshape(len(indices), 15, 3)
            shape = raw["hand_shapes"][indices[0]]
            origin = raw["hand_translations"][indices]
        root_rotation = Rotation.from_rotvec(root_rot)
        quat = np.concatenate([
            root_rotation.as_quat(scalar_first=True)[:, None],
            Rotation.from_rotvec(finger_rot).as_quat(scalar_first=True),
        ], axis=1)
        basis = np.diag([1.0, -1.0, -1.0])
        quat[:, 0] = (Rotation.from_matrix(basis) * Rotation.from_quat(
            quat[:, 0], scalar_first=True)).as_quat(scalar_first=True)
        rest_shape = shape
        import torch
        hand = _load_mano_model(mano_root, "left", flat_hand_mean=True)
        with torch.inference_mode():
            rest = hand(betas=torch.as_tensor(rest_shape[None], dtype=torch.float32)).joints[0, 0].numpy()
        trans = (root_rotation.apply(rest) + origin) @ basis.T
        vertices, faces = _mano_vertices(mano_root, "left", quat, trans, shape)
        return "left", vertices, faces
    if dataset == "dexhoi":
        raw_path = datasets_root / "raw/dexhoi" / sequence / "hand_reconstruction/right_hand_mano.npz"
        if not raw_path.is_file():
            return None
        with np.load(raw_path, allow_pickle=False) as raw:
            matrices = raw["global_pose"][indices]
            pose = raw["pose_params"][indices]
            shape = raw["shape_params"]
            flat_mean = bool(raw["flat_hand_mean"])
        root_rotation = Rotation.from_matrix(matrices[:, :3, :3])
        quat = np.concatenate([
            root_rotation.as_quat(scalar_first=True)[:, None],
            Rotation.from_rotvec(pose.reshape(len(indices), 15, 3)).as_quat(scalar_first=True),
        ], axis=1)
        import torch
        hand = _load_mano_model(mano_root, "right", flat_hand_mean=False)
        with torch.inference_mode():
            rest = hand(betas=torch.as_tensor(shape[None], dtype=torch.float32)).joints[0, 0].numpy()
            pose_mean = hand.hand_mean.detach().cpu().numpy() if not flat_mean else None
        trans = root_rotation.apply(rest) + matrices[:, :3, 3]
        vertices, faces = _mano_vertices(mano_root, "right", quat, trans, shape, pose_mean)
        return "right", vertices, faces
    return None


def _load_curated(path: Path, skill: str | None, index: int,
                  mano_root: Path | None, dataset: str | None) -> tuple[DemoData, dict[str, Any]]:
    """Load one candidate window from an Atomic curation directory."""
    root = path.expanduser().resolve()
    windows_path = root / "windows.jsonl"
    if not windows_path.is_file() or not (root / "trajectories").is_dir():
        raise ValueError(f"not an Atomic curation directory: {root}")
    rows = [row for row in _jsonl(windows_path) if row.get("status") == "candidate"]
    if dataset:
        rows = [row for row in rows if row.get("dataset") == dataset]
    if skill:
        rows = [row for row in rows if row.get("skill_id") == skill or row.get("skill") == skill]
    if not rows:
        wanted = skill or "candidate"
        raise ValueError(f"no {wanted} windows found in {windows_path}")
    if index < 0 or index >= len(rows):
        raise IndexError(f"candidate index {index} is outside 0..{len(rows) - 1}")
    row = rows[index]
    segment_index = {
        item.get("segment_id"): item for item in _jsonl(root / "segments.jsonl")
    }
    segment = segment_index.get(row.get("segment_id"), {})
    trajectory_path = root / segment.get("path", row.get("path", ""))
    if not trajectory_path.is_file():
        raise FileNotFoundError(
            f"trajectory for segment {row.get('segment_id')} was not found in {root}"
        )
    with np.load(trajectory_path, allow_pickle=False) as values:
        source_frame = np.asarray(values["source_frame"])
        keep = (source_frame >= int(row["start"])) & (source_frame < int(row["stop"]))
        if not np.any(keep):
            raise ValueError(f"window does not overlap trajectory: {trajectory_path}")
        times = np.asarray(values["time_s"], dtype=np.float64)[keep]
        positions = np.asarray(values["object_pos_m"], dtype=np.float32)[keep]
        quaternions = np.asarray(values["object_quat_wxyz"], dtype=np.float32)[keep]
        hand_positions = np.asarray(values["hand_origin_pos_m"], dtype=np.float32)[keep]
        hand_quaternions = np.asarray(values["hand_quat_wxyz"], dtype=np.float32)[keep]
    sources = {
        (item.get("dataset"), item.get("sequence")): item
        for item in _jsonl(root / "sources.jsonl")
    }
    source = sources.get((row.get("dataset"), row.get("sequence")), {})
    notes = source.get("notes", {})
    dimensions = notes.get("object_size_m")
    if not dimensions:
        dimensions = [0.08, 0.08, 0.08]
    dimensions = tuple(float(value) for value in dimensions)
    part_names = tuple(row.get("object_ids") or [f"object_{i}" for i in range(positions.shape[1])])
    object_meshes = {part: _box_mesh(dimensions) for part in part_names}
    hand_side = row.get("hand_side", "hand")
    hand_vertices: dict[str, np.ndarray] = {}
    hand_faces: dict[str, np.ndarray] = {}
    mano_dir = _find_mano_root(mano_root, root)
    decoded = _decode_curated_hand(root, row, source_frame, keep, mano_dir)
    if decoded is not None:
        hand_side, hand_vertices[hand_side], hand_faces[hand_side] = decoded
    data = DemoData(
        root=trajectory_path.parent,
        reference_hz=float(row.get("fps", 30.0)),
        times=times - times[0],
        part_names=part_names,
        part_positions=positions,
        part_quaternions=quaternions,
        hand_vertices=hand_vertices,
        hand_faces=hand_faces,
        hand_positions={hand_side: hand_positions},
        hand_quaternions={hand_side: hand_quaternions},
        object_meshes=object_meshes,
        object_dimensions={part: dimensions for part in part_names},
        scene={},
    )
    metadata = {
        "track": f"curated {row.get('dataset', 'dataset')} {row.get('skill_id', '')}".strip(),
        "candidate": row,
        "hand_visualization": "MANO mesh" if decoded is not None else "wrist frame",
    }
    return data, metadata


def _load_track_metadata(path: Path | None, episode_id: str | None) -> dict[str, Any]:
    if path is None:
        return {}
    document = _json(path.expanduser().resolve())
    if "episodes" not in document:
        return document
    episodes = document["episodes"]
    if not episodes:
        return {}
    if episode_id is None:
        return episodes[0]
    for episode in episodes:
        if episode.get("episode_id") == episode_id:
            return episode
    raise KeyError(f"episode not found in metadata: {episode_id}")


def _load_trajectory(data: DemoData, path: Path | None) -> None:
    if path is None:
        return
    values = np.load(path.expanduser().resolve(), allow_pickle=False)
    if "time_s" in values:
        data.times = np.asarray(values["time_s"], dtype=np.float64)
    if "part_pos_m" in values and np.asarray(values["part_pos_m"]).shape[1] == len(data.part_names):
        data.part_positions = np.asarray(values["part_pos_m"], dtype=np.float32)
    if "part_quat_wxyz" in values:
        data.part_quaternions = np.asarray(values["part_quat_wxyz"], dtype=np.float32)
    for side in tuple(data.hand_vertices):
        key = f"{side}_vertices_m"
        if key in values:
            data.hand_vertices[side] = np.asarray(values[key], dtype=np.float32)
    if "object_root_poses" in values and len(data.part_names) == 1:
        poses = np.asarray(values["object_root_poses"], dtype=np.float32)
        data.part_positions = poses[:, :1, :3]
        data.part_quaternions = poses[:, :1, 3:7]
    if len(data.times) != len(data.part_positions):
        raise ValueError("trajectory time and pose arrays have different lengths")


def _pose_from_goal(goal: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray] | None:
    if not goal:
        return None
    pose = goal.get("target_object_pose")
    if not pose:
        return None
    return np.asarray(pose["pos"], dtype=np.float32), np.asarray(pose["quat_wxyz"], dtype=np.float32)


class HoiViewer:
    def __init__(self, data: DemoData, metadata: dict[str, Any], host: str, port: int,
                 start_paused: bool, loop: bool, playback_fps: float) -> None:
        import viser

        self.data = data
        self.metadata = metadata
        self.server = viser.ViserServer(host=host, port=port, label="H2R HOI Viewer")
        self.lock = threading.Lock()
        self.frame = 0
        self.playing = not start_paused
        self.loop = loop
        self.playback_fps = max(1.0, playback_fps)
        self.speed = 1.0
        self.stop = threading.Event()
        self.hand_handles: dict[str, Any] = {}
        self.hand_frame_handles: dict[str, Any] = {}
        self.object_handles: dict[str, Any] = {}
        self.goal_handles: list[Any] = []
        self.event_handles: list[tuple[Any, int, int]] = []
        self._build_scene()
        self._build_gui()
        self._render()

    def _build_scene(self) -> None:
        scene = self.data.scene
        table = scene.get("environment", {}).get("table")
        if table and table.get("shape") == "box":
            self.table = self.server.scene.add_box(
                "/environment/table", color=(112, 121, 132),
                dimensions=tuple(table["size_m"]), position=table["pos_m"],
                wxyz=table.get("quat_wxyz", IDENTITY), opacity=0.55,
            )
        self.server.scene.add_grid("/environment/grid", width=2.0, height=2.0,
                                   cell_size=0.1, section_size=0.5)
        for index, part in enumerate(self.data.part_names):
            mesh = self.data.object_meshes.get(part)
            if mesh is None:
                continue
            vertices, faces = mesh
            handle = self.server.scene.add_mesh_simple(
                f"/objects/{part}", vertices, faces, color=OBJECT_COLOR,
                side="double", flat_shading=True,
            )
            self.object_handles[part] = handle
            if index == 0:
                for goal_index, goal in enumerate(self.metadata.get("goals", [])[:64]):
                    pose = _pose_from_goal(goal)
                    if pose is None:
                        continue
                    goal_handle = self.server.scene.add_mesh_simple(
                        f"/goals/{goal_index:03d}/{part}", vertices, faces,
                        color=GOAL_COLOR, opacity=0.22, side="double",
                    )
                    goal_handle.position, goal_handle.wxyz = pose
                    goal_handle.visible = False
                    self.goal_handles.append(goal_handle)
        for side, vertices in self.data.hand_vertices.items():
            self.hand_handles[side] = self.server.scene.add_mesh_simple(
                f"/hands/{side}", vertices[0], self.data.hand_faces[side],
                color=HAND_COLOR, opacity=0.8, side="double", flat_shading=True,
            )
        for side, positions in self.data.hand_positions.items():
            self.hand_frame_handles[side] = self.server.scene.add_frame(
                f"/hands/{side}/frame", show_axes=True, axes_length=0.08,
                axes_radius=0.008, origin_radius=0.018, origin_color=HAND_COLOR,
                position=positions[0], wxyz=self.data.hand_quaternions[side][0],
            )
        for event_index, event in enumerate(self.metadata.get("events", [])):
            trigger, end = self._event_window(event)
            position = self.data.part_positions[min(trigger, self.data.frame_count - 1), 0]
            goal_pose = _pose_from_goal(event.get("params", {}).get("new_goal"))
            if goal_pose is not None:
                position = goal_pose[0]
            marker = self.server.scene.add_box(
                f"/events/{event_index:03d}", color=EVENT_COLOR,
                dimensions=(0.025, 0.025, 0.025), position=position, opacity=0.85,
            )
            marker.visible = False
            self.event_handles.append((marker, trigger, end))

    def _event_window(self, event: dict[str, Any]) -> tuple[int, int]:
        """Map controller steps or normalized progress onto demo reference frames."""
        frame_limit = max(1, self.data.frame_count - 1)
        max_steps = int(self.metadata.get("max_episode_steps", frame_limit))
        progress = event.get("trigger_progress")
        if isinstance(progress, (int, float)):
            start = round(float(progress) * frame_limit)
        elif max_steps > frame_limit:
            start = round(int(event.get("trigger_step", 0)) / max_steps * frame_limit)
        else:
            start = int(event.get("trigger_step", 0))
        raw_duration = max(1, int(event.get("duration_steps", 1)))
        duration = max(1, round(raw_duration / max_steps * frame_limit)) if max_steps > frame_limit else raw_duration
        start = max(0, min(start, frame_limit))
        return start, min(frame_limit + 1, start + duration)

    def _build_gui(self) -> None:
        gui = self.server.gui
        with gui.add_folder("Playback"):
            self.status = gui.add_markdown("")
            self.play_button = gui.add_button("Pause" if self.playing else "Play")
            self.play_button.on_click(lambda _: self._toggle_play())
            step = gui.add_button("Step")
            step.on_click(lambda _: self._step())
            self.frame_slider = gui.add_slider(
                "Frame", min=0, max=max(0, self.data.frame_count - 1), step=1, initial_value=0,
            )
            self.frame_slider.on_update(lambda event: self._set_frame(int(event.target.value)))
            speed = gui.add_slider("Speed", min=0.05, max=4.0, step=0.05, initial_value=1.0)
            speed.on_update(lambda event: setattr(self, "speed", float(event.target.value)))
            self.loop_checkbox = gui.add_checkbox("Loop", initial_value=self.loop)
            self.loop_checkbox.on_update(lambda event: setattr(self, "loop", bool(event.target.value)))
        goals = self.metadata.get("goals", [])
        if goals and self.goal_handles:
            with gui.add_folder("Goals"):
                self.goal_slider = gui.add_slider(
                    "Visible goal", min=0, max=len(self.goal_handles) - 1, step=1, initial_value=0,
                )
                self.goal_slider.on_update(lambda event: self._set_goal(int(event.target.value)))
        events = self.metadata.get("events", [])
        if events:
            with gui.add_folder("Track events"):
                rows = []
                for event in events:
                    rows.append(
                        f"- `{event.get('event_type', 'event')}` at step "
                        f"`{event.get('trigger_step', 0)}` for `{event.get('duration_steps', 1)}` steps"
                    )
                gui.add_markdown("\n".join(rows))

    def _set_frame(self, frame: int) -> None:
        with self.lock:
            self.frame = max(0, min(frame, self.data.frame_count - 1))
        self._render()

    def _set_goal(self, goal: int) -> None:
        for index, handle in enumerate(self.goal_handles):
            handle.visible = index == goal

    def _toggle_play(self) -> None:
        self.playing = not self.playing
        self.play_button.label = "Pause" if self.playing else "Play"

    def _step(self) -> None:
        with self.lock:
            self.frame = min(self.frame + 1, self.data.frame_count - 1)
        self._render()

    def _render(self) -> None:
        with self.lock:
            frame = self.frame
        for index, part in enumerate(self.data.part_names):
            handle = self.object_handles.get(part)
            if handle is not None:
                handle.position = self.data.part_positions[frame, index]
                handle.wxyz = self.data.part_quaternions[frame, index]
        for side, handle in self.hand_handles.items():
            if frame < len(self.data.hand_vertices[side]):
                handle.vertices = self.data.hand_vertices[side][frame]
        for side, handle in self.hand_frame_handles.items():
            handle.position = self.data.hand_positions[side][frame]
            handle.wxyz = self.data.hand_quaternions[side][frame]
        active_events = []
        for event_index, (handle, start, end) in enumerate(self.event_handles):
            handle.visible = start <= frame < end
            if handle.visible:
                active_events.append(
                    self.metadata.get("events", [])[event_index].get("event_type", "event")
                )
        track = self.metadata.get("track", "h2r_demo")
        hand_view = self.metadata.get("hand_visualization")
        if hand_view:
            track = f"{track} · {hand_view}"
        active = ", ".join(active_events) if active_events else "none"
        self.status.content = (
            f"**{track}**  frame `{frame}/{self.data.frame_count - 1}`  "
            f"time `{self.data.times[frame]:.3f}s`  active events `{active}`"
        )
        if hasattr(self, "frame_slider"):
            self.frame_slider.value = frame

    def run(self) -> None:
        host = self.server.get_host()
        display_host = "localhost" if host in {"0.0.0.0", "::"} else host
        print(f"Viser viewer running at http://{display_host}:{self.server.get_port()}")
        period = 1.0 / self.playback_fps
        try:
            while not self.stop.is_set():
                started = time.monotonic()
                if self.playing:
                    with self.lock:
                        next_frame = self.frame + 1
                        if next_frame >= self.data.frame_count:
                            next_frame = 0 if self.loop else self.data.frame_count - 1
                            if not self.loop:
                                self.playing = False
                                self.play_button.label = "Play"
                        self.frame = next_frame
                    self._render()
                self.stop.wait(max(0.0, period / self.speed - (time.monotonic() - started)))
        except KeyboardInterrupt:
            self.stop.set()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path,
        help="H2R demo/task/suite or an Atomic curation directory containing windows.jsonl",
    )
    parser.add_argument("--case", help="suite case_id, defaults to the first case")
    parser.add_argument("--metadata", type=Path, help="controller-bench dataset JSON for goals/events")
    parser.add_argument("--episode-id", help="episode_id inside --metadata")
    parser.add_argument("--trajectory", type=Path, help="optional NPZ rollout/reference override")
    parser.add_argument("--skill", choices=("S5", "S6"), help="curated candidate skill")
    parser.add_argument("--dataset", choices=("dexterhand", "dexhoi"), help="curated source dataset")
    parser.add_argument("--index", type=int, default=0, help="curated candidate index after filtering")
    parser.add_argument("--mano-root", type=Path, help="MANO model directory containing MANO_LEFT.pkl and MANO_RIGHT.pkl")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--fps", type=float, default=30.0, help="viewer playback rate")
    parser.add_argument("--start-paused", action="store_true")
    parser.add_argument("--no-loop", action="store_true")
    args = parser.parse_args()

    try:
        import viser  # noqa: F401
    except ImportError as error:
        raise SystemExit(
            "viser is required. Install the project visualization extra with "
            "`uv sync --extra visualization`."
        ) from error
    source = args.source.expanduser().resolve()
    if (source / "windows.jsonl").is_file() and (source / "trajectories").is_dir():
        data, metadata = _load_curated(source, args.skill, args.index, args.mano_root, args.dataset)
    else:
        demo = _find_demo(source, args.case)
        data = _load_demo(demo)
        metadata = _load_track_metadata(args.metadata, args.episode_id)
    _load_trajectory(data, args.trajectory)
    HoiViewer(data, metadata, args.host, args.port, args.start_paused, not args.no_loop, args.fps).run()


if __name__ == "__main__":
    main()
