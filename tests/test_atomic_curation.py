import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from controller_bench.data_pipeline.curate_atomic import (
    Thresholds,
    classify_window,
    clean_spans,
    export_segment,
    windows,
)
from controller_bench.data_pipeline.curation_sources import (
    Pose,
    Recording,
    transform_pose,
)

POLICY = Path(__file__).resolve().parents[1] / "configs" / "atomic_curation.json"
LIMITS = Thresholds(**json.loads(POLICY.read_text())["thresholds"])


def recording(count=81):
    pos = np.zeros((count, 3))
    rot = np.tile(np.eye(3), (count, 1, 1))
    valid = np.ones(count, dtype=bool)
    return Recording(
        "dexterhand", "example", "example", 20, Pose(pos, rot, valid),
        {"object": Pose(pos.copy(), rot.copy(), valid.copy())},
        [0, count], "test", "left", [], np.zeros((count, 45)),
    )


def test_missing_frames_scene_boundaries_and_pose_jumps_split_timeline():
    record = recording()
    record.boundaries = [0, 20, 81]
    record.objects["object"].valid[35:38] = False
    record.objects["object"].position[62:, 0] = 0.1
    spans, audit = clean_spans(record, LIMITS)
    assert spans == [(0, 20), (20, 35), (38, 62), (62, 81)]
    assert audit["invalid_frames"] == 3
    assert audit["jump_edges_by_entity"] == {"object": [62]}
    assert audit["retained_frames"] == 78


def test_rejects_nonrigid_and_misaligned_source_transforms():
    source = np.tile(np.eye(4), (4, 1, 1))
    source[1, 2, 2] = -1.0
    source[2, 1, 0] = 0.1
    source[3, 3, 2] = 1.0
    assert transform_pose(source, 4).valid.tolist() == [True, False, False, False]
    with pytest.raises(ValueError, match="synchronized"):
        transform_pose(source, 3)


def test_identifies_palm_relative_motion_and_excludes_world_only_motion(tmp_path):
    count = 21
    record = recording(count)
    record.hand.position[:, 0] = np.linspace(0.0, 0.2, count)
    hand_angles = np.linspace(0.0, 90.0, count)[:, None]
    record.hand.rotation[:] = Rotation.from_euler("z", hand_angles, degrees=True).as_matrix()
    obj = record.objects["object"]
    relative_pos = np.tile([0.05, 0, 0], (count, 1))
    obj.position[:] = record.hand.position + (record.hand.rotation @ relative_pos[..., None])[..., 0]
    obj.rotation[:] = record.hand.rotation
    frames = next(windows(count, record.fps, LIMITS))
    path = tmp_path / "segment.npz"

    evidence = export_segment(record, frames, path)
    result = classify_window(record, evidence, frames, LIMITS)
    assert result["status"] == "needs_review"
    assert result["measurements"]["world_translation_m"] > 0.1

    relative_pos[:, 1] = np.linspace(0.0, 0.045, count)
    obj.position[:] = record.hand.position + (record.hand.rotation @ relative_pos[..., None])[..., 0]
    evidence = export_segment(record, frames, path)
    assert classify_window(record, evidence, frames, LIMITS)["skill_id"] == "S5"

    obj.rotation[:] = record.hand.rotation @ Rotation.from_euler(
        "z", np.linspace(0.0, 75.0, count)[:, None], degrees=True,
    ).as_matrix()
    evidence = export_segment(record, frames, path)
    assert classify_window(record, evidence, frames, LIMITS)["skill_id"] == "S6"
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["source_frame"], np.arange(count))
        np.testing.assert_allclose(data["hand_relative_object_pos_m"][:, 0], relative_pos, atol=1e-10)


def test_nut_twisting_grip_condition_requires_review():
    record = recording()
    record.notes["task_id"] = 11
    record.objects["support"] = record.objects["object"]
    result = classify_window(record, {}, slice(0, 21), LIMITS)
    assert result["status"] == "needs_review"
    assert "skill_id" not in result
    assert result["review_skill_ids"] == ["S6", "S7"]
