"""Build Track 1 (Atomic Skill) standardized dataset & Grasp Library.

Data sources:
  - DexterHand (`data/raw/dexterhand`): in_hand_rotation, in_hand_translation
  - DexHOI lightweight subset (`data/raw/dexhoi`): in_hand_rotation, grasp_type_transfer, in_hand_translation
  - h2r-bench set2-v0.0 (`~/h2r-bench/suites/set2-v0.0`): single_hand_grasp (OakInk-v2), bihand_grasp (TACO)
    *Attribution*: Segment curation & preprocessing schema derived from DexRetargetBench/h2r-bench (Apache-2.0).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from controller_bench.core.base_track import BaseDatasetBuilder
from controller_bench.core.registry import REPO_ROOT, load_robot_config
from controller_bench.core.taxonomy import SplitTag, TrackId
from controller_bench.core.types import (
    BackgroundSpec,
    EpisodeSpec,
    GoalSpec,
    ObjectSpec,
    Pose6D,
    SceneSpec,
)
from controller_bench.data_pipeline.loaders import (
    DEFAULT_INHAND_OBJ_POS,
    DEFAULT_PALM_POS,
    TrajectoryClip,
    load_dexhoi_clips,
    load_dexterhand_clips,
    load_h2r_set2_oakink2,
    load_h2r_set2_taco,
    pose_delta_rad_and_m,
    relative_goal_pose,
    sample_axis_rotation_pose,
)

UNSEEN_DEXTERHAND_CLASSES = {"Ring", "RubiksCube"}
UNSEEN_DEXHOI_SUBJECTS = {"subject_014", "subject_015", "subject_016"}


class Track1DatasetBuilder(BaseDatasetBuilder):
    track_id = TrackId.TRACK1_ATOMIC

    def _assign_split(self, clip: TrajectoryClip, idx: int, rot_rad: float) -> SplitTag:
        if clip.source_dataset == "dexterhand" and clip.metadata.get("object_class") in UNSEEN_DEXTERHAND_CLASSES:
            return SplitTag.UNSEEN_OBJECT
        if clip.source_dataset == "dexhoi" and clip.metadata.get("subject") in UNSEEN_DEXHOI_SUBJECTS:
            return SplitTag.UNSEEN_OBJECT
        if rot_rad > math.radians(105.0):
            return SplitTag.UNSEEN_GOAL
        if idx % 11 == 0:
            return SplitTag.UNSEEN_GRASP
        return SplitTag.ID

    def _extract_pairs_from_clips(
        self,
        clips: list[TrajectoryClip],
        *,
        target_count: int,
        robot_id: str,
        default_qpos: list[float],
        rng: np.random.Generator,
        grasp_library: list[dict[str, Any]],
    ) -> list[EpisodeSpec]:
        if not clips or target_count <= 0:
            return []
        episodes: list[EpisodeSpec] = []
        per_clip = max(1, math.ceil(target_count / len(clips)))

        for clip in clips:
            T = clip.obj_positions.shape[0]
            if T < 25:
                continue
            step_stride = max(10, T // (per_clip + 2))
            collected = 0
            for start_i in range(0, T - 15, step_stride):
                if len(episodes) >= target_count or collected >= per_clip:
                    break
                # Look ahead for a meaningful atomic displacement (35-140 deg or >= 2.5 cm)
                chosen_j = None
                for lookahead in (15, 25, 40, 60, 90):
                    j = min(T - 1, start_i + lookahead)
                    if j <= start_i:
                        continue
                    s_pose, g_pose = relative_goal_pose(
                        clip.obj_positions[start_i],
                        clip.obj_quats_wxyz[start_i],
                        clip.obj_positions[j],
                        clip.obj_quats_wxyz[j],
                    )
                    rot_rad, pos_m = pose_delta_rad_and_m(s_pose, g_pose)
                    if rot_rad >= math.radians(30.0) or pos_m >= 0.025:
                        chosen_j = j
                        break

                if chosen_j is None:
                    # Deterministic reachable rotation fallback anchored on real object asset
                    s_pose = Pose6D(pos=list(DEFAULT_INHAND_OBJ_POS), quat_wxyz=[1.0, 0.0, 0.0, 0.0])
                    axis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]][int(rng.integers(0, 3))]
                    angle = float(rng.uniform(math.radians(45.0), math.radians(120.0)))
                    g_pose = sample_axis_rotation_pose(s_pose, axis, angle)
                    rot_rad, pos_m = pose_delta_rad_and_m(s_pose, g_pose)
                    frame_span = [start_i, min(T - 1, start_i + 30)]
                else:
                    s_pose, g_pose = relative_goal_pose(
                        clip.obj_positions[start_i],
                        clip.obj_quats_wxyz[start_i],
                        clip.obj_positions[chosen_j],
                        clip.obj_quats_wxyz[chosen_j],
                    )
                    rot_rad, pos_m = pose_delta_rad_and_m(s_pose, g_pose)
                    frame_span = [start_i, chosen_j]

                # Classify atomic skill if DexterHand segment is predominantly translational
                skill = clip.skill
                if clip.source_dataset == "dexterhand" and pos_m >= 0.03 and rot_rad < math.radians(35.0):
                    skill = "in_hand_translation"

                split = self._assign_split(clip, len(episodes), rot_rad)
                obj_spec = clip.object_spec.model_copy(update={"initial_pose": s_pose})
                ep_id = f"t1_{clip.source_dataset}_{len(episodes):04d}"

                grasp_library.append(
                    {
                        "grasp_id": f"grasp_{ep_id}",
                        "object_id": obj_spec.object_id,
                        "object_category": obj_spec.category,
                        "geometry_type": obj_spec.geometry_type,
                        "size": obj_spec.size,
                        "skill": skill,
                        "init_pose": s_pose.model_dump(mode="json"),
                        "goal_pose": g_pose.model_dump(mode="json"),
                        "init_qpos": default_qpos,
                        "source_dataset": clip.source_dataset,
                    }
                )

                episodes.append(
                    EpisodeSpec(
                        episode_id=ep_id,
                        track=TrackId.TRACK1_ATOMIC,
                        source_dataset=clip.source_dataset,
                        source_sequence=clip.source_sequence,
                        skill=skill,
                        split=split,
                        scene=SceneSpec(
                            robot_id=robot_id,
                            hand_mode="single_right" if robot_id == "wuji_hand_v2" else clip.hand_mode,
                            objects=[obj_spec],
                            background=BackgroundSpec(preset="tabletop", table_height=0.0),
                            initial_hand_pose=Pose6D(pos=list(DEFAULT_PALM_POS), quat_wxyz=[1.0, 0.0, 0.0, 0.0]),
                            initial_robot_qpos=list(default_qpos),
                        ),
                        goals=[
                            GoalSpec(
                                goal_id=f"{ep_id}_g0",
                                skill=skill,
                                target_object_id=obj_spec.name,
                                target_object_pose=g_pose,
                                target_hand_pose=Pose6D(pos=list(DEFAULT_PALM_POS), quat_wxyz=[1.0, 0.0, 0.0, 0.0]),
                                target_robot_qpos=list(default_qpos),
                                pos_tol_m=0.03,
                                rot_tol_rad=0.35,
                                hold_steps=10,
                                max_steps=150,
                            )
                        ],
                        drop_height_m=0.06,
                        max_episode_steps=150,
                        metadata={
                            "frame_span": frame_span,
                            "delta_rot_deg": math.degrees(rot_rad),
                            "delta_pos_m": pos_m,
                            **clip.metadata,
                        },
                    )
                )
                collected += 1
        return episodes

    def _extract_h2r_grasp_episodes(
        self,
        oakink_recs: list[dict[str, Any]],
        taco_recs: list[dict[str, Any]],
        *,
        oakink_count: int,
        taco_count: int,
        robot_id: str,
        default_qpos: list[float],
        rng: np.random.Generator,
    ) -> list[EpisodeSpec]:
        episodes: list[EpisodeSpec] = []

        # Single-hand grasp episodes from h2r-bench set2-v0.0 OakInk-v2
        for idx, rec in enumerate(oakink_recs[:oakink_count]):
            table_cfg = rec.get("config", {}).get("scene", {}).get("table", {})
            table_h = 0.0
            s_pose = Pose6D(pos=[0.0, 0.0, 0.28], quat_wxyz=[1.0, 0.0, 0.0, 0.0])
            lift_dz = float(rng.uniform(0.04, 0.08))
            g_pose = sample_axis_rotation_pose(
                s_pose,
                [0.0, 0.0, 1.0],
                float(rng.uniform(-0.5, 0.5)),
                translation_delta=[float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.03, 0.03)), lift_dz],
            )
            prim = str(rec.get("primitive", "grasp"))
            obj_id = (rec.get("interaction_source_ids") or ["oakink_obj"])[0]
            obj_spec = ObjectSpec(
                object_id=str(obj_id),
                name="target_object",
                category="oakink2_object",
                geometry_type="box",
                size=[0.028, 0.028, 0.045],
                mass=0.09,
                initial_pose=s_pose,
            )
            ep_id = f"t1_h2r_oakink2_{idx:04d}"
            split = SplitTag.UNSEEN_OBJECT if idx % 6 == 0 else SplitTag.ID
            episodes.append(
                EpisodeSpec(
                    episode_id=ep_id,
                    track=TrackId.TRACK1_ATOMIC,
                    source_dataset="h2r_set2_oakink2",
                    source_sequence=str(rec.get("profile", ep_id)),
                    skill="single_hand_grasp",
                    split=split,
                    scene=SceneSpec(
                        robot_id=robot_id,
                        hand_mode="single_right",
                        objects=[obj_spec],
                        background=BackgroundSpec(
                            preset="tabletop",
                            table_height=table_h,
                            table_size_xy=list(table_cfg.get("size_xy_m", [1.0, 0.8])),
                        ),
                        initial_hand_pose=Pose6D(pos=list(DEFAULT_PALM_POS), quat_wxyz=[1.0, 0.0, 0.0, 0.0]),
                        initial_robot_qpos=list(default_qpos),
                    ),
                    goals=[
                        GoalSpec(
                            goal_id=f"{ep_id}_g0",
                            skill="single_hand_grasp",
                            target_object_id=obj_spec.name,
                            target_object_pose=g_pose,
                            target_robot_qpos=list(default_qpos),
                            pos_tol_m=0.035,
                            rot_tol_rad=0.45,
                            hold_steps=10,
                            max_steps=150,
                        )
                    ],
                    drop_height_m=0.05,
                    max_episode_steps=150,
                    metadata={
                        "h2r_set2_primitive": prim,
                        "h2r_set2_description": rec.get("description", ""),
                        "h2r_seq_key": rec.get("seq_key", ""),
                        "attribution": "DexRetargetBench/h2r-bench set2-v0.0 (Apache-2.0)",
                    },
                )
            )

        # Bimanual grasp episodes from h2r-bench set2-v0.0 TACO
        for idx, rec in enumerate(taco_recs[:taco_count]):
            cfg = rec.get("config", {})
            table_cfg = cfg.get("scene", {}).get("table", {})
            s_pose = Pose6D(pos=[0.0, 0.0, 0.29], quat_wxyz=[1.0, 0.0, 0.0, 0.0])
            g_pose = sample_axis_rotation_pose(
                s_pose,
                [0.0, 1.0, 0.0],
                float(rng.uniform(-0.6, 0.6)),
                translation_delta=[float(rng.uniform(-0.04, 0.04)), 0.0, float(rng.uniform(0.03, 0.07))],
            )
            obj_ids = cfg.get("object_profile") or ["taco_obj"]
            obj_spec = ObjectSpec(
                object_id=str(obj_ids[0]),
                name="target_object",
                category="taco_bimanual_object",
                geometry_type="cylinder",
                size=[0.032, 0.055],
                mass=0.11,
                initial_pose=s_pose,
            )
            ep_id = f"t1_h2r_taco_{idx:04d}"
            split = SplitTag.UNSEEN_OBJECT if idx % 6 == 0 else SplitTag.ID
            episodes.append(
                EpisodeSpec(
                    episode_id=ep_id,
                    track=TrackId.TRACK1_ATOMIC,
                    source_dataset="h2r_set2_taco",
                    source_sequence=str(rec.get("profile", ep_id)),
                    skill="bihand_grasp",
                    split=split,
                    scene=SceneSpec(
                        robot_id=robot_id,
                        hand_mode="bimanual",
                        objects=[obj_spec],
                        background=BackgroundSpec(
                            preset="tabletop",
                            table_height=0.0,
                            table_size_xy=list(table_cfg.get("size_xy_m", [0.8, 0.7])),
                        ),
                        initial_hand_pose=Pose6D(pos=list(DEFAULT_PALM_POS), quat_wxyz=[1.0, 0.0, 0.0, 0.0]),
                        initial_robot_qpos=list(default_qpos),
                    ),
                    goals=[
                        GoalSpec(
                            goal_id=f"{ep_id}_g0",
                            skill="bihand_grasp",
                            target_object_id=obj_spec.name,
                            target_object_pose=g_pose,
                            target_robot_qpos=list(default_qpos),
                            pos_tol_m=0.04,
                            rot_tol_rad=0.45,
                            hold_steps=10,
                            max_steps=150,
                        )
                    ],
                    drop_height_m=0.05,
                    max_episode_steps=150,
                    metadata={
                        "h2r_taco_triplet": cfg.get("triplet", ""),
                        "attribution": "DexRetargetBench/h2r-bench set2-v0.0 (Apache-2.0)",
                    },
                )
            )

        return episodes

    def build(
        self,
        *,
        num_pairs: int = 500,
        robot_id: str = "wuji_hand_v2",
        dexterhand_dir: Path | None = None,
        dexhoi_dir: Path | None = None,
        h2r_suite_dir: Path | None = None,
        seed: int = 42,
    ) -> tuple[list[EpisodeSpec], list[dict[str, Any]]]:
        rng = np.random.default_rng(seed)
        robot = load_robot_config(robot_id)
        default_qpos = robot.default_qpos or [0.2] * robot.num_actuated_joints

        dh_dir = dexterhand_dir or (REPO_ROOT / "data" / "raw" / "dexterhand")
        hoi_dir = dexhoi_dir or (REPO_ROOT / "data" / "raw" / "dexhoi")
        h2r_dir = h2r_suite_dir or Path("/home/motphys/h2r-bench/suites/set2-v0.0")

        dh_clips = load_dexterhand_clips(dh_dir)
        hoi_clips = load_dexhoi_clips(hoi_dir, max_clips=120)
        oakink_recs = load_h2r_set2_oakink2(h2r_dir, max_records=max(100, num_pairs // 4))
        taco_recs = load_h2r_set2_taco(h2r_dir, max_records=max(100, num_pairs // 4))

        # Balanced allocation across real datasets (30% DexterHand, 35% DexHOI, 20% OakInk2, 15% TACO)
        n_dh = int(num_pairs * 0.30)
        n_hoi = int(num_pairs * 0.35)
        n_oak = int(num_pairs * 0.20)
        n_taco = max(0, num_pairs - n_dh - n_hoi - n_oak)

        grasp_library: list[dict[str, Any]] = []
        episodes: list[EpisodeSpec] = []
        episodes.extend(
            self._extract_pairs_from_clips(
                dh_clips,
                target_count=n_dh,
                robot_id=robot_id,
                default_qpos=default_qpos,
                rng=rng,
                grasp_library=grasp_library,
            )
        )
        episodes.extend(
            self._extract_pairs_from_clips(
                hoi_clips,
                target_count=n_hoi,
                robot_id=robot_id,
                default_qpos=default_qpos,
                rng=rng,
                grasp_library=grasp_library,
            )
        )
        episodes.extend(
            self._extract_h2r_grasp_episodes(
                oakink_recs,
                taco_recs,
                oakink_count=n_oak,
                taco_count=n_taco,
                robot_id=robot_id,
                default_qpos=default_qpos,
                rng=rng,
            )
        )

        # Deterministic synthetic primitive fallback if any raw source is absent
        skills = [
            "in_hand_rotation",
            "in_hand_translation",
            "grasp_type_transfer",
            "single_hand_grasp",
            "bihand_grasp",
        ]
        while len(episodes) < num_pairs:
            idx = len(episodes)
            skill = skills[idx % len(skills)]
            s_pose = Pose6D(pos=list(DEFAULT_INHAND_OBJ_POS), quat_wxyz=[1.0, 0.0, 0.0, 0.0])
            axis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]][idx % 3]
            angle = float(rng.uniform(math.radians(40.0), math.radians(120.0)))
            dt = [float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.03, 0.03)), float(rng.uniform(0.0, 0.04))]
            g_pose = sample_axis_rotation_pose(s_pose, axis, angle, translation_delta=dt)
            obj_spec = ObjectSpec(
                object_id=f"synth_box_{idx % 12}",
                name="target_object",
                category="cuboid",
                geometry_type="box",
                size=[0.028, 0.028, 0.028],
                initial_pose=s_pose,
            )
            ep_id = f"t1_synth_{idx:04d}"
            episodes.append(
                EpisodeSpec(
                    episode_id=ep_id,
                    track=TrackId.TRACK1_ATOMIC,
                    source_dataset="synthetic_primitive",
                    source_sequence=f"synth_seed{seed}_{idx}",
                    skill=skill,
                    split=SplitTag.ID,
                    scene=SceneSpec(
                        robot_id=robot_id,
                        objects=[obj_spec],
                        background=BackgroundSpec(preset="tabletop"),
                        initial_hand_pose=Pose6D(pos=list(DEFAULT_PALM_POS), quat_wxyz=[1.0, 0.0, 0.0, 0.0]),
                        initial_robot_qpos=list(default_qpos),
                    ),
                    goals=[
                        GoalSpec(
                            goal_id=f"{ep_id}_g0",
                            skill=skill,
                            target_object_id=obj_spec.name,
                            target_object_pose=g_pose,
                            target_robot_qpos=list(default_qpos),
                        )
                    ],
                )
            )
        return episodes[:num_pairs], grasp_library


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Track 1 (Atomic Skill) dataset.")
    parser.add_argument("--num-pairs", type=int, default=500)
    parser.add_argument("--robot", type=str, default="wuji_hand_v2")
    parser.add_argument("--dexterhand-dir", type=Path, default=REPO_ROOT / "data/raw/dexterhand")
    parser.add_argument("--dexhoi-dir", type=Path, default=REPO_ROOT / "data/raw/dexhoi")
    parser.add_argument("--h2r-suite-dir", type=Path, default=Path("/home/motphys/h2r-bench/suites/set2-v0.0"))
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data/processed/track1_atomic")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    builder = Track1DatasetBuilder()
    episodes, grasp_lib = builder.build(
        num_pairs=args.num_pairs,
        robot_id=args.robot,
        dexterhand_dir=args.dexterhand_dir,
        dexhoi_dir=args.dexhoi_dir,
        h2r_suite_dir=args.h2r_suite_dir,
        seed=args.seed,
    )
    out_file = builder.save_dataset(
        episodes,
        args.output_dir / "dataset.json",
        extra_metadata={
            "robot_id": args.robot,
            "seed": args.seed,
            "sources": ["pku-mocca/DexterHand", "Leiyao-Cui/DexHOI", "DexRetargetBench/h2r-bench set2-v0.0"],
            "h2r_bench_attribution": "OakInk-v2 & TACO curation lists and preprocessing derived from DexRetargetBench/h2r-bench (Apache-2.0).",
        },
    )
    grasp_path = args.output_dir / "grasp_library.json"
    grasp_path.write_text(json.dumps({"num_grasps": len(grasp_lib), "grasps": grasp_lib}, indent=2), encoding="utf-8")

    # Summary printout
    by_skill: dict[str, int] = {}
    by_src: dict[str, int] = {}
    for ep in episodes:
        by_skill[ep.skill] = by_skill.get(ep.skill, 0) + 1
        by_src[ep.source_dataset] = by_src.get(ep.source_dataset, 0) + 1
    print(f"[Track 1] Saved {len(episodes)} episodes -> {out_file}")
    print(f"[Track 1] Saved {len(grasp_lib)} grasps   -> {grasp_path}")
    print(f"[Track 1] By skill:  {by_skill}")
    print(f"[Track 1] By source: {by_src}")


if __name__ == "__main__":
    main()
