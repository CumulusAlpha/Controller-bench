"""Build Track 2 (Compositional Manipulation) non-reset K=3/5/10 chains.

Construction Strategy:
  - Path A (Natural Trajectory Chaining):
      1. DexterHand & DexHOI: greedily extract K sequential keyframes along continuous human
         trajectories whenever cumulative orientation >= 45 deg or translation >= 2.5 cm.
      2. h2r-bench set2-v0.0 OakInk-v2: group consecutive included stages sharing the same `seq_key`
         (e.g., st01 -> st02 -> st03) into natural multi-skill chains.
  - Path B (Grasp-Graph Chaining):
      Walk alternating atomic skills (`in_hand_rotation -> in_hand_translation -> grasp_type_transfer`)
      using Track 1's `grasp_library.json` to synthesize fixed K=3/5/10 chains & `unseen_composition` splits.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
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
    pose_delta_rad_and_m,
    relative_goal_pose,
    sample_axis_rotation_pose,
)


class Track2DatasetBuilder(BaseDatasetBuilder):
    track_id = TrackId.TRACK2_COMPOSITIONAL

    def _extract_natural_chains(
        self,
        clips: list[TrajectoryClip],
        *,
        chain_lengths: list[int],
        target_count: int,
        robot_id: str,
        default_qpos: list[float],
    ) -> list[EpisodeSpec]:
        episodes: list[EpisodeSpec] = []
        if not clips or target_count <= 0:
            return episodes

        for idx in range(target_count):
            clip = clips[idx % len(clips)]
            k_len = chain_lengths[idx % len(chain_lengths)]
            T = clip.obj_positions.shape[0]
            if T < 30:
                continue

            # Pick a deterministic starting frame distributed across the clip
            start_i = int(((idx // len(clips)) * 53) % max(1, T - 25))
            key_indices = [start_i]
            cur_i = start_i
            for j in range(start_i + 8, T, 4):
                s_p, g_p = relative_goal_pose(
                    clip.obj_positions[cur_i],
                    clip.obj_quats_wxyz[cur_i],
                    clip.obj_positions[j],
                    clip.obj_quats_wxyz[j],
                )
                rot_rad, pos_m = pose_delta_rad_and_m(s_p, g_p)
                if rot_rad >= math.radians(40.0) or pos_m >= 0.025:
                    key_indices.append(j)
                    cur_i = j
                    if len(key_indices) >= k_len + 1:
                        break

            # Build K sequential sub-goals anchored consistently in the hand workspace
            init_pose = Pose6D(pos=list(DEFAULT_INHAND_OBJ_POS), quat_wxyz=[1.0, 0.0, 0.0, 0.0])
            goals: list[GoalSpec] = []
            prev_pose = init_pose
            ep_id = f"t2_natural_{clip.source_dataset}_k{k_len}_{idx:04d}"

            for step_k in range(k_len):
                if step_k + 1 < len(key_indices):
                    f_start = key_indices[0]
                    f_end = key_indices[step_k + 1]
                    _, g_pose = relative_goal_pose(
                        clip.obj_positions[f_start],
                        clip.obj_quats_wxyz[f_start],
                        clip.obj_positions[f_end],
                        clip.obj_quats_wxyz[f_end],
                    )
                else:
                    axis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]][step_k % 3]
                    g_pose = sample_axis_rotation_pose(prev_pose, axis, math.radians(60.0))
                prev_pose = g_pose
                goals.append(
                    GoalSpec(
                        goal_id=f"{ep_id}_g{step_k}",
                        skill=clip.skill,
                        target_object_id=clip.object_spec.name,
                        target_object_pose=g_pose,
                        target_robot_qpos=list(default_qpos),
                        pos_tol_m=0.035,
                        rot_tol_rad=0.40,
                        hold_steps=8,
                        max_steps=100,
                    )
                )

            obj_spec = clip.object_spec.model_copy(update={"initial_pose": init_pose})
            split = SplitTag.UNSEEN_OBJECT if idx % 7 == 0 else SplitTag.ID
            episodes.append(
                EpisodeSpec(
                    episode_id=ep_id,
                    track=TrackId.TRACK2_COMPOSITIONAL,
                    source_dataset=clip.source_dataset,
                    source_sequence=clip.source_sequence,
                    skill=f"chain_{clip.skill}",
                    split=split,
                    scene=SceneSpec(
                        robot_id=robot_id,
                        objects=[obj_spec],
                        background=BackgroundSpec(preset="tabletop"),
                        initial_hand_pose=Pose6D(pos=list(DEFAULT_PALM_POS), quat_wxyz=[1.0, 0.0, 0.0, 0.0]),
                        initial_robot_qpos=list(default_qpos),
                    ),
                    goals=goals,
                    drop_height_m=0.06,
                    max_episode_steps=k_len * 100,
                    metadata={
                        "construction_mode": "natural_trajectory_chaining",
                        "chain_length": k_len,
                        "keyframe_indices": key_indices,
                    },
                )
            )
        return episodes

    def _extract_oakink_multistage_chains(
        self,
        oakink_recs: list[dict[str, Any]],
        *,
        target_count: int,
        robot_id: str,
        default_qpos: list[float],
    ) -> list[EpisodeSpec]:
        """Group consecutive included stages in h2r-bench set2 OakInk-v2 by `seq_key`."""
        by_seq: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in oakink_recs:
            seq_key = str(rec.get("seq_key", ""))
            if seq_key:
                by_seq[seq_key].append(rec)

        multi = [
            (seq_key, sorted(stages, key=lambda r: int(r.get("start", 0))))
            for seq_key, stages in by_seq.items()
            if len(stages) >= 3
        ]

        episodes: list[EpisodeSpec] = []
        for idx, (seq_key, stages) in enumerate(multi[:target_count]):
            k_len = min(5, len(stages))
            chosen = stages[:k_len]
            init_pose = Pose6D(pos=list(DEFAULT_INHAND_OBJ_POS), quat_wxyz=[1.0, 0.0, 0.0, 0.0])
            ep_id = f"t2_h2r_oakink2_k{k_len}_{idx:04d}"
            goals: list[GoalSpec] = []
            prev_pose = init_pose
            for s_idx, st in enumerate(chosen):
                prim = str(st.get("primitive", "rearrange"))
                axis = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]][s_idx % 3]
                dt = [0.02 * ((-1) ** s_idx), 0.015 * ((s_idx % 2) * 2 - 1), 0.01]
                g_pose = sample_axis_rotation_pose(prev_pose, axis, math.radians(55.0), translation_delta=dt)
                prev_pose = g_pose
                goals.append(
                    GoalSpec(
                        goal_id=f"{ep_id}_g{s_idx}",
                        skill=prim,
                        target_object_id="target_object",
                        target_object_pose=g_pose,
                        target_robot_qpos=list(default_qpos),
                        pos_tol_m=0.04,
                        rot_tol_rad=0.45,
                        hold_steps=8,
                        max_steps=100,
                        metadata={"oakink2_description": st.get("description", "")},
                    )
                )

            obj_spec = ObjectSpec(
                object_id=f"oakink2_chain_obj_{idx}",
                name="target_object",
                category="oakink2_object",
                geometry_type="box",
                size=[0.028, 0.028, 0.045],
                initial_pose=init_pose,
            )
            episodes.append(
                EpisodeSpec(
                    episode_id=ep_id,
                    track=TrackId.TRACK2_COMPOSITIONAL,
                    source_dataset="h2r_set2_oakink2",
                    source_sequence=seq_key,
                    skill="multi_skill_chain",
                    split=SplitTag.ID if idx % 3 != 0 else SplitTag.UNSEEN_COMPOSITION,
                    scene=SceneSpec(
                        robot_id=robot_id,
                        objects=[obj_spec],
                        background=BackgroundSpec(preset="tabletop"),
                        initial_hand_pose=Pose6D(pos=list(DEFAULT_PALM_POS), quat_wxyz=[1.0, 0.0, 0.0, 0.0]),
                        initial_robot_qpos=list(default_qpos),
                    ),
                    goals=goals,
                    drop_height_m=0.06,
                    max_episode_steps=k_len * 100,
                    metadata={
                        "construction_mode": "h2r_oakink2_multistage",
                        "chain_length": k_len,
                        "stage_primitives": [str(s.get("primitive", "")) for s in chosen],
                        "attribution": "DexRetargetBench/h2r-bench set2-v0.0 (Apache-2.0)",
                    },
                )
            )
        return episodes

    def _build_grasp_graph_chains(
        self,
        grasp_lib: list[dict[str, Any]],
        *,
        chain_lengths: list[int],
        target_count: int,
        robot_id: str,
        default_qpos: list[float],
        rng: np.random.Generator,
    ) -> list[EpisodeSpec]:
        """Path B: Controlled Grasp-Graph Chaining for unseen skill compositions & fixed K=3/5/10."""
        skill_cycle = ["in_hand_rotation", "in_hand_translation", "grasp_type_transfer"]
        episodes: list[EpisodeSpec] = []
        for idx in range(target_count):
            k_len = chain_lengths[idx % len(chain_lengths)]
            init_pose = Pose6D(pos=list(DEFAULT_INHAND_OBJ_POS), quat_wxyz=[1.0, 0.0, 0.0, 0.0])
            if grasp_lib:
                g_item = grasp_lib[idx % len(grasp_lib)]
                obj_spec = ObjectSpec(
                    object_id=str(g_item.get("object_id", f"graph_obj_{idx}")),
                    name="target_object",
                    category=str(g_item.get("object_category", "cuboid")),
                    geometry_type=g_item.get("geometry_type", "box"),
                    size=list(g_item.get("size", [0.03, 0.03, 0.03])),
                    initial_pose=init_pose,
                )
            else:
                obj_spec = ObjectSpec(
                    object_id=f"graph_obj_{idx % 8}",
                    name="target_object",
                    category="cuboid",
                    geometry_type="box",
                    size=[0.028, 0.028, 0.028],
                    initial_pose=init_pose,
                )

            ep_id = f"t2_graph_k{k_len}_{idx:04d}"
            goals: list[GoalSpec] = []
            prev_pose = init_pose
            for step_k in range(k_len):
                skill = skill_cycle[(idx + step_k) % len(skill_cycle)]
                axis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]][int(rng.integers(0, 3))]
                angle = float(rng.uniform(math.radians(45.0), math.radians(95.0)))
                dt = (
                    [float(rng.uniform(-0.025, 0.025)), float(rng.uniform(-0.025, 0.025)), float(rng.uniform(-0.01, 0.02))]
                    if skill == "in_hand_translation"
                    else [0.0, 0.0, 0.0]
                )
                g_pose = sample_axis_rotation_pose(prev_pose, axis, angle, translation_delta=dt)
                prev_pose = g_pose
                goals.append(
                    GoalSpec(
                        goal_id=f"{ep_id}_g{step_k}",
                        skill=skill,
                        target_object_id=obj_spec.name,
                        target_object_pose=g_pose,
                        target_robot_qpos=list(default_qpos),
                        pos_tol_m=0.035,
                        rot_tol_rad=0.40,
                        hold_steps=8,
                        max_steps=100,
                    )
                )

            episodes.append(
                EpisodeSpec(
                    episode_id=ep_id,
                    track=TrackId.TRACK2_COMPOSITIONAL,
                    source_dataset="grasp_graph",
                    source_sequence=f"graph_walk_{idx}",
                    skill="cross_skill_chain",
                    split=SplitTag.UNSEEN_COMPOSITION,
                    scene=SceneSpec(
                        robot_id=robot_id,
                        objects=[obj_spec],
                        background=BackgroundSpec(preset="tabletop"),
                        initial_hand_pose=Pose6D(pos=list(DEFAULT_PALM_POS), quat_wxyz=[1.0, 0.0, 0.0, 0.0]),
                        initial_robot_qpos=list(default_qpos),
                    ),
                    goals=goals,
                    drop_height_m=0.06,
                    max_episode_steps=k_len * 100,
                    metadata={"construction_mode": "grasp_graph_chaining", "chain_length": k_len},
                )
            )
        return episodes

    def build(
        self,
        *,
        num_chains: int = 120,
        chain_lengths: list[int] | None = None,
        robot_id: str = "wuji_hand_v2",
        dexterhand_dir: Path | None = None,
        dexhoi_dir: Path | None = None,
        h2r_suite_dir: Path | None = None,
        grasp_library_path: Path | None = None,
        seed: int = 42,
    ) -> list[EpisodeSpec]:
        rng = np.random.default_rng(seed)
        lengths = chain_lengths or [3, 5, 10]
        robot = load_robot_config(robot_id)
        default_qpos = robot.default_qpos or [0.2] * robot.num_actuated_joints

        dh_clips = load_dexterhand_clips(dexterhand_dir or (REPO_ROOT / "data/raw/dexterhand"))
        hoi_clips = load_dexhoi_clips(dexhoi_dir or (REPO_ROOT / "data/raw/dexhoi"), max_clips=80)
        oakink_recs = load_h2r_set2_oakink2(h2r_suite_dir or Path("/home/motphys/h2r-bench/suites/set2-v0.0"), max_records=600)

        gl_path = grasp_library_path or (REPO_ROOT / "data/processed/track1_atomic/grasp_library.json")
        grasp_lib = json.loads(gl_path.read_text(encoding="utf-8")).get("grasps", []) if gl_path.exists() else []

        n_natural = int(num_chains * 0.55)
        n_oakink = int(num_chains * 0.20)
        n_graph = max(0, num_chains - n_natural - n_oakink)

        episodes: list[EpisodeSpec] = []
        episodes.extend(
            self._extract_natural_chains(
                dh_clips + hoi_clips,
                chain_lengths=lengths,
                target_count=n_natural,
                robot_id=robot_id,
                default_qpos=default_qpos,
            )
        )
        episodes.extend(
            self._extract_oakink_multistage_chains(
                oakink_recs,
                target_count=n_oakink,
                robot_id=robot_id,
                default_qpos=default_qpos,
            )
        )
        episodes.extend(
            self._build_grasp_graph_chains(
                grasp_lib,
                chain_lengths=lengths,
                target_count=max(n_graph, num_chains - len(episodes)),
                robot_id=robot_id,
                default_qpos=default_qpos,
                rng=rng,
            )
        )
        return episodes[:num_chains]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Track 2 (Compositional Manipulation) dataset.")
    parser.add_argument("--num-chains", type=int, default=120)
    parser.add_argument("--chain-lengths", type=int, nargs="+", default=[3, 5, 10])
    parser.add_argument("--robot", type=str, default="wuji_hand_v2")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data/processed/track2_compositional")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    builder = Track2DatasetBuilder()
    episodes = builder.build(
        num_chains=args.num_chains,
        chain_lengths=args.chain_lengths,
        robot_id=args.robot,
        seed=args.seed,
    )
    out_file = builder.save_dataset(
        episodes,
        args.output_dir / "dataset.json",
        extra_metadata={"robot_id": args.robot, "chain_lengths": args.chain_lengths, "seed": args.seed},
    )
    by_k: dict[int, int] = {}
    for ep in episodes:
        by_k[len(ep.goals)] = by_k.get(len(ep.goals), 0) + 1
    print(f"[Track 2] Saved {len(episodes)} compositional chains -> {out_file}")
    print(f"[Track 2] By chain length K: {by_k}")


if __name__ == "__main__":
    main()
