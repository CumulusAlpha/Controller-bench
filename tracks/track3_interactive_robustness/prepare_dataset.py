"""Build Track 3 (Interactive Control & Robustness) event-driven episodes from Track 1 chassis.

Sub-suites generated deterministically on top of Track 1 real/primitive episodes:
  - 3A_goal_switching: mid-episode branch (G_A -> G_B) at 50% progress / fallback step
  - 3B_external_perturbation: mid-episode impulse wrenches across [1.0, 2.0, 4.0, 6.0] N ladder
  - 3C_physics_shift: friction/mass/Kp shifts & actuator faults across severity ladder for Robustness AUC
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from controller_bench.core.base_track import BaseDatasetBuilder
from controller_bench.core.registry import REPO_ROOT
from controller_bench.core.taxonomy import SplitTag, TrackId
from controller_bench.core.types import EpisodeSpec, GoalSpec, PerturbationEvent
from controller_bench.data_pipeline.loaders import sample_axis_rotation_pose


class Track3DatasetBuilder(BaseDatasetBuilder):
    track_id = TrackId.TRACK3_INTERACTIVE_ROBUSTNESS

    def build(
        self,
        *,
        track1_dataset: Path | None = None,
        episodes_per_suite: int = 40,
        seed: int = 42,
    ) -> list[EpisodeSpec]:
        rng = np.random.default_rng(seed)
        t1_path = track1_dataset or (REPO_ROOT / "data/processed/track1_atomic/dataset.json")
        if not t1_path.exists():
            raise FileNotFoundError(
                f"Track 1 dataset not found at {t1_path}. Run `tracks/track1_atomic/prepare_dataset.py` first."
            )
        _, base_episodes = BaseDatasetBuilder.load_dataset(t1_path)
        if not base_episodes:
            raise ValueError("Track 1 dataset contains 0 episodes.")

        out: list[EpisodeSpec] = []

        # --- Sub-suite 3A: Mid-episode Dynamic Goal Switching (Steerability) ---
        switch_modes = [
            ("reverse_axis", [0.0, 0.0, -1.0], math.radians(75.0), 1.0),
            ("orthogonal_axis", [1.0, 0.0, 0.0], math.radians(85.0), 2.0),
            ("stop_and_hold", [0.0, 1.0, 0.0], math.radians(15.0), 0.5),
        ]
        for i in range(episodes_per_suite):
            src = base_episodes[i % len(base_episodes)]
            mode_name, axis, angle, severity = switch_modes[i % len(switch_modes)]
            g0 = src.goals[0]
            init_obj_pose = src.scene.objects[0].initial_pose
            switched_pose = sample_axis_rotation_pose(init_obj_pose, axis, angle)
            new_goal = GoalSpec(
                goal_id=f"t3a_{i:04d}_g_switched",
                skill=g0.skill,
                target_object_id=g0.target_object_id,
                target_object_pose=switched_pose,
                target_robot_qpos=g0.target_robot_qpos,
                pos_tol_m=g0.pos_tol_m,
                rot_tol_rad=g0.rot_tol_rad,
                hold_steps=8,
                max_steps=140,
            )
            ev = PerturbationEvent(
                event_id=f"ev_switch_{i:04d}",
                event_type="goal_switch",
                trigger_step=40,
                trigger_progress=0.5,
                duration_steps=1,
                severity=severity,
                params={"switch_mode": mode_name, "new_goal": new_goal.model_dump(mode="json")},
            )
            out.append(
                src.model_copy(
                    deep=True,
                    update={
                        "episode_id": f"t3a_switch_{i:04d}",
                        "track": TrackId.TRACK3_INTERACTIVE_ROBUSTNESS,
                        "events": [ev],
                        "max_episode_steps": 180,
                        "metadata": {
                            **src.metadata,
                            "sub_suite": "3A_goal_switching",
                            "switch_mode": mode_name,
                            "severity": severity,
                            "base_episode_id": src.episode_id,
                        },
                    },
                )
            )

        # --- Sub-suite 3B: External Force / Torque Perturbation Ladder ---
        force_ladder_n = [1.0, 2.0, 4.0, 6.0]
        for i in range(episodes_per_suite):
            src = base_episodes[(episodes_per_suite + i) % len(base_episodes)]
            mag_n = force_ladder_n[i % len(force_ladder_n)]
            direction = rng.normal(size=3)
            direction[2] = abs(direction[2]) * 0.25  # primarily lateral impulse
            direction = direction / (np.linalg.norm(direction) or 1.0)
            force_xyz = (direction * mag_n).tolist()
            torque_xyz = (rng.normal(size=3) * (0.02 * mag_n)).tolist()
            ev = PerturbationEvent(
                event_id=f"ev_force_{i:04d}",
                event_type="external_force",
                trigger_step=45,
                duration_steps=6,
                severity=mag_n,
                params={
                    "body_name": src.scene.objects[0].name,
                    "force_xyz": force_xyz,
                    "torque_xyz": torque_xyz,
                },
            )
            out.append(
                src.model_copy(
                    deep=True,
                    update={
                        "episode_id": f"t3b_wrench_{i:04d}",
                        "track": TrackId.TRACK3_INTERACTIVE_ROBUSTNESS,
                        "events": [ev],
                        "max_episode_steps": 160,
                        "metadata": {
                            **src.metadata,
                            "sub_suite": "3B_external_perturbation",
                            "force_magnitude_n": mag_n,
                            "severity": mag_n,
                            "base_episode_id": src.episode_id,
                        },
                    },
                )
            )

        # --- Sub-suite 3C: Physics Shift & Actuator Degradation Ladder ---
        shift_ladder = [
            # (severity, friction_scale, mass_scale, kp_scale)
            (0.25, 0.85, 1.20, 0.85),
            (0.50, 0.65, 1.50, 0.65),
            (0.75, 0.45, 1.80, 0.50),
            (1.00, 0.30, 2.20, 0.35),
        ]
        for i in range(episodes_per_suite):
            src = base_episodes[(2 * episodes_per_suite + i) % len(base_episodes)]
            sev, f_scale, m_scale, kp_scale = shift_ladder[i % len(shift_ladder)]
            ev_phys = PerturbationEvent(
                event_id=f"ev_phys_{i:04d}",
                event_type="physics_shift",
                trigger_step=0,
                severity=sev,
                params={
                    "friction_scale": f_scale,
                    "mass_scale": m_scale,
                    "kp_scale": kp_scale,
                },
            )
            ev_fault = PerturbationEvent(
                event_id=f"ev_fault_{i:04d}",
                event_type="actuator_fault",
                trigger_step=0,
                severity=sev,
                params={"kp_scale": kp_scale},
            )
            out.append(
                src.model_copy(
                    deep=True,
                    update={
                        "episode_id": f"t3c_phys_{i:04d}",
                        "track": TrackId.TRACK3_INTERACTIVE_ROBUSTNESS,
                        "split": SplitTag.PHYSICS_SHIFT,
                        "events": [ev_phys, ev_fault],
                        "max_episode_steps": 160,
                        "metadata": {
                            **src.metadata,
                            "sub_suite": "3C_physics_shift",
                            "friction_scale": f_scale,
                            "mass_scale": m_scale,
                            "kp_scale": kp_scale,
                            "severity": sev,
                            "base_episode_id": src.episode_id,
                        },
                    },
                )
            )

        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Track 3 (Interactive Control & Robustness) dataset.")
    parser.add_argument("--track1-dataset", type=Path, default=REPO_ROOT / "data/processed/track1_atomic/dataset.json")
    parser.add_argument("--episodes-per-suite", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data/processed/track3_interactive_robustness")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    builder = Track3DatasetBuilder()
    episodes = builder.build(
        track1_dataset=args.track1_dataset,
        episodes_per_suite=args.episodes_per_suite,
        seed=args.seed,
    )
    out_file = builder.save_dataset(
        episodes,
        args.output_dir / "dataset.json",
        extra_metadata={"episodes_per_suite": args.episodes_per_suite, "seed": args.seed},
    )
    by_suite: dict[str, int] = {}
    for ep in episodes:
        s = str(ep.metadata.get("sub_suite", "unknown"))
        by_suite[s] = by_suite.get(s, 0) + 1
    print(f"[Track 3] Saved {len(episodes)} interactive/robustness episodes -> {out_file}")
    print(f"[Track 3] By sub-suite: {by_suite}")


if __name__ == "__main__":
    main()
