"""Evaluate an S0 controller on Track 3 (Interactive Control & Robustness) using UniLab[Motrix]."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from controller_bench.adapters.controller_api import (
    S0Controller,
    build_builtin_controller,
)
from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.base_track import BaseDatasetBuilder, BaseTrackEvaluator
from controller_bench.core.registry import REPO_ROOT
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import EpisodeSpec
from controller_bench.metrics.reporting import aggregate_track3
from controller_bench.runners.s0_runner import S0Runner


class Track3Evaluator(BaseTrackEvaluator):
    track_id = TrackId.TRACK3_INTERACTIVE_ROBUSTNESS

    def evaluate(
        self,
        episodes: list[EpisodeSpec],
        controller: S0Controller,
        *,
        backend_type: str = "motrix",
        physics_hz: int | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        env = BaseTaskEnv(backend_type=backend_type, physics_hz=physics_hz)
        runner = S0Runner(env)
        results = []
        try:
            for ep in episodes:
                res, _ = runner.run_episode(ep, controller, max_steps_override=max_steps)
                results.append(res)
        finally:
            env.close()

        report = self.make_header(controller.manifest, self.track_id, len(results))
        report["sim_backend"] = f"unilab[{backend_type}]"
        report["summary"] = aggregate_track3(results)
        report["episodes"] = [r.model_dump(mode="json") for r in results]
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate S0 controller on Track 3 (Interactive & Robustness).")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPO_ROOT / "data/processed/track3_interactive_robustness/dataset.json",
    )
    parser.add_argument("--controller", type=str, default="hold")
    parser.add_argument("--socket", type=str, default=None)
    parser.add_argument("--backend", type=str, default="motrix")
    parser.add_argument("--sub-suite", type=str, default=None, help="Optional filter: 3A_goal_switching | 3B_external_perturbation | 3C_physics_shift")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument(
        "--physics-hz", type=int, help="Override physics rate, retaining the task evaluation clock"
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs/track3_interactive_robustness")
    args = parser.parse_args()

    _, episodes = BaseDatasetBuilder.load_dataset(args.dataset)
    if args.sub_suite:
        episodes = [ep for ep in episodes if ep.metadata.get("sub_suite") == args.sub_suite]
    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]

    controller = build_builtin_controller(args.controller, socket_path=args.socket)
    evaluator = Track3Evaluator()
    try:
        report = evaluator.evaluate(
            episodes, controller, backend_type=args.backend,
            physics_hz=args.physics_hz, max_steps=args.max_steps,
        )
    finally:
        controller.close()

    json_p, md_p = evaluator.save_report(report, args.output_dir, prefix=f"track3_{controller.manifest.name}")
    print(f"[Track 3 Eval] Overall: {report['summary']['overall']}")
    print(f"[Track 3 Eval] Reports: {json_p} | {md_p}")


if __name__ == "__main__":
    main()
