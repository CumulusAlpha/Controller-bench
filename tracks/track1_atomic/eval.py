"""Evaluate an S0 controller on Track 1 (Atomic Skill) using UniLab[Motrix]."""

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
from controller_bench.metrics.reporting import aggregate_track1
from controller_bench.runners.s0_runner import S0Runner


class Track1Evaluator(BaseTrackEvaluator):
    track_id = TrackId.TRACK1_ATOMIC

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
        report["summary"] = aggregate_track1(results)
        report["episodes"] = [r.model_dump(mode="json") for r in results]
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate S0 controller on Track 1 (Atomic Skill).")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "data/processed/track1_atomic/dataset.json")
    parser.add_argument("--controller", type=str, default="hold", help="Built-in controller: hold | reactive")
    parser.add_argument("--socket", type=str, default=None, help="Unix socket path for out-of-process S0 worker")
    parser.add_argument("--backend", type=str, default="motrix", help="UniLab backend (default: motrix)")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument(
        "--physics-hz", type=int, help="Override physics rate, retaining the task evaluation clock"
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs/track1_atomic")
    args = parser.parse_args()

    _, episodes = BaseDatasetBuilder.load_dataset(args.dataset)
    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]

    controller = build_builtin_controller(args.controller, socket_path=args.socket)
    evaluator = Track1Evaluator()
    try:
        report = evaluator.evaluate(
            episodes,
            controller,
            backend_type=args.backend,
            physics_hz=args.physics_hz,
            max_steps=args.max_steps,
        )
    finally:
        controller.close()

    json_p, md_p = evaluator.save_report(report, args.output_dir, prefix=f"track1_{controller.manifest.name}")
    print(f"[Track 1 Eval] Overall: {report['summary']['overall']}")
    print(f"[Track 1 Eval] Reports: {json_p} | {md_p}")


if __name__ == "__main__":
    main()
