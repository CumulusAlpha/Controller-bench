"""CLI dispatch for explicit, trusted Python task and planner plugins."""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path

from ..adapters import BaseAgent, build_builtin_controller
from ..core.registry import REPO_ROOT
from ..core.taxonomy import TrackId
from ..tasks import list_tasks
from .task_runner import TaskDatasetBuilder, TaskEvaluator


def _dataset_dir(track: TrackId) -> Path:
    return REPO_ROOT / "datasets" / "processed" / track.value


def _parser(track: TrackId) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Task-based evaluation for {track.value}")
    parser.add_argument(
        "--task-module",
        action="append",
        default=[],
        help="Import a trusted Python task module (repeatable)",
    )
    parser.add_argument("--list-tasks", action="store_true")
    return parser


def _parse(parser: argparse.ArgumentParser, track: TrackId) -> argparse.Namespace:
    args = parser.parse_args()
    # Never import a module named by a dataset.
    for module in args.task_module:
        import_module(module)
    names = list_tasks(track)
    if args.list_tasks:
        print("\n".join(names) if names else "No tasks registered. Load a plugin with --task-module.")
        parser.exit()
    if not names:
        parser.error(f"No tasks registered for {track.value}. Specify --task-module.")
    return args


def prepare(track: TrackId) -> None:
    parser = _parser(track)
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=_dataset_dir(track))
    if track == TrackId.TRACK6_VIDEO_CONDITIONED:
        parser.add_argument("--demo-video", type=Path)
    args = _parse(parser, track)
    if args.task not in list_tasks(track):
        parser.error(f"Choose --task from {list_tasks(track)}")
    video = getattr(args, "demo_video", None)
    builder = TaskDatasetBuilder(track)
    try:
        episodes = builder.build(
            task_id=args.task,
            seed=args.seed,
            num_episodes=args.num_episodes,
            demo_video_path=str(video.resolve()) if video else None,
        )
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    path = builder.save_dataset(episodes, args.output_dir / "dataset.json")
    print(f"Saved {len(episodes)} episodes to {path}")


def evaluate(track: TrackId) -> None:
    parser = _parser(track)
    parser.add_argument("--dataset", type=Path, default=_dataset_dir(track) / "dataset.json")
    parser.add_argument("--agent", default="oracle", help="oracle or module:AgentClass")
    parser.add_argument("--controller", default="hold")
    parser.add_argument("--socket")
    parser.add_argument("--backend", default="motrix")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs" / track.value)
    args = _parse(parser, track)
    agent = None
    if args.agent != "oracle":
        module, sep, name = args.agent.partition(":")
        if not sep:
            parser.error("Use --agent oracle or --agent module:AgentClass")
        agent = getattr(import_module(module), name)()
        if not isinstance(agent, BaseAgent):
            parser.error("Agent must implement BaseAgent")

    meta, episodes = TaskDatasetBuilder.load_dataset(args.dataset)
    if meta.get("track") != track.value:
        parser.error(f"Expected a {track.value} dataset")
    if args.max_episodes is not None:
        if args.max_episodes <= 0:
            parser.error("--max-episodes must be positive")
        episodes = episodes[: args.max_episodes]

    evaluator = TaskEvaluator(track)
    controller = build_builtin_controller(args.controller, socket_path=args.socket)
    try:
        report = evaluator.evaluate(
            episodes, controller, agent=agent, backend_type=args.backend, max_steps=args.max_steps
        )
    finally:
        controller.close()
    print(report["summary"]["overall"])
    print(*evaluator.save_report(report, args.output_dir), sep="\n")
