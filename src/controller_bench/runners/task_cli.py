"""CLI dispatch for explicit, trusted Python task and planner plugins."""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path

from ..adapters import (
    BaseAgent,
    S0Controller,
    ToolAgent,
    ToolOptions,
    build_builtin_controller,
)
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
    if args.list_tasks:
        names = list_tasks(track)
        print("\n".join(names) if names else "No tasks registered. Load a plugin with --task-module.")
        parser.exit()
    return args


def _registered_tasks(parser: argparse.ArgumentParser, track: TrackId) -> list[str]:
    names = list_tasks(track)
    if not names:
        parser.error(f"No tasks registered for {track.value}. Specify --task-module.")
    return names


def prepare(track: TrackId) -> None:
    parser = _parser(track)
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--skip-seed", type=int, action="append", default=[],
                        help="Omit a seed from the requested range (repeatable)")
    parser.add_argument("--arm", help="Arm config ID, e.g. ur5e, kuka_iiwa_14 or flexiv_rizon4")
    parser.add_argument("--hand", help="Hand config ID (defaults to the task's mounted hand)")
    parser.add_argument("--hand-side", choices=["left", "right"])
    parser.add_argument("--hand-xy", type=float, nargs=2, metavar=("X", "Y"),
                        help="Home wrist XY in world metres. The base stays on the table.")
    parser.add_argument("--output-dir", type=Path, default=_dataset_dir(track))
    if track == TrackId.TRACK6_VIDEO_CONDITIONED:
        parser.add_argument("--demo-video", type=Path)
    args = _parse(parser, track)
    names = _registered_tasks(parser, track)
    if args.task not in names:
        parser.error(f"Choose --task from {names}")
    video = getattr(args, "demo_video", None)
    builder = TaskDatasetBuilder(track)
    try:
        episodes = builder.build(
            task_id=args.task,
            seed=args.seed,
            num_episodes=args.num_episodes,
            skip_seeds=args.skip_seed,
            arm=args.arm,
            hand=args.hand,
            hand_side=args.hand_side,
            hand_xy=tuple(args.hand_xy) if args.hand_xy else None,
            demo_video_path=str(video.resolve()) if video else None,
        )
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    path = builder.save_dataset(episodes, args.output_dir / "dataset.json")
    print(f"Saved {len(episodes)} episodes to {path}")


def _build_controller(spec: str, socket_path: str | None) -> S0Controller:
    """Load a built-in, trusted ``module:Class``, or socket controller."""
    if socket_path or ":" not in spec:
        return build_builtin_controller(spec, socket_path=socket_path)
    module_name, _, class_name = spec.partition(":")
    if not module_name or not class_name:
        raise ValueError("Use --controller hold, reactive, or module:Class")
    cls = getattr(import_module(module_name), class_name, None)
    if cls is None:
        raise ValueError(f"Controller class {class_name!r} was not found in {module_name!r}")
    controller = cls()
    if not isinstance(controller, S0Controller):
        raise TypeError(f"Controller {spec!r} must implement S0Controller")
    return controller


def evaluate(track: TrackId) -> None:
    parser = _parser(track)
    parser.add_argument("--dataset", type=Path, default=_dataset_dir(track) / "dataset.json")
    parser.add_argument("--agent", help="Trusted module:AgentClass (required for evaluation)")
    parser.add_argument("--tool-mode", choices=["s0", "ik"], help="Run an agent-driven tool loop")
    parser.add_argument("--agent-observation", choices=["proprio", "state", "vision"])
    parser.add_argument("--max-turns", type=int)
    parser.add_argument("--max-tools-per-turn", type=int)
    parser.add_argument("--max-tool-steps", type=int)
    parser.add_argument("--controller", default="hold")
    parser.add_argument("--socket")
    parser.add_argument(
        "--backend",
        help="Override the backend from configs/sim/unilab_motrix.yaml",
    )
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument(
        "--physics-hz", type=int, help="Override physics rate, retaining the task evaluation clock"
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--closed-loop", action="store_true", help="Enable periodic Agent feedback windows")
    parser.add_argument("--feedback-interval", type=int, help="Evaluation samples between feedback windows")
    parser.add_argument("--single-pass", action="store_true", help="Require one instrumented planning request")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs" / track.value)
    args = _parse(parser, track)
    if not args.agent:
        parser.error("--agent module:AgentClass is required for evaluation")
    module, sep, name = args.agent.partition(":")
    if not sep or not module or not name:
        parser.error("Use --agent module:AgentClass")

    _registered_tasks(parser, track)
    options = None
    budgets = {key: getattr(args, key) for key in ("max_turns", "max_tools_per_turn", "max_tool_steps")
               if getattr(args, key) is not None}
    if args.tool_mode:
        if args.closed_loop or args.feedback_interval is not None:
            parser.error("Tool mode cannot use fixed feedback windows")
        if args.tool_mode == "ik" and (args.socket or args.controller != "hold"):
            parser.error("IK mode does not use an S0 controller or socket")
        try:
            options = ToolOptions(args.tool_mode, args.agent_observation or "proprio", **budgets)
        except ValueError as exc:
            parser.error(str(exc))
    elif budgets or args.agent_observation:
        parser.error("Tool options require --tool-mode ik or s0")
    if args.closed_loop and args.single_pass:
        parser.error("--closed-loop and --single-pass are mutually exclusive")
    if args.closed_loop and (not args.feedback_interval or args.feedback_interval < 1):
        parser.error("--closed-loop requires a positive --feedback-interval")
    try:
        agent = getattr(import_module(module), name)()
    except (ImportError, AttributeError, TypeError, ValueError) as error:
        parser.error(str(error))
    if not isinstance(agent, BaseAgent):
        parser.error("Agent must implement BaseAgent")

    if bool(options) != isinstance(agent, ToolAgent):
        parser.error("Select both --tool-mode ik|s0 and --agent module:ToolAgentClass")
    meta, episodes = TaskDatasetBuilder.load_dataset(args.dataset)
    if meta.get("track") != track.value:
        parser.error(f"Expected a {track.value} dataset")
    if args.max_episodes is not None:
        if args.max_episodes <= 0:
            parser.error("--max-episodes must be positive")
        episodes = episodes[: args.max_episodes]

    evaluator = TaskEvaluator(track)
    try:
        controller = _build_controller(args.controller, args.socket)
    except (ImportError, AttributeError, TypeError, ValueError) as error:
        parser.error(str(error))
    try:
        report = evaluator.evaluate(
            episodes,
            controller,
            agent=agent,
            backend_type=args.backend,
            physics_hz=args.physics_hz,
            max_steps=args.max_steps,
            closed_loop=args.closed_loop,
            feedback_interval=args.feedback_interval,
            single_pass=args.single_pass,
            tool_options=options,
        )
    finally:
        controller.close()
    print(report["summary"]["overall"])
    print(report["agent_s0_metrics"])
    print(*evaluator.save_report(report, args.output_dir), sep="\n")
