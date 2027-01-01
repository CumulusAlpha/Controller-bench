"""Search symmetric arm placements offline and save one task entry per arm/hand pair."""

from __future__ import annotations

import argparse
import json
import math
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from controller_bench.core.base_search import BaseSearch
from controller_bench.core.registry import REPO_ROOT, load_robot_config
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import BackgroundSpec, DualBase, SceneSpec
from controller_bench.tasks import get_task


def save_layout(path: Path, task: str, base: DualBase):
    """Replace a single validated entry without truncating a previous search on failure."""
    data = yaml.safe_load(path.read_text()) if path.exists() else {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected a task mapping in {path}")
    data[task] = base.model_dump(mode="json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None)
    tmp = Path(f.name)
    tmp.chmod(path.stat().st_mode if path.exists() else 0o644)
    tmp.replace(path)


def get_scene(task, module, seed):
    builtin = f"tracks.track5_functional.tasks.{task}"
    if module or find_spec(builtin):
        import_module(module or builtin)
        scene = get_task(task).build_episode(TrackId.TRACK5_FUNCTIONAL, seed=seed).scene
        if scene.hand_mode != "bimanual":
            raise ValueError("Expected a bimanual task scene")
        return scene
    print("No built-in task scene. Checking robot geometry only. Use --task-module for external tasks.")
    return SceneSpec(hand_mode="bimanual", background=BackgroundSpec(preset="empty"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="Task ID and key in configs/dual/<arm>_<hand>.yaml")
    parser.add_argument("--task-module", help="External Track 5 plugin to include in collision checks")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--arm", nargs="+", default=["all"], help="Arm IDs or all configured arms")
    parser.add_argument("--hand", default="wuji2")
    parser.add_argument(
        "--poses",
        type=Path,
        help="Named world wrist poses, defaults to configs/hand_poses/<hand>/<task>.yaml",
    )
    for side in ("left", "right"):
        parser.add_argument(
            "--" + side,
            nargs=7,
            type=float,
            metavar=("X", "Y", "Z", "QW", "QX", "QY", "QZ"),
            help="Override with one world wrist pose",
        )
    parser.add_argument(
        "--spacing",
        type=float,
        nargs="+",
        default=[0.60, 0.70, 0.82, 0.94, 1.06],
        help="Full base spacings (m)",
    )
    parser.add_argument(
        "--y",
        type=float,
        nargs="+",
        default=[-0.45, -0.55, -0.65, -0.70, -0.75, -0.80],
        help="Shared world Y candidates (m)",
    )
    parser.add_argument(
        "--z", type=float, nargs="+", default=[-0.2, -0.1, 0.0], help="Shared world Z candidates (m)"
    )
    parser.add_argument("--no-refine", action="store_true", help="Use only the supplied grid")
    parser.add_argument("--dry-run", action="store_true", help="Leave dual configs unchanged")
    parser.add_argument("--output-dir", type=Path, help="Directory for JSON diagnostics")
    args = parser.parse_args()
    if not all(s.replace("_", "").replace("-", "").isalnum() for s in (args.task, args.hand)):
        parser.error("Invalid task or hand ID")
    if min(args.spacing) <= 0 or not all(map(math.isfinite, args.spacing + args.y + args.z)):
        parser.error("Use finite coordinates and positive full spacing")
    poses = {s: getattr(args, s) for s in ("left", "right") if getattr(args, s) is not None}
    if poses and args.poses:
        parser.error("Choose --poses or --left/--right")
    if poses:
        poses = {"operate": poses}
    else:
        path = args.poses or REPO_ROOT / f"configs/hand_poses/{args.hand}/{args.task}.yaml"
        if not path.is_file():
            parser.error(f"Missing {path}. Supply --poses or --left/--right")
        poses = yaml.safe_load(path.read_text())
    if args.arm == ["all"]:
        left = load_robot_config(args.hand, side="left")
        right = load_robot_config(args.hand, side="right")
        args.arm = sorted(
            a
            for a in left.arm_mounts.keys() & right.arm_mounts.keys()
            if (REPO_ROOT / f"configs/arms/{a}.yaml").is_file()
        )
        if not args.arm:
            parser.error("No configured arm mounts for this hand")
    out = args.output_dir or REPO_ROOT / "runs/base_search" / args.task
    out.mkdir(parents=True, exist_ok=True)
    scene = get_scene(args.task, args.task_module, args.seed)
    pending = []
    for arm in args.arm:
        robot = load_robot_config(f"{arm}_{args.hand}", hand_mode="bimanual")
        solver = BaseSearch(scene, robot, poses)
        report = solver.search(args.spacing, args.y, args.z, refine=not args.no_refine)
        report.update(task=args.task, seed=args.seed, poses=poses, background=scene.background.preset)
        (out / f"{robot.robot_id}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"{robot.robot_id}  {report['valid']}/{report['tested']} valid", flush=True)
        if report["candidates"]:
            winner = DualBase.model_validate(report["candidates"][0]["base"])
            print(f"  spacing {winner.spacing:g} m  left {winner.left}  right {winner.right}")
            pending.append((REPO_ROOT / f"configs/dual/{robot.robot_id}.yaml", winner))
    if len(pending) != len(args.arm):
        parser.error(f"No solution for at least one arm. No layouts written. See {out}")
    if not args.dry_run:
        for path, winner in pending:
            save_layout(path, args.task, winner)
            print(f"Saved {path}")
    print(f"Reports in {out}")


if __name__ == "__main__":
    main()
