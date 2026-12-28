"""Unified CLI entry point (`cbench`) delegating to per-track dataset & eval scripts."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .core.registry import REPO_ROOT

TRACK_DIRS = {
    "track1": "tracks/track1_atomic",
    "track2": "tracks/track2_compositional",
    "track3": "tracks/track3_interactive_robustness",
    "track4": "tracks/track4_language_atomic",
    "track5": "tracks/track5_functional",
    "track6": "tracks/track6_video_conditioned",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cbench",
        description="Controller-bench CLI (UniLab[Motrix] backend)",
    )
    parser.add_argument("action", choices=["prepare", "eval"], help="Action to invoke")
    parser.add_argument("track", choices=sorted(TRACK_DIRS.keys()), help="Target track")
    args, remainder = parser.parse_known_args(argv)

    script_name = "prepare_dataset.py" if args.action == "prepare" else "eval.py"
    script_path = REPO_ROOT / TRACK_DIRS[args.track] / script_name
    if not script_path.exists():
        print(f"Script not implemented yet: {script_path}", file=sys.stderr)
        return 1
    cmd = [sys.executable, str(script_path), *remainder]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
