"""Inspect the flat scene with no policy. Optional isolated impacts are never eval samples."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from controller_bench.adapters import BaseAgent, HoldController
from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import GoalSpec, Pose6D
from controller_bench.runners.task_cli import _build_controller
from controller_bench.runners.task_runner import TaskDatasetBuilder
from controller_bench.runtime.runtime import TaskRuntime
from controller_bench.tasks.base import valid_pose
from tracks.track4_language_atomic.tasks.hammer_nail import HammerNailTask


class ObservedNailAgent(BaseAgent):
    """Give the selected controller the measured initial nail pose."""

    def plan_goals(self, prompt, initial_state, available_skills):
        return [
            GoalSpec(
                goal_id="observed_nail_pose",
                skill="hammer_nail",
                target_object_id="nail",
                target_object_pose=initial_state.object_poses["nail"],
            )
        ]


class Recorder(TaskRuntime):
    """Read the same scored samples as eval, without calling the checker a second time."""

    def __init__(self, out):
        super().__init__(BaseTaskEnv(backend_type="motrix"))
        self.out = out
        self.frames = []
        self.trace = []

    def capture(self, state):
        h = state.object_poses.get("hammer")
        nail = state.object_poses.get("nail")
        velocity = state.object_linvels.get("nail", [])
        if (
            not valid_pose(h)
            or not valid_pose(nail)
            or len(velocity) != 3
            or not np.isfinite(velocity).all()
        ):
            # The evaluator reports missing_observation. Avoid fabricating a pose for replay.
            return
        start = self.env.episode.scene.objects[1].initial_pose.pos[2]
        depth = start - nail.pos[2]
        self.frames.append([*state.robot_qpos, *h.pos, *h.quat_wxyz, depth])
        ev = self.evaluation_manager
        held = 0
        if ev.hold_start_s is not None and not ev.failure_reason:
            held = 1 + round(
                (state.sim_time_s - ev.hold_start_s) / self.env.sim.control_dt
            )
        self.trace.append(
            {
                "step": state.step_index,
                "sim_time_s": state.sim_time_s,
                "depth_m": depth,
                "nail_vz_m_s": velocity[2],
                "hammer_xyz_m": h.pos,
                "hammer_quat_wxyz": h.quat_wxyz,
                "passed": [k for k, stage in ev.stages.items() if stage.passed],
                "held_steps": held,
                "success": ev.succeeded,
                **ev.metrics,
            }
        )

    def step(self, task, state, action):
        if not self.frames:
            (self.out / "scene.xml").write_bytes(self.env.sim.mjcf_path.read_bytes())
            self.capture(state)
        state = super().step(task, state, action)
        self.capture(state)
        return state


def record(episode, out, controller, *, probe=None):
    out.mkdir(parents=True, exist_ok=True)
    runtime = Recorder(out)
    try:
        row = runtime.run_episode(episode, controller, agent=ObservedNailAgent())
    finally:
        controller.close()
    if probe is not None:
        # A changed release pose cannot supply a benchmark result.
        row = {
            "diagnostic_only": True,
            "probe": probe,
            "release": episode.scene.objects[0].initial_pose.model_dump(),
            "seed": row["seed"],
            "metrics": row["metrics"],
            "missing_signals": row["missing_signals"],
            "strike_detected": bool((row.get("stage_points") or {}).get("strike")),
            "termination": row["failure_reason"],
        }
    row.update(controller=controller.manifest.name, backend=runtime.env.backend_type)
    (out / "result.json").write_text(json.dumps(row, indent=2) + "\n")
    np.save(out / "qpos.npy", runtime.frames)
    (out / "trace.json").write_text(json.dumps(runtime.trace, allow_nan=False) + "\n")
    return row


def release_probe(episode, offset):
    """A separate starting condition: passive free fall, no robot motion or applied force."""
    probe = episode.model_copy(deep=True)
    p = probe.prompt.functional_checker_params
    x, y, z = p["nail_start"]
    dx, dy, dz = p["face_offset"]
    probe.scene.objects[0].initial_pose = Pose6D(
        pos=[x - dx + offset, y - dy, z + p["cap_height_m"] - dz + 0.100]
    )
    probe.episode_id = f"diagnostic_release_{offset}_{episode.episode_id}"
    probe.max_episode_steps = 35
    return probe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/hammer_flat"))
    parser.add_argument(
        "--controller", default="hold", help="hold or a trusted module:Class"
    )
    parser.add_argument(
        "--probes", action="store_true", help="Also inspect gravity-driven hit and miss"
    )
    parser.add_argument("--no-video", action="store_true", help="Skip all rendering")
    parser.add_argument(
        "--render-python",
        default=sys.executable,
        help="Python with mujoco, imageio[ffmpeg], Pillow",
    )
    args = parser.parse_args()
    out = args.output_dir
    builder = TaskDatasetBuilder(TrackId.TRACK4_LANGUAGE_ATOMIC)
    episodes = builder.build(task_id=HammerNailTask.task_id, seed=args.seed)
    dataset = builder.save_dataset(episodes, out / "dataset.json")
    _, [episode] = builder.load_dataset(dataset)
    row = record(episode, out, _build_controller(args.controller, None))
    print("Flat workbench:", row["status"], row["failure_reason"], row["metrics"])
    if row["status"] != "ok" or not row["api_valid"]:
        raise SystemExit(f"Invalid rollout, see {out / 'result.json'}")
    if args.probes:
        for name, offset in (("hit", 0.0), ("miss", 0.05)):
            result = record(
                release_probe(episode, offset),
                out / "diagnostics" / name,
                HoldController(),
                probe=name,
            )
            print(name, result)
            if result["missing_signals"] or result["strike_detected"] != (
                name == "hit"
            ):
                raise SystemExit(f"Unexpected impact diagnostic: {name}")
    if not args.no_video:
        script = Path(__file__).with_name("render_hammer_flat.py")
        subprocess.run(
            [
                args.render_python,
                str(script),
                str(out),
                *(["--probes"] if args.probes else []),
            ],
            check=True,
        )
    if args.controller == "hold" and (
        row["failure_reason"] != "timeout"
        or row["score_0_100"] != 0
        or abs(row["metrics"]["peak_depth_m"]) > 1e-5
    ):
        raise SystemExit("The idle scene did not remain at rest")


if __name__ == "__main__":
    main()
