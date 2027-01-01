"""Record scored Motrix states, including the two passive screw coordinates."""

import argparse
import json
from pathlib import Path

from controller_bench.adapters import BaseAgent
from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import GoalSpec
from controller_bench.runners.task_runner import TaskDatasetBuilder
from controller_bench.runtime.runtime import TaskRuntime
from draft_scripts.turn_probe import ToolGuide
from tracks.track4_language_atomic.turn_task import measure


class TurnAgent(BaseAgent):
    def plan_goals(self, prompt, initial_state, available_skills):
        name = "plug" if "plug" in initial_state.object_poses else "screw"
        return [
            GoalSpec(
                goal_id="turn",
                skill=available_skills[0],
                target_object_id=name,
                target_object_pose=initial_state.object_poses[name],
            )
        ]


class Recorder(TaskRuntime):
    def __init__(self, out, guided):
        super().__init__(BaseTaskEnv(backend_type="motrix"))
        self.out = out
        self.trace = []
        self.guided = guided
        self.sdf = []
        self.contact_steps = 0
        self.thread_steps = 0
        self.insert = set()

    def capture(self, state):
        ev = self.evaluation_manager
        held = (
            0
            if ev.hold_start_s is None
            else 1
            + round((state.sim_time_s - ev.hold_start_s) / self.env.sim.control_dt)
        )
        q = self.env.sim.backend.get_state_views()["qpos"][0].tolist()
        self.trace.append(
            {
                "step": state.step_index,
                "time_s": state.sim_time_s,
                "qpos": q,
                "success": ev.succeeded,
                "held": held,
                "metrics": ev.metrics.copy()
                if ev.sampled
                else measure(state, self.env.episode),
            }
        )

    def step(self, task, state, action):
        if not self.trace:
            (self.out / "scene.xml").write_bytes(self.env.sim.mjcf_path.read_bytes())
            if self.env.check_functional_success(state):
                raise ValueError("Initial state already successful")
            self.capture(state)
            import motrixsim

            backend = self.env.sim.backend
            low = backend.model.low
            if task.task_id == "screw_driving":
                for name in ("screw_m8_pan", "insert_thread"):
                    indices = low.get_collider_indices(name)
                    if not indices or any(
                        low.colliders[i].shape != int(motrixsim.low.ColliderShape.Sdf)
                        for i in indices
                    ):
                        raise RuntimeError(f"Motrix SDF bake failed for {name}")
                    self.sdf.append(name)
                self.insert = set(low.get_collider_indices("insert_thread"))
            _, rotor = self.env.episode.scene.objects
            self.blade = set(
                low.get_collider_indices("key_blade" if task.key else "driver_bit")
            )
            self.rotor = set()
            for part in rotor.parts:
                self.rotor.update(
                    low.get_collider_indices(f"{rotor.name}_{part.name}") or []
                )
            if self.guided:
                guide = ToolGuide(self.env.sim, self.env.episode.scene)
                self.env.sim.before_substep.append(guide.advance)
        state = super().step(task, state, action)
        backend = self.env.sim.backend
        touching = set()
        for c in backend.data[0].low.get_contacts():
            pair = {c.collider_index_a, c.collider_index_b}
            if pair & self.rotor:
                touching.update(pair)
        self.contact_steps += int(bool(touching & self.blade))
        self.thread_steps += int(bool(touching & self.insert))
        self.capture(state)
        return state


def record(task_id, controller, seed, out, *, guided=False):
    if (out / ("result.json" if guided else "release_check.json")).exists():
        raise ValueError("Use separate directories for guided and idle runs")
    builder = TaskDatasetBuilder(TrackId.TRACK4_LANGUAGE_ATOMIC)
    episodes = builder.build(task_id=task_id, seed=seed)
    path = builder.save_dataset(episodes, out / "dataset.json")
    _, [episode] = builder.load_dataset(path)
    run = Recorder(out, guided)
    try:
        row = run.run_episode(episode, controller, agent=TurnAgent())
    finally:
        controller.close()
    row.update(
        backend="motrix",
        controller=controller.manifest.name,
        diagnostic_only=guided,
        guide="tool_only_pd" if guided else None,
        tool_contact_steps=run.contact_steps,
        sdf_geoms=run.sdf,
        steps=row["steps_taken"],
        params=episode.prompt.functional_checker_params,
    )
    if run.sdf:
        row["thread_contact_steps"] = run.thread_steps
    if guided:
        # Keep the diagnostic verdict separate from benchmark success rates.
        row.pop("agent_metrics", None)
        row.pop("score_0_100", None)
        row.pop("stage_points", None)
    report = "release_check.json" if guided else "result.json"
    (out / report).write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    (out / "trace.json").write_text(json.dumps(run.trace, allow_nan=False) + "\n")
    return row


def main(policy):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--hold", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    out = args.output_dir or Path("runs/household") / policy.skill / (
        "idle" if args.hold else str(args.seed)
    )
    row = record(policy.skill, policy(), args.seed, out, guided=not args.hold)
    print(
        out,
        row["status"],
        row["success"],
        row["failure_reason"],
        row["steps"],
        row["metrics"],
    )
    if not row["api_valid"] or row["status"] != "ok":
        raise SystemExit("Invalid episode")
    if not args.no_video:
        from draft_scripts.render_turn import render

        render(out)
