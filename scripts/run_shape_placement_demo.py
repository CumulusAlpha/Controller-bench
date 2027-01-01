"""Run the bimanual shape sorter on Motrix and save a CheckSuccess replay."""

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

from controller_bench.adapters.agent_api import BaseAgent
from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import GoalSpec, Pose6D
from controller_bench.runners.task_runner import TaskDatasetBuilder
from controller_bench.runtime import TaskRuntime
from tracks.track5_functional.tasks.shape_placement import ShapePlacementTask
from tracks.track5_functional.tasks.shape_placement.policy import ScriptPolicy


class SorterAgent(BaseAgent):
    """Scripted planner for the known board layout. Only sees public observations."""

    def plan_goals(self, prompt, initial_state, available_skills):
        return [
            GoalSpec(
                goal_id="place_" + name,
                skill="shape_placement",
                target_object_id=name,
                target_object_pose=Pose6D(pos=[x, y, 0.746]),
                pos_tol_m=0.008,
                rot_tol_rad=0.15,
                hold_steps=16,
                max_steps=510,
            )
            for name, x, y in (
                ("star", -0.075, 0.155),
                ("triangle", 0.075, 0.155),
                ("cross", -0.075, 0.005),
                ("hexagon", 0.075, 0.005),
            )
        ]


def record(out, seed, hand=None):
    out.mkdir(parents=True, exist_ok=True)
    builder = TaskDatasetBuilder(TrackId.TRACK5_FUNCTIONAL)
    path = builder.save_dataset(
        builder.build(task_id=ShapePlacementTask.task_id, seed=seed, hand=hand), out / "dataset.json"
    )
    ep = builder.load_dataset(path)[1][0]
    rt = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
    policy = ScriptPolicy(ep.scene.robot_id)
    trace = []
    milestones = []
    names = [o.name for o in ep.scene.objects]
    try:
        with rt.session(ep) as task:
            scene = ET.parse(rt.env.sim.mjcf_path)
            for asset in scene.findall("asset/*[@file]"):
                asset.set("file", os.path.relpath(asset.get("file"), out))
            scene.write(out / "scene.xml")
            state = rt.scene_manager.initial_state
            plan = rt.plan_manager
            if not plan.plan(SorterAgent(), state, task.available_skills):
                raise ValueError("Invalid sorter plan")
            policy.reset(
                {
                    "episode_id": ep.episode_id,
                    "skill": ep.skill,
                    "robot_id": ep.scene.robot_id,
                    "track": ep.track.value,
                    "action_schema": rt.robot_manager.action_schema(),
                }
            )
            ev = rt.evaluation_manager

            def capture(state, retreat=False):
                q = list(state.robot_qpos)
                for n in names:
                    pose = state.object_poses[n]
                    q.extend(pose.pos + pose.quat_wxyz)
                report = ev.result(truncated=False)
                score = report["score_0_100"] if ev.sampled else 0
                if not milestones or milestones[-1]["score"] != score:
                    milestones.append({"step": state.step_index, "time_s": state.sim_time_s, "score": score})
                trace.append(
                    {
                        "step": state.step_index,
                        "time_s": state.sim_time_s,
                        "qpos": q,
                        "score": score,
                        "success": ev.succeeded,
                        "retreat": retreat,
                        "metrics": dict(ev.metrics),
                    }
                )

            capture(state)
            for _ in range(ep.max_episode_steps):
                obs = rt.observation_manager.observe(state, policy)
                state = rt.step(task, state, policy.act(obs))
                capture(state)
                if ev.done or not plan.advance(state):
                    break
            result = dict(
                task_id=ep.skill,
                track=ep.track.value,
                seed=seed,
                robot_id=ep.scene.robot_id,
                backend="motrix",
                controller=policy.manifest.name,
                agent="SorterAgent",
                steps=state.step_index,
                action_mode="absolute_qpos",
                milestones=milestones,
                **ev.result(truncated=not ev.done),
            )
            if ev.succeeded:
                # Show the hands withdrawing after the terminal sample. No further scoring.
                for _ in range(132):
                    obs = rt.observation_manager.observe(state, policy)
                    state = rt.robot_manager.apply_action(policy.act(obs), state)
                    capture(state, True)
                m = task.extract_signals(state, rt.env)
                result["seated_after_retreat"] = all(m[n + "_ready"] for n in names)
    finally:
        policy.close()
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (out / "trace.json").write_text(json.dumps(trace, allow_nan=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hand", choices=("wuji2", "sharpa"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    result = record(args.output_dir, args.seed, args.hand)
    print(result)
    if not args.no_video:
        from render_shape_placement import render

        render(args.output_dir)
    if not result["success"]:
        raise SystemExit("Sorter did not pass")


if __name__ == "__main__":
    main()
