"""Run a scripted bimanual episode, saving the original episode and every measured sample."""

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from controller_bench.adapters.agent_api import BaseAgent
from controller_bench.adapters.controller_api import HoldController
from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import GoalSpec
from controller_bench.runners.task_runner import TaskDatasetBuilder
from controller_bench.runtime import TaskRuntime


class KitchenAgent(BaseAgent):
    """Select the task's single skill and bind it to the observed workpiece."""

    def plan_goals(self, prompt, initial_state, available_skills):
        (skill,) = available_skills
        key = {
            "water_filling": "cup",
            "bottle_scanning": "bottle",
            "pot_transport": "pot",
            "pan_stirring": "pan",
        }[skill]
        return [
            GoalSpec(
                goal_id=skill,
                skill=skill,
                target_object_id=key,
                target_object_pose=initial_state.object_poses[key],
            )
        ]


def record(out, seed, task_id, policy):
    out.mkdir(parents=True, exist_ok=True)
    builder = TaskDatasetBuilder(TrackId.TRACK5_FUNCTIONAL)
    path = builder.save_dataset(builder.build(task_id=task_id, seed=seed), out / "dataset.json")
    ep = builder.load_dataset(path)[1][0]
    rt = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
    trace = []
    particles = {}
    try:
        with rt.session(ep) as task:
            scene = ET.parse(rt.env.sim.mjcf_path)
            for asset in scene.findall("asset/*[@file]"):
                asset.set("file", os.path.relpath(asset.get("file"), out))
            scene.write(out / "scene.xml")
            state = rt.scene_manager.initial_state
            if not rt.plan_manager.plan(KitchenAgent(), state, task.available_skills):
                raise ValueError("Invalid kitchen plan")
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

            def capture():
                q = rt.env.sim.backend.get_state_views()["qpos"][0].detach().cpu().tolist()
                if water := rt.capability_managers.get("cup_water"):
                    particles[str(state.step_index)] = water.points.astype(np.float32)
                held = 0 if ev.hold_start_s is None else state.sim_time_s - ev.hold_start_s
                trace.append(
                    {
                        "step": state.step_index,
                        "time_s": state.sim_time_s,
                        "qpos": q,
                        "success": ev.succeeded,
                        "score": ev.result(truncated=False)["score_0_100"] if ev.sampled else 0,
                        "held": held,
                        "metrics": dict(ev.metrics),
                    }
                )

            capture()
            for _ in range(ep.max_episode_steps):
                obs = rt.observation_manager.observe(state, policy)
                action = policy.act(obs)
                state = rt.step(task, state, action)
                capture()
                if ev.done or not rt.plan_manager.advance(state):
                    break
            result = dict(
                task_id=task_id,
                diagnostic_only=False,
                seed=seed,
                track=ep.track.value,
                backend="motrix",
                controller=policy.manifest.name,
                robot_id=ep.scene.robot_id,
                agent="KitchenAgent",
                action_mode=action.mode,
                steps=state.step_index,
                params=ep.prompt.functional_checker_params,
                **ev.result(truncated=not ev.done),
            )
    finally:
        policy.close()
    if particles:
        np.savez_compressed(out / "water.npz", **particles)
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (out / "trace.json").write_text(json.dumps(trace, allow_nan=False))
    return result


def main(task_id, policy_cls):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--idle", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    result = record(args.output_dir, args.seed, task_id, HoldController() if args.idle else policy_cls())
    print(json.dumps(result, indent=2))
    if not args.no_video:
        from render_kitchen import render

        render(args.output_dir)
    if (not args.idle and not result["success"]) or (args.idle and result["failure_reason"] != "timeout"):
        raise SystemExit("Unexpected rollout result")
