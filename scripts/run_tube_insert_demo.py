"""CheckSuccess: unscored transfer, then a separately initialized free fall in Motrix."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import GoalSpec, Pose6D
from controller_bench.runners.task_runner import TaskDatasetBuilder
from controller_bench.runtime import TaskRuntime
from tracks.track4_language_atomic.tasks.tube_insert.policy import ScriptPolicy
from tracks.track4_language_atomic.tasks.tube_insert.task import LENGTH, TubeInsertTask


def release_pose(ep):
    p = ep.prompt.functional_checker_params
    return Pose6D(pos=[*p["center_xy_m"], p["plate_z_m"][1] + 0.007])


def approach_frames(initial, release):
    """Display-only motion about the tube midpoint. These poses never enter the runtime."""
    start = Rotation.from_quat(np.roll(initial.quat_wxyz, -1))
    rotation = Slerp([0, 1], Rotation.concatenate([start, Rotation.identity()]))
    half = np.array([0, 0, LENGTH / 2])
    a = initial.pos + start.apply(half)
    b = release.pos + half

    def ease(x):
        t = np.clip(x, 0, 1)
        return t * t * (3 - 2 * t)

    for i in range(181):
        lift = ease((i - 12) / 46)
        turn = ease((i - 55) / 55)
        move = ease((i - 75) / 72)
        lower = ease((i - 147) / 33)
        center = (1 - move) * a + move * b
        center[2] = a[2] * (1 - lift) + (b[2] + 0.036) * lift - 0.036 * lower
        rot = rotation(turn)
        yield [*(center - rot.apply(half)), *np.roll(rot.as_quat(), 1)]


def record(out, seed):
    out.mkdir(parents=True, exist_ok=True)
    builder = TaskDatasetBuilder(TrackId.TRACK4_LANGUAGE_ATOMIC)
    ep = builder.build(task_id=TubeInsertTask.task_id, seed=seed)[0]
    path = builder.save_dataset([ep], out / "dataset.json")
    ep = builder.load_dataset(path)[1][0]
    probe = ep.model_copy(deep=True)
    probe.episode_id += "_release_probe"
    probe.scene.objects[0].initial_pose = release_pose(ep)
    trace = []
    policy = ScriptPolicy()
    rt = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
    with rt.session(probe) as task:
        sim = rt.env.sim
        (out / "scene.xml").write_bytes(sim.mjcf_path.read_bytes())
        state = rt.scene_manager.initial_state
        arm = state.robot_qpos
        goal = GoalSpec(
            goal_id="hold",
            skill=ep.skill,
            target_object_id="tube",
            target_object_pose=state.object_poses["tube"],
        )
        if not rt.plan_manager.replace([goal], state, task.available_skills):
            raise RuntimeError("Cannot initialize diagnostic plan")
        policy.reset(
            {
                "skill": ep.skill,
                "robot_id": ep.scene.robot_id,
                "action_schema": rt.robot_manager.action_schema(),
            }
        )
        ev = rt.evaluation_manager
        for _ in range(ep.max_episode_steps):
            obs = rt.observation_manager.observe(state, policy)
            state = rt.step(task, state, policy.act(obs))
            pose = state.object_poses["tube"]
            held = (
                0
                if ev.hold_start_s is None
                else 1 + round((state.sim_time_s - ev.hold_start_s) / sim.control_dt)
            )
            trace.append(
                dict(
                    step=state.step_index,
                    time_s=state.sim_time_s,
                    held=held,
                    qpos=state.robot_qpos + pose.pos + pose.quat_wxyz,
                    success=ev.succeeded,
                    **ev.metrics,
                )
            )
            if ev.done:
                break
        p = ep.prompt.functional_checker_params
        result = dict(
            diagnostic_only=True,
            task_id=ep.skill,
            track=ep.track.value,
            seed=seed,
            backend="motrix",
            controller=policy.manifest.name,
            row=p["row"],
            column=p["column"],
            release=probe.scene.objects[0].initial_pose.model_dump(),
            steps=state.step_index,
            **ev.result(truncated=not ev.done),
        )
    policy.close()
    (out / "release_check.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (out / "trace.json").write_text(json.dumps(trace, allow_nan=False))
    np.save(
        out / "approach.npy",
        [arm + q for q in approach_frames(ep.scene.objects[0].initial_pose, release_pose(ep))],
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    result = record(args.output_dir, args.seed)
    print(result)
    if not args.no_video:
        from render_tube_insert import render

        render(args.output_dir)
    if not result["success"]:
        raise SystemExit("Release diagnostic did not pass")


if __name__ == "__main__":
    main()
