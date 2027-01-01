"""CheckSuccess diagnostic. Animate the approach, then score only a free Motrix release."""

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
from tracks.track4_language_atomic.tasks.mug_hanging import MugHangingTask
from tracks.track4_language_atomic.tasks.mug_hanging.policy import ScriptPolicy


def release_pose(peg, offset=0.053):
    root, tip = np.array(peg["root"]), np.array(peg["tip"])
    axis = (tip - root) / abs(tip[0] - root[0])
    up = np.array([-np.sign(axis[0]) * np.sin(0.32), 0, np.cos(0.32)])
    mouth = np.array([0, 1, 0])
    rot = Rotation.from_matrix(np.stack((up, np.cross(mouth, up), mouth), axis=1))
    center = root + axis * offset - 0.052 * up
    return Pose6D.from_pos_quat_xyzw(center.tolist(), rot.as_quat().tolist())


def approach_frames(initial, peg):
    """Unscored display poses. The handle slides in along the peg's axis."""
    near = release_pose(peg, 0.175)
    start = np.array(initial.pos)
    high = start + [0, 0, 0.113]
    rot = Slerp([0, 1], Rotation.from_quat(np.roll([initial.quat_wxyz, near.quat_wxyz], -1, axis=1)))

    def ease(t):
        return t * t * (3 - 2 * t)

    for i in range(201):
        lift = ease(np.clip((i - 15) / 42, 0, 1))
        turn = ease(np.clip((i - 57) / 68, 0, 1))
        slide = ease(np.clip((i - 134) / 66, 0, 1))
        target = release_pose(peg, 0.175 + (0.053 - 0.175) * slide)
        pos = (start * (1 - lift) + high * lift) * (1 - turn) + np.array(target.pos) * turn
        if peg["tip"][0] > peg["root"][0]:
            pos[1] += 0.19 * np.sin(np.pi * turn) ** 0.7
        yield [*pos, *np.roll(rot(turn).as_quat(), 1)]


def record(out, seed, branch):
    out.mkdir(parents=True, exist_ok=True)
    builder = TaskDatasetBuilder(TrackId.TRACK4_LANGUAGE_ATOMIC)
    ep = builder.build(task_id=MugHangingTask.task_id, seed=seed)[0]
    path = builder.save_dataset([ep], out / "dataset.json")
    ep = builder.load_dataset(path)[1][0]
    peg = ep.prompt.functional_checker_params["pegs"][branch - 1]
    # Keep the benchmark dataset intact. Only the diagnostic starts above the table.
    probe = ep.model_copy(deep=True)
    probe.scene.objects[0].initial_pose = release_pose(peg)
    probe.episode_id += "_release_probe"
    trace = []
    policy = ScriptPolicy()
    runtime = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
    with runtime.session(probe) as task:
        state = runtime.scene_manager.initial_state
        sim = runtime.env.sim
        (out / "scene.xml").write_bytes(sim.mjcf_path.read_bytes())
        # The script receives only public proprioception and an observed reference.
        goal = GoalSpec(
            goal_id="release",
            skill=ep.skill,
            target_object_id="mug",
            target_object_pose=state.object_poses["mug"],
        )
        if not runtime.plan_manager.replace([goal], state, task.available_skills):
            raise RuntimeError("Cannot initialize the release plan")
        policy.reset(
            {
                "skill": ep.skill,
                "robot_id": ep.scene.robot_id,
                "action_schema": runtime.robot_manager.action_schema(),
            }
        )
        arm = state.robot_qpos
        ev = runtime.evaluation_manager
        for _ in range(ep.max_episode_steps):
            obs = runtime.observation_manager.observe(state, policy)
            state = runtime.step(task, state, policy.act(obs))
            pose = state.object_poses["mug"]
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
        result = dict(
            diagnostic_only=True,
            task_id=ep.skill,
            track=ep.track.value,
            seed=seed,
            backend="motrix",
            controller=policy.manifest.name,
            branch=peg["name"],
            release=probe.scene.objects[0].initial_pose.model_dump(),
            steps=state.step_index,
            **ev.result(truncated=not ev.done),
        )
    policy.close()
    (out / "release_check.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (out / "trace.json").write_text(json.dumps(trace, allow_nan=False))
    np.save(
        out / "approach.npy", [arm + pose for pose in approach_frames(ep.scene.objects[0].initial_pose, peg)]
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--branch", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    print(record(args.output_dir, args.seed, args.branch))
    if not args.no_video:
        from render_mug_hanging import render

        render(args.output_dir)


if __name__ == "__main__":
    main()
