"""Unscored dual-arm proximity check. Never closes the hands or invokes the task checker."""

import argparse
import json
import os
import xml.etree.ElementTree as ET
from importlib import import_module
from itertools import product
from pathlib import Path

import numpy as np

from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import ActionCmd
from controller_bench.runners.task_runner import TaskDatasetBuilder
from tracks.track5_functional.kitchen import arm_colliders
from tracks.track5_functional.kitchen_policy import move
from tracks.track5_functional.ur5e import point

TASKS = ("pot_transport", "bottle_scanning", "pan_stirring", "water_filling")
SIDES = ("left", "right")
LIMIT = 0.050


def targets(ep):
    """Pairs of representative physical grip centres, first at rest, then at work."""
    pos = {o.name: np.array(o.initial_pose.pos) for o in ep.scene.objects}
    if ep.skill == "pot_transport":
        offsets = np.array([[-0.17, 0, 0.098], [0.17, 0, 0.098]])
        yield "双侧锅柄", pos["pot"] + offsets
        yield "落锅区", offsets + [0, 0.158, 0]
    elif ep.skill == "bottle_scanning":
        yield "瓶颈与扫码枪", np.array([pos["bottle"] + [0, 0, 0.17], pos["scanner"] + [0, 0, 0.11]])
        yield "扫码区", np.array([[-0.12, 0.07, 0.20], [0.12, 0.07, 0.16]])
    elif ep.skill == "pan_stirring":
        from tracks.track5_functional.tasks.pan_stirring.task import (
            PAN_GRIP,
            TURNER_GRIP,
        )

        fixed = pos["pan"] + PAN_GRIP
        yield "锅柄与铲柄", np.array([fixed, pos["spatula"] + TURNER_GRIP])
        for i, (dx, dy) in enumerate([(0, 0.055), (-0.055, 0), (0, -0.055), (0.055, 0)], 1):
            yield f"搅拌区 {i}/4", np.array([fixed, pos["pan"] + TURNER_GRIP + [dx, dy, 0.014]])
    else:
        lever = pos["valve"] + [0, 0, 0.058]
        yield "杯壁与十字手轮", np.array([pos["cup"] + [-0.0315, 0, 0.08], lever])
        yield "出水口旁的杯壁与十字手轮", np.array([[-0.0865, 0.045, 0.08], lever])


def probe(name, out, seed):
    import_module("tracks.track5_functional.tasks." + name)
    out.mkdir(parents=True, exist_ok=True)
    builder = TaskDatasetBuilder(TrackId.TRACK5_FUNCTIONAL)
    path = builder.save_dataset(builder.build(task_id=name, seed=seed), out / "dataset.json")
    ep = builder.load_dataset(path)[1][0]
    env = BaseTaskEnv(backend_type="motrix")
    base = np.array([0, 0, ep.scene.dual_base.right[2]])
    trace = []
    stations = []
    try:
        state = env.reset(ep)
        sim = env.sim
        tree = ET.parse(sim.mjcf_path)
        for asset in tree.findall("asset/*[@file]"):
            asset.set("file", os.path.relpath(asset.get("file"), out))
        tree.write(out / "scene.xml")
        rig = sim.robot_config.bimanual
        backend = sim.backend
        arms = arm_colliders(backend, tree)
        table = backend.get_geom_names().index("bench_table")
        pairs = np.asarray(list(product(arms, [table])), dtype=np.uint32)
        if not len(pairs):
            raise RuntimeError("Missing arm colliders")
        q = np.array(state.robot_qpos)

        def capture():
            tips = np.array([state.fingertip_poses[s + "_middle"].pos for s in SIDES])
            distances = np.linalg.norm(tips - target, axis=1)
            trace.append(
                {
                    "step": state.step_index,
                    "time_s": state.sim_time_s,
                    "region": region,
                    "tips": tips.tolist(),
                    "targets": target.tolist(),
                    "distance_mm": (distances * 1000).tolist(),
                    "xy_mm": (1000 * np.linalg.norm((tips - target)[:, :2], axis=1)).tolist(),
                    "arm_table": bool(
                        backend.model.get_contact_query(backend.data).is_colliding(pairs).any()
                    ),
                    "qpos": sim.backend.get_state_views()["qpos"][0].detach().cpu().tolist(),
                }
            )

        for region, target in targets(ep):
            # Allow space for the fingertip pad next to the grip. Distances are
            # measured back to the grip itself, including this deliberate gap.
            goal = []
            for s, side, xyz in zip((-1, 1), SIDES, target, strict=True):
                if name == "water_filling":
                    from tracks.track5_functional.tasks.water_filling.task import (
                        THUMB_UP,
                        side_arm,
                    )

                    # Open fingers reach ~180 mm along +Y from the mount.
                    mount = xyz + [s * 0.034, -0.18, -0.008]
                    chain = side_arm(rig, side, *mount) + THUMB_UP + [0.0] * 16
                else:
                    aim = xyz - base + [0, 0, 0.023]
                    chain = point(s, rig.base_xy(side), *aim, hand="wuji2")
                goal.extend(chain)
            if np.any(goal < sim.ctrl_low) or np.any(goal > sim.ctrl_high):
                raise ValueError(f"Joint limit at {region}")
            if not trace:
                capture()
            for cmd in move(q, goal, 85 if not stations else 44):
                state = env.step(ActionCmd(mode="absolute_qpos", joint_targets=cmd.tolist()))
                capture()
            q = np.array(goal)
            for _ in range(14):
                state = env.step(ActionCmd(mode="absolute_qpos", joint_targets=goal))
                capture()
            worst = np.max([f["distance_mm"] for f in trace[-10:]], axis=0)
            stations.append(
                {
                    "region": region,
                    "target_m": target.tolist(),
                    "step": state.step_index,
                    "worst_mm": worst.tolist(),
                    "worst_xy_mm": np.max([f["xy_mm"] for f in trace[-10:]], axis=0).tolist(),
                    "both_near": bool(np.all(worst <= 1000 * LIMIT)),
                }
            )
    finally:
        env.close()
    report = {
        "diagnostic_only": True,
        "task_id": name,
        "seed": seed,
        "track": ep.track.value,
        "backend": "motrix",
        "controller": "UR5e point IK",
        "robot_id": ep.scene.robot_id,
        "base_z_m": base[2],
        "radius_mm": 1000 * LIMIT,
        "window_steps": 10,
        "regions": stations,
        "arm_table_steps": [f["step"] for f in trace if f["arm_table"]],
    }
    for file, obj in (("reach", report), ("motion", trace)):
        (out / f"{file}.json").write_text(
            json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2 if file == "reach" else None)
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    for name in [args.task] if args.task else TASKS:
        dest = args.output_dir / name / "reach"
        report = probe(name, dest, args.seed)
        print(report)
        if not args.no_video:
            from render_kitchen import render_reach

            render_reach(dest)
