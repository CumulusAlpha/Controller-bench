"""Run in the external SimToolReal environment, separate from the core test suite."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from dextoolbench.eval_motrix import (
    ROOT,
    MotrixScene,
    continuous_quaternions,
    load_task,
    observation,
)
from scipy.spatial.transform import Rotation

from .observation import FRAMES, JOINTS
from .worker import SimToolRealPolicy


def test_native_replay(tmp_path):
    """Replay native states in a shifted frame and reversed joint order."""
    task = load_task(
        ROOT / "dextoolbench/trajectories/brush/blue_brush/sweep_forward.json"
    )
    scene = MotrixScene(
        tmp_path / "scene.xml", task.urdf, task.friction, task.starts, 2
    )
    basis = Rotation.from_euler("z", 0.7)
    ref = Rotation.from_euler("y", -0.5)
    offset = np.array([0.04, 0.01, -0.03])

    def convert(xyz, quat, obj=False):
        rot = Rotation.from_quat(np.roll(quat, -1))
        if obj:
            rot = rot * ref.inv()
            xyz = np.asarray(xyz) - rot.apply(offset)
        return {
            "pos": (basis.apply(xyz) + [1, 2, 3]).tolist(),
            "quat_wxyz": np.roll((basis * rot).as_quat(), 1).tolist(),
        }

    calibration = {
        "base": {"pos": [0, 0.8, 0], "quat_wxyz": [1, 0, 0, 0]},
        "objects": {
            "brush": {
                "pos": offset,
                "quat_wxyz": np.roll(ref.as_quat(), 1),
                "dimensions": (task.scale / 25).tolist(),
            }
        },
    }
    policy = SimToolRealPolicy(SimpleNamespace(player=Mock()), calibration)
    meta = {
        "robot_id": "kuka_iiwa_14_sharpa",
        "hand_mode": "single_left",
        "control_dt": 1 / 60,
        "observation_schema": {
            "joint_names": JOINTS[::-1],
            "joint_units": ["rad"] * 29,
            "quaternion_order": "wxyz",
            "base_pose": convert([0, 0.8, 0], [1, 0, 0, 0]),
            "robot_frames": FRAMES,
            "object_geometry": {"tool": {"category": "brush"}},
        },
        "action_schema": {"modes": {"absolute_qpos": {"names": JOINTS[::-1]}}},
    }
    policy.reset(meta)
    enc = policy.encoder
    enc.targets = scene.targets.clone()
    previous = torch.stack([torch.tensor([[1.0, 0, 0, 0]]), task.starts[:, 3:]], 1)
    for i in range(6):
        action = (
            torch.zeros(1, 29) if i == 0 else torch.sin(torch.arange(29.0) + i)[None]
        )
        command = policy.decode_action(action)
        q, v, pos, quat = scene.step(action)
        torch.testing.assert_close(
            torch.tensor(command["joint_targets"][::-1]), scene.targets[0]
        )
        quat, previous = continuous_quaternions(quat, previous)
        tool = torch.cat((pos[:, -1], quat[:, -1]), dim=1)
        goal = task.goals[:, i % task.goals.shape[1]]
        native = observation(scene, q, v, pos, quat, tool, goal, task.scale)
        sign = (-1) ** i
        packet = {
            "proprio": {
                "robot_qpos": q[0].tolist()[::-1],
                "robot_qvel": v[0].tolist()[::-1],
                "robot_frames": {
                    k: convert(pos[0, j], sign * quat[0, j])
                    for j, k in enumerate(FRAMES)
                },
            },
            "object_state": {
                "object_poses": {"tool": convert(tool[0, :3], sign * tool[0, 3:], True)}
            },
            "goal": {
                "target_object_id": "tool",
                "target_object_pose": convert(goal[0, :3], goal[0, 3:], True),
            },
        }
        torch.testing.assert_close(enc.encode(packet), native, atol=2e-6, rtol=1e-6)
    policy.reset(meta)
    assert policy.encoder.targets is None and policy.encoder.previous is None
    with pytest.raises(ValueError, match="left"):
        policy.reset(dict(meta, hand_mode="single_right"))
