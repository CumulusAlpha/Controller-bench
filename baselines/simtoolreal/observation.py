"""Map public robot and object poses to the frozen actor's reference frames."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from simtoolreal_shared import robot
from simtoolreal_shared.policy import continuous_quaternions, observation

FRAMES = ["link7", *["sharpa:" + link for link in robot.FINGERTIP_LINK_NAMES]]
JOINTS = [
    re.sub(r"^iiwa14_joint_", "joint", name)
    if name.startswith("iiwa14")
    else "sharpa:" + re.sub(r"^left_[1-5]_", "left_", name)
    for name in robot.JOINT_NAMES_CANONICAL
]


def training_limits():
    path = (
        Path(robot.__file__).resolve().parents[1]
        / "assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"
    )
    xml = ET.parse(path)
    return torch.tensor(
        [
            [
                float(xml.find(f"joint[@name='{name}']/limit").get(key))
                for key in ("lower", "upper")
            ]
            for name in robot.JOINT_NAMES_CANONICAL
        ],
        dtype=torch.float32,
    ).T


def transform(pose):
    xyz = np.asarray(pose["pos"], dtype=float)
    quat = np.asarray(pose["quat_wxyz"], dtype=float)
    if (
        xyz.shape != (3,)
        or quat.shape != (4,)
        or not np.isfinite(xyz).all()
        or not np.isclose(np.linalg.norm(quat), 1, atol=1e-4)
    ):
        raise ValueError("Expected a finite xyz and unit quaternion in WXYZ order")
    return xyz, Rotation.from_quat(np.roll(quat, -1))


def compose(a, b):
    return a[0] + a[1].apply(b[0]), a[1] * b[1]


def vector(pose):
    return np.r_[pose[0], np.roll(pose[1].as_quat(), 1)]


class Encoder:
    def __init__(self, meta, calibration, limits):
        if (meta["robot_id"], meta["hand_mode"]) != (
            "kuka_iiwa_14_sharpa",
            "single_left",
        ):
            raise ValueError(
                "SimToolReal requires kuka_iiwa_14_sharpa with --hand-side left"
            )
        if not np.isclose(meta["control_dt"], 1 / 60):
            raise ValueError("SimToolReal expects 60 Hz")
        schema = meta["observation_schema"]
        names = schema["joint_names"]
        if (
            len(names) != 29
            or set(names) != set(JOINTS)
            or names != meta["action_schema"]["modes"]["absolute_qpos"]["names"]
        ):
            raise ValueError("Unexpected joint layout for SimToolReal")
        if (
            schema["quaternion_order"] != "wxyz"
            or schema["joint_units"] != ["rad"] * 29
            or schema["robot_frames"] != FRAMES
        ):
            raise ValueError("Incompatible robot frame or unit convention")
        self.order = [names.index(name) for name in JOINTS]
        self.inverse = np.argsort(self.order).tolist()
        self.low, self.high = limits
        self.targets = self.previous = self.object_id = None
        pos, rot = transform(schema["base_pose"])
        self.world = compose(
            transform(calibration["base"]), (rot.inv().apply(-pos), rot.inv())
        )
        self.objects = calibration["objects"]
        self.geometry = schema["object_geometry"]

    def select_object(self, name):
        geometry = self.geometry[name]
        spec = self.objects.get(name, self.objects.get(geometry["category"]))
        if spec is None and geometry["shape"] == "box":
            spec = {
                "pos": [0, 0, 0],
                "quat_wxyz": [1, 0, 0, 0],
                "dimensions": [2 * x for x in geometry["size"]],
            }
        if spec is None:
            raise ValueError(f"Missing grasp calibration for {name!r}")
        self.ref = transform(spec)
        self.scale = torch.tensor(spec["dimensions"], dtype=torch.float32) * 25
        if (
            self.scale.shape != (3,)
            or not torch.isfinite(self.scale).all()
            or (self.scale <= 0).any()
        ):
            raise ValueError("Invalid grasp dimensions")
        self.object_id = name

    def encode(self, obs):
        proprio = obs["proprio"]
        goal = obs["goal"]
        name = goal["target_object_id"]
        if not goal.get("target_object_pose"):
            raise ValueError("SimToolReal needs a target object pose")
        changed = name != self.object_id
        if changed:
            self.select_object(name)

        def reference(pose):
            return vector(compose(compose(self.world, transform(pose)), self.ref))

        bodies = [
            vector(compose(self.world, transform(proprio["robot_frames"][k])))
            for k in FRAMES
        ]
        bodies.append(reference(obs["object_state"]["object_poses"][name]))
        poses = torch.tensor(np.stack(bodies), dtype=torch.float32)[None]
        pos, quat = poses[:, :, :3], poses[:, :, 3:]
        if self.previous is None:
            self.previous = torch.tensor([[[1.0, 0, 0, 0], [1.0, 0, 0, 0]]])
        if changed:
            self.previous[:, 1] = quat[:, -1]
        quat, self.previous = continuous_quaternions(quat, self.previous)
        tool = torch.cat((pos[:, -1], quat[:, -1]), dim=1)
        target = torch.tensor(
            reference(goal["target_object_pose"]), dtype=torch.float32
        )[None]
        q = torch.tensor(proprio["robot_qpos"], dtype=torch.float32)[None, self.order]
        velocity = torch.tensor(proprio["robot_qvel"], dtype=torch.float32)[
            None, self.order
        ]
        if self.targets is None:
            self.targets = q.clone()
        features = observation(self, q, velocity, pos, quat, tool, target, self.scale)
        if features.shape != (1, 140) or not torch.isfinite(features).all():
            raise ValueError("Invalid SimToolReal observation")
        return features
