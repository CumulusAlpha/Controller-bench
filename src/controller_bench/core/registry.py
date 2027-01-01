"""Central registry for robot configs, tracks, controllers, and future functional checkers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import yaml

from .types import ArmPosture, BimanualConfig, DualBase, HandConfig, RobotConfig

REPO_ROOT = Path(__file__).resolve().parents[3]


class Registry:
    def __init__(self) -> None:
        self._items: dict[str, dict[str, Any]] = {
            "controllers": {},
            "tracks": {},
            "functional_checkers": {},
            "backgrounds": {},
        }

    def register(self, namespace: str, name: str, obj: Any) -> None:
        self._items.setdefault(namespace, {})[name] = obj

    def get(self, namespace: str, name: str) -> Any:
        bucket = self._items.get(namespace, {})
        if name not in bucket:
            raise KeyError(f"{name!r} not found in registry namespace {namespace!r}. Available: {sorted(bucket)}")
        return bucket[name]

    def list(self, namespace: str) -> list[str]:
        return sorted(self._items.get(namespace, {}).keys())


GLOBAL_REGISTRY = Registry()


def _resolve_hand(config: HandConfig, side: str | None) -> RobotConfig:
    side = side or config.default_side
    if side not in ("left", "right"):
        raise ValueError(f"Invalid hand side: {side}")
    hand = config.left if side == "left" else config.right
    if len(hand.joint_names) != len(config.default_qpos):
        raise ValueError(f"Invalid {side} hand posture for {config.robot_id}")
    return RobotConfig(
        robot_id=config.robot_id,
        display_name=f"{config.display_name} ({side})",
        default_side=side,
        supported_modes=[f"single_{side}"],
        mjcf_candidates=[config.left_mjcf if side == "left" else config.right_mjcf],
        home_xy=(-config.home_xy[0], config.home_xy[1]) if side == "left" else config.home_xy,
        default_qpos=config.default_qpos,
        num_actuated_joints=len(hand.joint_names),
        **hand.model_dump(),
    )


def load_robot_config(
    robot_id: str = "wuji2",
    config_dir: Path | None = None,
    *,
    hand_mode: Literal["single_left", "single_right", "bimanual"] | None = None,
    side: Literal["left", "right"] | None = None,
) -> RobotConfig:
    base = config_dir or (REPO_ROOT / "configs" / "hands")
    if not robot_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"Invalid robot ID: {robot_id!r}")
    # Older datasets encoded the number of arms in the robot ID.
    if robot_id.startswith("dual_"):
        if hand_mode not in (None, "bimanual") or side is not None:
            raise ValueError(f"{robot_id} requires bimanual mode")
        hand_mode = "bimanual"
        robot_id = robot_id.removeprefix("dual_")
    if side is not None:
        if hand_mode and hand_mode != f"single_{side}":
            raise ValueError("Conflicting side and hand mode")
        hand_mode = f"single_{side}"
    if hand_mode not in (None, "single_left", "single_right", "bimanual"):
        raise ValueError(f"Invalid hand mode: {hand_mode}")
    if robot_id == "floating_wuji2":
        hand = load_robot_config("wuji2", base, hand_mode=hand_mode)
        wrist = [f"wrist_{axis}" for axis in ("x", "y", "z", "rx", "ry", "rz")]
        return hand.model_copy(update={
            "robot_id": robot_id,
            "display_name": f"Floating {hand.display_name}",
            "floating_wrist": True,
            "joint_names": wrist + hand.joint_names,
            "num_actuated_joints": len(wrist) + hand.num_actuated_joints,
            "default_qpos": [0.0] * len(wrist) + hand.default_qpos,
        })
    path = base / f"{robot_id}.yaml"
    if path.is_file():
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if "left_mjcf" in data or "right_mjcf" in data:
            if hand_mode == "bimanual":
                raise ValueError("Bimanual mode requires a mounted arm")
            selected_side = hand_mode.removeprefix("single_") if hand_mode else None
            return _resolve_hand(HandConfig.model_validate(data), selected_side)
        return RobotConfig.model_validate(data)

    # Both IDs may contain underscores. Match complete filenames on both sides.
    arms = base.parent / "arms"
    matches = []
    for i, char in enumerate(robot_id):
        if char != "_":
            continue
        arm_id, hand_id = robot_id[:i], robot_id[i + 1:]
        if (arms / f"{arm_id}.yaml").is_file() and (base / f"{hand_id}.yaml").is_file():
            matches.append((arm_id, hand_id))
    if not matches:
        raise FileNotFoundError(f"Robot config or arm/hand combination not found: {robot_id}")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous arm/hand ID: {robot_id}")
    arm_id, hand_id = matches[0]
    arm = yaml.safe_load((arms / f"{arm_id}.yaml").read_text(encoding="utf-8"))
    if hand_mode == "bimanual":
        layout = arm["bimanual"]
        left = _mount_arm(arm_id, arm, layout["left"], load_robot_config(hand_id, base, side="left"))
        right = _mount_arm(arm_id, arm, layout["right"], load_robot_config(hand_id, base, side="right"))
        rig = BimanualConfig(
            base_spacing_m=layout["base_spacing_m"],
            base_y_m=layout["base_y_m"],
            left=left,
            right=right,
        )
        return _bimanual_robot(robot_id, rig)
    hand = load_robot_config(hand_id, base, hand_mode=hand_mode)
    mode = f"single_{hand.default_side}"
    return _mount_arm(arm_id, arm, arm.get(mode, arm), hand)


def _mount_arm(arm_id: str, arm: dict, posture: dict, hand: RobotConfig) -> RobotConfig:
    hand_id = hand.robot_id
    robot_id = f"{arm_id}_{hand_id}"
    home = ArmPosture.model_validate(posture)
    if arm_id not in hand.arm_mounts:
        raise ValueError(f"Missing arm_mounts.{arm_id} in {hand_id}.yaml")
    if not hand.eef_body or not hand.model_name or hand.home_xy is None or not hand.mjcf_candidates:
        raise ValueError(f"Missing hand mounting information for {hand_id}")
    if len(arm["joint_names"]) != len(home.default_qpos) or len(hand.joint_names) != len(hand.default_qpos):
        raise ValueError(f"Default posture does not match joint names for {robot_id}")
    prefix = f"{hand_id}:"
    return RobotConfig(
        robot_id=robot_id,
        display_name=f"{arm['display_name']} + {hand.display_name}",
        mjcf_candidates=[arm["mjcf"]],
        base_body=arm["base_body"],
        base_yaw_rad=home.base_yaw_rad,
        base_radius_m=arm["base_radius_m"],
        flange_body=arm["flange_body"],
        mount=hand.arm_mounts[arm_id],
        arm_id=arm_id,
        hand_id=hand_id,
        hand_root=hand.base_body,
        hand_mjcf=hand.mjcf_candidates[0],
        mounted_hand_model=hand.model_name,
        home_xy=hand.home_xy,
        supported_modes=hand.supported_modes,
        default_side=hand.default_side,
        eef_body=prefix + hand.eef_body,
        fingertip_bodies={k: prefix + v for k, v in hand.fingertip_bodies.items()},
        arm_joint_names=arm["joint_names"],
        hand_joint_names=[prefix + name for name in hand.joint_names],
        default_qpos=home.default_qpos + hand.default_qpos,
        num_actuated_joints=len(arm["joint_names"]) + len(hand.joint_names),
        eef_bias_compensation=True,
    )


def _bimanual_robot(robot_id: str, rig: BimanualConfig) -> RobotConfig:
    names, posture, tips = [], [], {}
    for side, chain in (("left", rig.left), ("right", rig.right)):
        if chain.default_side != side:
            raise ValueError(f"Missing {side} hand configuration for {robot_id}")
        names.extend(f"{side}_{name}" for name in chain.arm_joint_names + chain.hand_joint_names)
        posture.extend(chain.default_qpos)
        tips.update({f"{side}_{key}": f"{side}_{body}" for key, body in chain.fingertip_bodies.items()})

    # The two independent chains share one joint action, with no single-wrist IK target.
    return RobotConfig(
        robot_id=robot_id,
        display_name=f"Dual {rig.left.display_name} / {rig.right.display_name}",
        arm_id=rig.left.arm_id,
        hand_id=rig.left.hand_id,
        default_side="bimanual",
        supported_modes=["bimanual"],
        base_body="dual_base",
        bimanual=rig,
        joint_names=names,
        default_qpos=posture,
        num_actuated_joints=len(names),
        fingertip_bodies=tips,
    )


def load_dual_base(robot_id: str, task_id: str, directory: Path | None = None) -> DualBase | None:
    """Resolve a task layout at preparation time. Replay uses the serialized scene."""
    if not robot_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"Invalid robot ID: {robot_id!r}")
    path = (directory or REPO_ROOT / "configs/dual") / f"{robot_id.removeprefix('dual_')}.yaml"
    if not path.exists():
        return None
    layouts = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(layouts, dict):
        raise TypeError(f"Expected a task mapping in {path}")
    return DualBase.model_validate(layouts[task_id]) if task_id in layouts else None


def load_sim_config(sim_name: str = "unilab_motrix", config_dir: Path | None = None) -> dict[str, Any]:
    base = config_dir or (REPO_ROOT / "configs" / "sim")
    path = base / f"{sim_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Sim config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def register_functional_checker(name: str) -> Callable[[Callable[..., bool]], Callable[..., bool]]:
    """Register a physical success predicate for a task plugin."""

    def _wrap(fn: Callable[..., bool]) -> Callable[..., bool]:
        GLOBAL_REGISTRY.register("functional_checkers", name, fn)
        return fn

    return _wrap
