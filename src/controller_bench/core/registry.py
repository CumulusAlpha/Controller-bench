"""Central registry for robot configs, tracks, controllers, and future functional checkers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import yaml

from .types import RobotConfig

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


def load_robot_config(robot_id: str = "wuji2", config_dir: Path | None = None) -> RobotConfig:
    base = config_dir or (REPO_ROOT / "configs" / "robots")
    if not robot_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"Invalid robot ID: {robot_id!r}")
    path = base / f"{robot_id}.yaml"
    if path.is_file():
        return RobotConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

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
    hand = load_robot_config(hand_id, base)
    if arm_id not in hand.arm_mounts:
        raise ValueError(f"Missing arm_mounts.{arm_id} in {hand_id}.yaml")
    if not hand.eef_body or not hand.model_name or hand.home_xy is None or not hand.mjcf_candidates:
        raise ValueError(f"Missing hand mounting information for {hand_id}")
    arm = yaml.safe_load((arms / f"{arm_id}.yaml").read_text(encoding="utf-8"))
    if len(arm["joint_names"]) != len(arm["default_qpos"]) or len(hand.joint_names) != len(hand.default_qpos):
        raise ValueError(f"Default posture does not match joint names for {robot_id}")
    prefix = f"{hand_id}:"
    return RobotConfig(
        robot_id=robot_id,
        display_name=f"{arm['display_name']} + {hand.display_name}",
        mjcf_candidates=[arm["mjcf"]],
        base_body=arm["base_body"],
        base_yaw_rad=arm["base_yaw_rad"],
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
        default_qpos=arm["default_qpos"] + hand.default_qpos,
        num_actuated_joints=len(arm["joint_names"]) + len(hand.joint_names),
        eef_bias_compensation=True,
    )


def load_sim_config(sim_name: str = "unilab_motrix", config_dir: Path | None = None) -> dict[str, Any]:
    base = config_dir or (REPO_ROOT / "configs" / "sim")
    path = base / f"{sim_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Sim config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def register_functional_checker(name: str) -> Callable[[Callable[..., bool]], Callable[..., bool]]:
    """Decorator reserved for Track 5/6 functional success checkers."""

    def _wrap(fn: Callable[..., bool]) -> Callable[..., bool]:
        GLOBAL_REGISTRY.register("functional_checkers", name, fn)
        return fn

    return _wrap
