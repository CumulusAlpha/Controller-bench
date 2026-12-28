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


def load_robot_config(robot_id: str = "wuji_hand_v2", config_dir: Path | None = None) -> RobotConfig:
    base = config_dir or (REPO_ROOT / "configs" / "robots")
    path = base / f"{robot_id}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Robot config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return RobotConfig.model_validate(data)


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
