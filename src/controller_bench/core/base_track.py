"""Abstract base classes for per-track dataset builders and evaluators."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .taxonomy import ControllerManifest, TrackId
from .types import EpisodeResult, EpisodeSpec


class BaseDatasetBuilder(ABC):
    """Base class for every track `prepare_dataset.py`."""

    track_id: TrackId

    @abstractmethod
    def build(self, **kwargs: Any) -> list[EpisodeSpec]:
        """Build deterministic episodes for this track."""

    def save_dataset(
        self,
        episodes: list[EpisodeSpec],
        output_path: Path,
        *,
        extra_metadata: dict[str, Any] | None = None,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "controller-bench-v0.1",
            "track": self.track_id.value,
            "num_episodes": len(episodes),
            "metadata": extra_metadata or {},
            "episodes": [ep.model_dump(mode="json") for ep in episodes],
        }
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return output_path

    @staticmethod
    def load_dataset(dataset_path: Path) -> tuple[dict[str, Any], list[EpisodeSpec]]:
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
        episodes = [EpisodeSpec.model_validate(ep) for ep in raw.get("episodes", [])]
        meta = {k: v for k, v in raw.items() if k != "episodes"}
        return meta, episodes


class BaseTrackEvaluator(ABC):
    """Base class for every track `eval.py`."""

    track_id: TrackId

    @abstractmethod
    def evaluate(
        self,
        episodes: list[EpisodeSpec],
        controller: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run evaluation and return structured report dictionary."""

    @staticmethod
    def save_report(report: dict[str, Any], output_dir: Path, prefix: str = "eval_report") -> tuple[Path, Path]:
        from ..metrics.reporting import format_markdown_report

        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / f"{prefix}.json"
        md_path = output_dir / f"{prefix}.md"
        json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        md_path.write_text(format_markdown_report(report), encoding="utf-8")
        return json_path, md_path

    @staticmethod
    def make_header(manifest: ControllerManifest, track_id: TrackId, num_episodes: int) -> dict[str, Any]:
        return {
            "track": track_id.value,
            "controller": manifest.model_dump(mode="json"),
            "leaderboard_bucket": manifest.leaderboard_bucket(),
            "num_episodes": num_episodes,
        }
