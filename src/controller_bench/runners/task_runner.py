"""Seeded task preparation and reporting shared by the three Part II tracks."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict
from math import isfinite
from statistics import fmean
from typing import Any

from ..adapters import BaseAgent, S0Controller, ToolOptions
from ..core.base_env import BaseTaskEnv
from ..core.base_track import BaseDatasetBuilder, BaseTrackEvaluator
from ..core.registry import load_robot_config
from ..core.taxonomy import TrackId
from ..core.types import EpisodeSpec
from ..metrics.agent_s0 import aggregate_agent_metrics
from ..runtime.managers import DescManager, SceneManager
from ..runtime.runtime import TaskRuntime
from ..tasks import SeedManager, get_task, list_tasks


class TaskDatasetBuilder(BaseDatasetBuilder):
    def __init__(self, track: TrackId):
        self.track_id = track

    def build(
        self,
        *,
        task_id: str,
        seed: int = 0,
        num_episodes: int = 1,
        skip_seeds: Iterable[int] = (),
        arm: str | None = None,
        hand: str | None = None,
        hand_xy: tuple[float, float] | None = None,
        hand_side: str | None = None,
        demo_video_path: str | None = None,
    ) -> list[EpisodeSpec]:
        if task_id not in list_tasks(self.track_id):
            raise ValueError(f"Unknown task {task_id!r} for {self.track_id.value}")
        episodes = []
        seen = set()
        for current in SeedManager(seed, num_episodes, skip_seeds=skip_seeds):
            task = get_task(task_id)
            episode = task.build_episode(self.track_id, seed=current, demo_video_path=demo_video_path)
            if episode.track != self.track_id or episode.episode_id in seen:
                raise ValueError("Task returned a mismatched track or duplicate episode ID")
            if any(goal.skill not in task.available_skills for goal in episode.goals):
                raise ValueError(f"Undeclared evaluation goal skill for task {task_id!r}")
            scene = episode.scene
            if hand_side is not None:
                if hand_side not in {"left", "right"} or scene.hand_mode == "bimanual":
                    raise ValueError("hand_side requires a single arm and left or right")
                scene.hand_mode = f"single_{hand_side}"
                episode.episode_id += f"_{hand_side}"
            if any(v is not None for v in (arm, hand, hand_xy, hand_side)):
                original = load_robot_config(scene.robot_id, hand_mode=scene.hand_mode)
                if not original.arm_id or any(g.target_robot_qpos is not None for g in episode.goals):
                    raise ValueError("Arm selection requires a mounted arm task with Cartesian goals")
                config = load_robot_config(f"{arm or original.arm_id}_{hand or original.hand_id}", hand_mode=scene.hand_mode)
                if scene.hand_mode not in config.supported_modes:
                    raise ValueError("Incompatible arm and hand configuration")
                # Always start a selected assembly at its calibrated posture.
                scene.robot_id = config.robot_id
                scene.initial_robot_qpos = None
                episode.episode_id += f"_{config.robot_id}"
                if config.bimanual:
                    if hand_xy is not None:
                        raise ValueError("Dual arm placement uses the rig base pose and spacing")
                    task.configure_bimanual(scene, config)
                else:
                    xy = hand_xy if hand_xy is not None else config.home_xy
                    if not config.mount or xy is None or len(xy) != 2 or not all(map(isfinite, xy)):
                        raise ValueError("Expected a mounted arm with a finite wrist XY target")
                    scene.initial_robot_base_pose = None
                    scene.arm_home_xy = xy
                    episode.episode_id += f"_{xy[0]}_{xy[1]}"
            elif scene.hand_mode == "bimanual" and scene.dual_base is None:
                task.configure_bimanual(scene, load_robot_config(scene.robot_id, hand_mode="bimanual"))
            seen.add(episode.episode_id)
            episode.metadata.update(task_id=task_id, seed=current)
            SceneManager().configure(episode)
            DescManager().configure(episode)
            episodes.append(episode)
        if not episodes:
            raise ValueError("All requested episode seeds were skipped")
        return episodes


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in results if r["status"] == "ok"]
    return {
        "count": len(results),
        "incomplete": len(results) - len(scored),
        "api_validity": fmean(r["api_valid"] for r in results),
        "success_rate": fmean(r["success"] for r in scored) if scored else None,
        "mean_score_0_100": fmean(r["score_0_100"] for r in scored) if scored else None,
    }


class TaskEvaluator(BaseTrackEvaluator):
    def __init__(self, track: TrackId):
        self.track_id = track

    def evaluate(
        self,
        episodes: list[EpisodeSpec],
        controller: S0Controller,
        *,
        agent: BaseAgent,
        backend_type: str | None = None,
        physics_hz: int | None = None,
        max_steps: int | None = None,
        closed_loop: bool = False,
        feedback_interval: int | None = None,
        single_pass: bool = False,
        tool_options: ToolOptions | None = None,
    ) -> dict[str, Any]:
        if not isinstance(agent, BaseAgent):
            raise TypeError("agent must be an explicit BaseAgent instance")
        if not episodes or any(ep.track != self.track_id for ep in episodes):
            raise ValueError(f"Expected a nonempty {self.track_id.value} dataset")
        runtime = TaskRuntime(BaseTaskEnv(backend_type=backend_type, physics_hz=physics_hz))
        results = []
        by_task = defaultdict(list)
        for episode in episodes:
            row = runtime.run_episode(
                episode,
                controller,
                agent=agent,
                max_steps=max_steps,
                closed_loop=closed_loop,
                feedback_interval=feedback_interval,
                single_pass=single_pass,
                tool_options=tool_options,
            )
            results.append(row)
            by_task[row["task_id"]].append(row)

        header = self.make_header(controller.manifest, self.track_id, len(results))
        if tool_options:
            header["tool_options"] = asdict(tool_options)
            if tool_options.mode == "ik":
                header["controller"] = {"name": "IK", "robot_id": results[0]["robot_id"]}
                header["leaderboard_bucket"] = "IK | " + tool_options.observation
        return {
            **header,
            "agent": type(agent).__name__,
            "sim_backend": f"unilab[{runtime.env.backend_type}]",
            "summary": {
                "overall": _summarize(results),
                "by_task": {name: _summarize(rows) for name, rows in by_task.items()},
            },
            "agent_s0_metrics": aggregate_agent_metrics(results),
            "agent_s0_metrics_by_task": {
                name: aggregate_agent_metrics(rows) for name, rows in by_task.items()
            },
            "episodes": results,
        }
