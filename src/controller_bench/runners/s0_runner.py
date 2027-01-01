"""Closed-loop S0 Runner supporting Track 1 (atomic), Track 2 (chained), and Track 3 (event-driven)."""

from __future__ import annotations

import numpy as np

from ..adapters.controller_api import S0Controller
from ..adapters.obs_filter import filter_observation_for_manifest
from ..core.base_env import BaseTaskEnv
from ..core.types import EpisodeResult, EpisodeSpec, StepRecord
from ..runtime.control import ControlScheduler
from ..runtime.robot import RobotManager


class S0Runner:
    """Executes an `EpisodeSpec` with a taxonomy-filtered `S0Controller` inside `BaseTaskEnv`."""

    def __init__(self, env: BaseTaskEnv) -> None:
        self.env = env

    def run_episode(
        self,
        episode: EpisodeSpec,
        controller: S0Controller,
        *,
        max_steps_override: int | None = None,
    ) -> tuple[EpisodeResult, list[StepRecord]]:
        state = self.env.reset(episode)
        robot = RobotManager()
        robot.bind_env(self.env)
        scheduler = ControlScheduler(robot, controller)
        scheduler.reset(episode, episode.skill, len(episode.goals))

        def observe(sample):
            obs = filter_observation_for_manifest(
                episode_id=episode.episode_id,
                active_goal_index=self.env.active_goal_index,
                state=sample,
                goal=self.env.active_goal,
                manifest=controller.manifest,
            )
            obs.proprio.update(robot.proprio(sample))
            return obs

        max_steps = max_steps_override or episode.max_episode_steps
        records: list[StepRecord] = []
        prev_action: np.ndarray | None = None
        action_deltas: list[float] = []

        goals_completed = 0
        dropped = False
        goal_step_counter = 0

        # Track 3 telemetry
        switch_triggered_step: int | None = None
        pre_switch_err: float | None = None
        response_latency_steps: int | None = None
        settling_steps: int | None = None
        disturbance_triggered_step: int | None = None
        recovered_after_disturbance: bool | None = None

        triggered_once: set[str] = set()
        initial_pos_err, initial_rot_err = self.env.compute_goal_errors(state)

        for step_idx in range(1, max_steps + 1):
            goal_step_counter += 1
            active_goal = self.env.active_goal
            events_now: list[str] = []

            for ev in episode.events:
                if ev.trigger_step == 0 and ev.event_type in {"physics_shift", "actuator_fault"}:
                    continue
                is_active_window = ev.trigger_step <= step_idx < ev.trigger_step + max(1, ev.duration_steps)
                should_fire = False
                if ev.event_type == "external_force":
                    should_fire = is_active_window
                elif ev.event_id not in triggered_once:
                    if ev.trigger_progress is not None and initial_rot_err > 1e-4:
                        _, cur_rot = self.env.compute_goal_errors(state)
                        progress = 1.0 - (cur_rot / max(initial_rot_err, 1e-4))
                        should_fire = progress >= ev.trigger_progress or step_idx >= ev.trigger_step
                    else:
                        should_fire = step_idx >= ev.trigger_step

                if should_fire:
                    self.env.apply_event(ev)
                    events_now.append(ev.event_id)
                    if ev.event_type != "external_force":
                        triggered_once.add(ev.event_id)
                    if ev.event_type == "goal_switch" and switch_triggered_step is None:
                        switch_triggered_step = step_idx
                        _, pre_switch_err = self.env.compute_goal_errors(state)
                    if ev.event_type == "external_force" and disturbance_triggered_step is None:
                        disturbance_triggered_step = step_idx

            active_goal = self.env.active_goal
            state = scheduler.advance(state, observe)
            act_vec = np.asarray(robot.last_joint_targets, dtype=np.float64)
            delta = float(np.linalg.norm(act_vec - prev_action)) if prev_action is not None else 0.0
            if prev_action is not None:
                action_deltas.append(delta)
            prev_action = act_vec

            pos_err, rot_err = self.env.compute_goal_errors(state, active_goal)
            dropped = self.env.check_dropped(state)
            reached = (not dropped) and self.env.check_goal_reached(state, active_goal)

            if switch_triggered_step is not None:
                if (
                    response_latency_steps is None and pre_switch_err is not None
                    and (rot_err < pre_switch_err - 0.02 or pos_err < active_goal.pos_tol_m)
                ):
                    response_latency_steps = step_idx - switch_triggered_step
                if settling_steps is None and reached:
                    settling_steps = step_idx - switch_triggered_step

            records.append(
                StepRecord(
                    step_index=step_idx,
                    active_goal_index=self.env.active_goal_index,
                    pos_error_m=pos_err,
                    rot_error_rad=rot_err,
                    dropped=dropped,
                    goal_reached=reached,
                    action_l2_delta=delta,
                    events_triggered=events_now,
                )
            )

            if dropped:
                break

            if reached:
                goals_completed += 1
                if self.env.active_goal_override is not None:
                    break
                if self.env.advance_goal():
                    goal_step_counter = 0
                else:
                    break
            elif goal_step_counter >= active_goal.max_steps and len(episode.goals) > 1:
                break

        final_pos = records[-1].pos_error_m if records else initial_pos_err
        final_rot = records[-1].rot_error_rad if records else initial_rot_err
        total_goals = len(episode.goals)
        success = (not dropped) and (goals_completed >= total_goals)

        if disturbance_triggered_step is not None:
            recovered_after_disturbance = (not dropped) and (
                final_pos <= self.env.active_goal.pos_tol_m * 1.5
            )

        extra_metrics: dict[str, float] = {
            "prefix_ratio": float(goals_completed / max(1, total_goals)),
        }
        if switch_triggered_step is not None:
            extra_metrics["goal_switch_success"] = 1.0 if (settling_steps is not None and not dropped) else 0.0
            extra_metrics["response_latency_s"] = (
                float(response_latency_steps * self.env.sim.control_dt)
                if (response_latency_steps is not None and self.env.sim is not None)
                else float("nan")
            )
            extra_metrics["settling_time_s"] = (
                float(settling_steps * self.env.sim.control_dt)
                if (settling_steps is not None and self.env.sim is not None)
                else float("nan")
            )
        if recovered_after_disturbance is not None:
            extra_metrics["recovery_success"] = 1.0 if recovered_after_disturbance else 0.0

        result = EpisodeResult(
            episode_id=episode.episode_id,
            track=episode.track,
            skill=episode.skill,
            split=episode.split,
            source_dataset=episode.source_dataset,
            success=success,
            dropped=dropped,
            steps_taken=len(records),
            goals_completed=goals_completed,
            total_goals=total_goals,
            final_pos_error_m=final_pos,
            final_rot_error_rad=final_rot,
            mean_action_smoothness=float(np.mean(action_deltas)) if action_deltas else 0.0,
            metrics=extra_metrics,
            metadata={**episode.metadata, "timing": scheduler.report()},
        )
        return result, records
