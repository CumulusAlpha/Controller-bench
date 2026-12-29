"""BaseTaskEnv with full extension hooks for Tracks 1-6 (including backgrounds & functional checkers)."""

from __future__ import annotations

from typing import Any

from .registry import GLOBAL_REGISTRY
from .sim_backend import UniLabSimWrapper
from .types import (
    ActionCmd,
    BackgroundSpec,
    EpisodeSpec,
    FullSimState,
    GoalSpec,
    ObjectSpec,
    PerturbationEvent,
    PromptContext,
    RobotConfig,
    SceneSpec,
)


class BaseTaskEnv:
    """Unified benchmark environment base class across Tracks 1-6.

    Extension hooks explicitly reserved for future tracks (Tracks 4-6):
      - `build_background(bg_spec)` for tabletop/workbench/kitchen/lab/custom MJCF backgrounds
      - `build_objects(object_specs)` for multi-object & tool-use scenes
      - `build_robot(robot_config)` for multi-hand embodiments (Wuji Hand 2 / Allegro / LEAP / Sharpa)
      - `get_prompt_context()` for Track 4 language instructions & Track 6 demonstration videos
      - `check_functional_success(state, episode)` for Track 5/6 functional success predicates
    """

    def __init__(
        self,
        *,
        backend_type: str = "motrix",
        sim_dt: float = 0.002,
        substeps: int = 10,
        gravity: list[float] | None = None,
    ) -> None:
        self.backend_type = backend_type
        self.sim_dt = sim_dt
        self.substeps = substeps
        self.gravity = gravity or [0.0, 0.0, -9.81]
        self.sim: UniLabSimWrapper | None = None
        self.episode: EpisodeSpec | None = None
        self.active_goal_index: int = 0
        self.active_goal_override: GoalSpec | None = None
        self._hold_counter: int = 0

    def build_background(self, bg_spec: BackgroundSpec) -> BackgroundSpec:
        """Override in Track 4-6 environments to inject rich backgrounds, props, or cameras."""
        return bg_spec

    def build_objects(self, object_specs: list[ObjectSpec]) -> list[ObjectSpec]:
        """Override in Track 4-6 environments to augment or randomize scene objects."""
        return object_specs

    def build_robot(self, robot_config: RobotConfig | None) -> RobotConfig | None:
        """Override to customize robot parameters or swap hand embodiment."""
        return robot_config

    def reset(self, episode: EpisodeSpec) -> FullSimState:
        """Build the UniLab[Motrix] world for `episode` and reset to its initial state."""
        self.close()
        self.episode = episode
        self.active_goal_index = 0
        self.active_goal_override = None
        self._hold_counter = 0

        scene = SceneSpec(
            robot_id=episode.scene.robot_id,
            hand_mode=episode.scene.hand_mode,
            objects=self.build_objects(list(episode.scene.objects)),
            background=self.build_background(episode.scene.background),
            initial_hand_pose=episode.scene.initial_hand_pose,
            initial_robot_base_pose=episode.scene.initial_robot_base_pose,
            initial_robot_qpos=episode.scene.initial_robot_qpos,
        )

        self.sim = UniLabSimWrapper(
            scene,
            backend_type=self.backend_type,
            num_envs=1,
            sim_dt=self.sim_dt,
            substeps=self.substeps,
            gravity=self.gravity,
        )

        # Apply any reset-time physics_shift events (trigger_step == 0)
        rand_payload = None
        for ev in episode.events:
            if ev.event_type == "physics_shift" and ev.trigger_step == 0:
                rand_payload = self.sim.build_physics_shift_payload(
                    mass_scale=float(ev.params.get("mass_scale", 1.0)),
                    friction_scale=float(ev.params.get("friction_scale", 1.0)),
                    kp_scale=float(ev.params.get("kp_scale", 1.0)),
                    gravity_scale=float(ev.params.get("gravity_scale", 1.0)),
                )

        obj_poses = {o.name: o.initial_pose for o in scene.objects}
        state = self.sim.reset(
            robot_qpos=scene.initial_robot_qpos,
            object_poses=obj_poses,
            randomization=rand_payload,
        )

        for ev in episode.events:
            if ev.event_type == "actuator_fault" and ev.trigger_step == 0:
                self.apply_event(ev)

        return state

    @property
    def active_goal(self) -> GoalSpec:
        assert self.episode is not None
        if self.active_goal_override is not None:
            return self.active_goal_override
        idx = min(self.active_goal_index, len(self.episode.goals) - 1)
        return self.episode.goals[idx]

    def advance_goal(self) -> bool:
        """Advance to the next sub-goal without resetting physics (Track 2)."""
        assert self.episode is not None
        self._hold_counter = 0
        self.active_goal_override = None
        if self.active_goal_index + 1 < len(self.episode.goals):
            self.active_goal_index += 1
            return True
        return False

    def step(self, action: ActionCmd) -> FullSimState:
        assert self.sim is not None
        if action.mode in ("absolute_eef_pose", "delta_eef_pose") or (
            action.wrist_pose_target is not None and self.sim.robot_config.arm_joint_names
        ):
            raise ValueError("End-effector commands require TaskRuntime RobotManager conversion")
        if action.mode in ("joint_delta", "delta_qpos"):
            cur = self.sim.get_full_state().robot_qpos
            if self.sim.robot_config.arm_joint_names and len(cur) != len(action.joint_targets):
                raise ValueError("Arm deltas must cover every actuator")
            targets = [c + d for c, d in zip(cur, action.joint_targets)]
        else:
            targets = action.joint_targets
        return self.sim.step(targets)

    def apply_event(self, event: PerturbationEvent) -> dict[str, Any]:
        """Apply a mid-episode Track 3 event (goal switch, wrench, fault, physics shift, support)."""
        assert self.sim is not None and self.episode is not None
        info: dict[str, Any] = {"event_id": event.event_id, "event_type": event.event_type}

        if event.event_type == "goal_switch":
            new_goal_dict = event.params.get("new_goal")
            if isinstance(new_goal_dict, dict):
                self.active_goal_override = GoalSpec.model_validate(new_goal_dict)
                self._hold_counter = 0
                info["switched_to"] = self.active_goal_override.goal_id
        elif event.event_type == "external_force":
            body_name = str(event.params.get("body_name", self.episode.scene.objects[0].name))
            force = event.params.get("force_xyz", [0.0, 0.0, 0.0])
            torque = event.params.get("torque_xyz", [0.0, 0.0, 0.0])
            self.sim.apply_external_force(body_name, force, torque)
            info["force_xyz"] = force
        elif event.event_type == "actuator_fault":
            gain_scale = float(event.params.get("kp_scale", 0.5))
            act_ids = event.params.get("actuator_indices")
            self.sim.apply_actuator_fault(gain_scale, act_ids)
            info["kp_scale"] = gain_scale
        elif event.event_type == "support_removal":
            # Support removal event marker (pedestal retracted / unsupported phase)
            info["support_removed"] = True
        return info

    def compute_goal_errors(self, state: FullSimState, goal: GoalSpec | None = None) -> tuple[float, float]:
        """Return (position_error_m, orientation_error_rad) for the active goal."""
        g = goal or self.active_goal
        obj_pose = state.object_poses.get(g.target_object_id)
        if obj_pose is None and state.object_poses:
            obj_pose = next(iter(state.object_poses.values()))
        if obj_pose is None or g.target_object_pose is None:
            return 0.0, 0.0
        return (
            obj_pose.position_error(g.target_object_pose),
            obj_pose.orientation_error_rad(g.target_object_pose),
        )

    def check_goal_reached(self, state: FullSimState, goal: GoalSpec | None = None) -> bool:
        """Check whether the current goal is reached and stably held for `goal.hold_steps`."""
        g = goal or self.active_goal
        pos_err, rot_err = self.compute_goal_errors(state, g)
        within = pos_err <= g.pos_tol_m and rot_err <= g.rot_tol_rad
        if within:
            self._hold_counter += 1
        else:
            self._hold_counter = 0
        return self._hold_counter >= max(1, g.hold_steps)

    def check_dropped(self, state: FullSimState) -> bool:
        """Check if the manipulated object fell below the episode drop height."""
        assert self.episode is not None
        if not state.object_poses:
            return False
        primary = next(iter(state.object_poses.values()))
        return float(primary.pos[2]) < float(self.episode.drop_height_m)

    def get_prompt_context(self) -> PromptContext:
        """Reserved accessor for Track 4 language instructions & Track 6 human demo videos."""
        assert self.episode is not None
        return self.episode.prompt

    def check_functional_success(self, state: FullSimState) -> bool:
        """Reserved functional success predicate for Track 5 & Track 6.

        Tracks 1-3 use geometric `check_goal_reached`; Tracks 5-6 look up a registered
        functional checker via `episode.prompt.functional_checker_id` or override this method.
        """
        assert self.episode is not None
        checker_id = self.episode.prompt.functional_checker_id
        if checker_id:
            fn = GLOBAL_REGISTRY.get("functional_checkers", checker_id)
            return bool(fn(state, self.episode))
        return self.check_goal_reached(state)

    def close(self) -> None:
        if self.sim is not None:
            self.sim.close()
            self.sim = None
