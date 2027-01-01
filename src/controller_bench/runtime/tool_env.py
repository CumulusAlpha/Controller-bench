"""Execute validated Part II tools in one live TaskRuntime session."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.types import ActionCmd, GoalSpec
from .robot import IKTargetError
from .tool_camera import CameraUnavailable, render_rgb

if TYPE_CHECKING:
    from ..adapters import S0Controller
    from ..tasks import BaseTask
    from .runtime import TaskRuntime


class ToolExecutionError(ValueError):
    """A recoverable command error, distinct from a simulator or checker fault."""


class ToolEnvironment:
    """The caller owns the session and controller. Only actions advance physics."""

    def __init__(
        self,
        runtime: TaskRuntime,
        task: BaseTask,
        controller: S0Controller,
        *,
        mode: str,
        budget: int,
        max_tool_steps: int,
        observation: str,
    ) -> None:
        if mode not in ("ik", "s0") or observation not in ("proprio", "state", "vision"):
            raise ValueError("Invalid tool mode or observation policy")
        if mode == "ik" and not runtime.robot_manager.arm:
            raise ValueError("IK tools require an actuated arm")
        if any(type(n) is not int or n < 1 for n in (budget, max_tool_steps)):
            raise ValueError("Tool and episode step budgets must be positive integers")
        self.runtime = runtime
        self.task = task
        self.controller = controller
        self.mode = mode
        self.observation = observation
        self.budget = min(budget, runtime.scene_manager.episode.max_episode_steps)
        self.max_tool_steps = max_tool_steps
        self.state = runtime.scene_manager.initial_state
        self.steps = 0
        self.action_modes: set[str] = set()
        if mode == "ik":
            self._ik_target = ActionCmd(
                wrist_pose_target=self.state.hand_pose.model_copy(deep=True),
                joint_targets=[self.state.robot_qpos[i] for i in runtime.robot_manager.hand],
            )

    @property
    def remaining(self) -> int:
        return self.budget - self.steps

    @property
    def done(self) -> bool:
        evaluation = self.runtime.evaluation_manager
        return self.remaining == 0 or evaluation.done or bool(evaluation.missing_signals)

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self.done:
            raise ToolExecutionError("Episode has ended")
        before = self.steps
        data: dict[str, Any] = {}
        if name == "get_robot_state":
            data = self.state.model_dump(
                mode="json", include={"robot_qpos", "robot_qvel", "hand_pose", "fingertip_poses"}
            )
        elif name == "get_object_state" and self.observation == "state":
            key = args["object_id"]
            pose = self.state.object_poses.get(key)
            if pose is None:
                raise ToolExecutionError("Object pose unavailable")
            data = {"object_id": key, "pose": pose.model_dump(mode="json")}
            if key in self.state.object_linvels:
                data["linvel"] = list(self.state.object_linvels[key])
            if key in self.state.object_angvels:
                data["angvel"] = list(self.state.object_angvels[key])
        elif name == "get_camera_image" and self.observation == "vision":
            camera = args["camera"]
            data = {"camera": camera, "image": self._camera_image(camera)}
        elif name == "finish":
            # A declaration cannot bypass the physical success predicate.
            self.runtime.evaluation_manager.failure_reason = "agent_finished"
        elif (
            name == "wait"
            or (name == "control_s0" and self.mode == "s0")
            or (name in ("move_eef", "set_hand_joints") and self.mode == "ik")
        ):
            steps = args["steps"]
            if type(steps) is not int or not 1 <= steps <= self.max_tool_steps:
                raise ToolExecutionError("Invalid tool step count")
            completed = self._run(name, args, min(steps, self.remaining))
            if name == "control_s0":
                data["skill_done"] = completed
        else:
            raise ToolExecutionError("Tool unavailable for this mode or observation policy")
        return {
            **data,
            "steps_taken": self.steps - before,
            "remaining_steps": self.remaining,
            "done": self.done,
        }

    def _camera_image(self, name: str) -> list:
        cameras = self.runtime.scene_manager.episode.scene.background.cameras
        camera = next((c for c in cameras if c.name == name and "rgb" in c.modalities), None)
        if camera is None or camera.width < 1 or camera.height < 1:
            raise ToolExecutionError("No declared RGB camera with this name")
        frame = self.state.camera_frames.get(name)
        if isinstance(frame, dict):
            frame = frame.get("rgb")
        if frame is None:
            try:
                frame = render_rgb(self.runtime.env.sim, camera)
            except CameraUnavailable as exc:
                raise ToolExecutionError(str(exc)) from exc
        image = np.asarray(frame)
        if image.shape != (camera.height, camera.width, 3):
            raise ToolExecutionError("Camera frame does not match its declared RGB dimensions")
        return image.tolist()

    def _start_skill(self, goal: GoalSpec) -> None:
        # Tool goals have already been validated against the controller's goal type.
        # Preserve their order for ObservationManager, independently of evaluation goals.
        plan = self.runtime.plan_manager
        if not plan.goals:
            episode = self.runtime.scene_manager.episode
            meta = {
                "episode_id": episode.episode_id,
                "track": episode.track.value,
                "skill": goal.skill,
                "split": episode.split.value,
                "robot_id": episode.scene.robot_id,
            }
            if self.runtime.robot_manager.arm or self.runtime.robot_manager.floating_wrist:
                meta["action_schema"] = self.runtime.robot_manager.action_schema()
            self.controller.reset(meta)
        plan.index = len(plan.goals)
        plan.goals.append(goal.model_copy(deep=True))

    def _run(self, name: str, args: dict[str, Any], count: int) -> bool | None:
        if name == "control_s0":
            self._start_skill(args["goal"])
            for _ in range(count):
                obs = self.runtime.observation_manager.observe(self.state, self.controller)
                action = self.controller.act(obs)
                self._step(action)
                if action.metadata.get("skill_done") is True:
                    return True
                if self.done:
                    break
            return False

        if self.mode == "ik":
            action = ActionCmd(
                wrist_pose_target=args["pose"].model_copy(deep=True)
                if name == "move_eef"
                else self._ik_target.wrist_pose_target,
                joint_targets=args["joints"]
                if name == "set_hand_joints"
                else self._ik_target.joint_targets,
            )
        else:
            # Freeze the last absolute targets, never replay a delta command.
            targets = self.runtime.robot_manager.last_joint_targets
            action = ActionCmd(joint_targets=targets if targets is not None else self.state.robot_qpos)
        for _ in range(count):
            self._step(action)
            if self.mode == "ik":
                # Commit only after IK succeeds, so a rejected pose cannot poison wait.
                self._ik_target = action
            if self.done:
                break

    def _step(self, action: ActionCmd) -> None:
        try:
            self.state = self.runtime.step(self.task, self.state, action)
        except IKTargetError as exc:
            raise ToolExecutionError("IK could not reach this target") from exc
        self.steps += 1
        self.action_modes.add(action.mode if action.wrist_pose_target is None else f"{action.mode}+wrist")
