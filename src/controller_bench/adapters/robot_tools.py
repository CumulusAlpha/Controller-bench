"""Episode-scoped, declarative robot tools for the upper-level agent."""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    ValidationError,
    create_model,
    field_validator,
)

from ..core.taxonomy import ControllerManifest, GoalType
from ..core.types import GoalSpec, Pose6D


class ToolValidationError(ValueError):
    """The caller can correct the tool name or arguments without executing anything."""


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Pose(_Arguments):
    """World position in metres and a unit quaternion in WXYZ order."""

    pos: list[FiniteFloat] = Field(min_length=3, max_length=3)
    quat_wxyz: list[FiniteFloat] = Field(min_length=4, max_length=4)

    @field_validator("quat_wxyz")
    @classmethod
    def _unit_quaternion(cls, value: list[float]) -> list[float]:
        norm = math.hypot(*value)
        if not math.isclose(norm, 1.0, abs_tol=1e-3):
            raise ValueError("expected a unit quaternion in WXYZ order")
        return [x / norm for x in value]


def _vector(size: int) -> Any:
    return Annotated[list[FiniteFloat], Field(min_length=size, max_length=size)]


def _choices(names: tuple[str, ...]) -> Any:
    if not names or any(
        not isinstance(name, str) or not name.strip() for name in names
    ):
        raise ValueError("Tool choices must contain nonempty strings")
    return Literal[names]


class RobotTools:
    """Build and validate a public tool set without exposing an episode or scoring data.

    S0 workers may opt into a narrower skill list via metadata.supported_skills
    and provide a public, single-line metadata.control_s0_description.
    """

    def __init__(
        self,
        *,
        mode: str,
        manifest: ControllerManifest,
        skills: tuple[str, ...],
        object_names: tuple[str, ...],
        joint_count: int,
        arm_joint_count: int,
        rgb_cameras: tuple[str, ...] = (),
        observation: str,
        max_tool_steps: int,
    ) -> None:
        if mode not in ("ik", "s0") or observation not in (
            "proprio",
            "state",
            "vision",
        ):
            raise ValueError("Unknown robot tool mode or observation")
        if type(max_tool_steps) is not int or max_tool_steps < 1:
            raise ValueError("max_tool_steps must be a positive integer")
        if type(arm_joint_count) is not int or arm_joint_count < 0:
            raise ValueError("Expected a nonnegative arm joint count")
        if type(joint_count) is not int or joint_count <= arm_joint_count:
            raise ValueError("Expected a positive number of finger joints")

        self._schemas: list[dict] = []
        self._models: dict[str, type[BaseModel]] = {}
        self._goal_number = 0
        steps = Annotated[
            int, Field(ge=1, le=max_tool_steps, description="Control steps to execute")
        ]
        self._add("get_robot_state", "Read current joint and palm state.")
        if observation == "state":
            self._add(
                "get_object_state",
                "Read a scene object's state.",
                object_id=_choices(object_names),
            )
        elif observation == "vision":
            if not rgb_cameras:
                raise ValueError("Vision observation requires a declared RGB camera")
            self._add(
                "get_camera_image",
                "Read the current image of a named camera.",
                camera=_choices(rgb_cameras),
            )

        if mode == "ik":
            if not arm_joint_count:
                raise ValueError("IK tools require an actuated arm")
            self._add(
                "move_eef",
                "Move the palm using arm IK, keeping finger targets.",
                pose=_Pose,
                steps=steps,
            )
            fingers = joint_count - arm_joint_count
            self._add(
                "set_hand_joints",
                "Set finger angles in radians in hand actuator order.",
                joints=_vector(fingers),
                steps=steps,
            )
        else:
            supported = manifest.metadata.get("supported_skills", skills)
            if not isinstance(supported, (tuple, list)) or any(
                not isinstance(s, str) or not s.strip() for s in supported
            ):
                raise ValueError("supported_skills must be a list of skill names")
            common = tuple(s for s in skills if s in supported)
            if not common:
                raise ValueError("No common skill between S0 and task")
            description = (
                f"Run a {manifest.goal_type.value} skill on the selected S0 controller."
            )
            extra = manifest.metadata.get("control_s0_description", "")
            if (
                not isinstance(extra, str)
                or len(extra) > 512
                or (extra and not extra.isprintable())
            ):
                raise ValueError(
                    "control_s0_description must be short, printable public text"
                )
            targets: dict[str, Any] = {}
            if manifest.goal_type != GoalType.HAND_CENTRIC:
                targets["target_object_pose"] = _Pose
            if manifest.goal_type != GoalType.OBJECT_CENTRIC:
                targets["target_hand_pose"] = _Pose
                targets["target_robot_qpos"] = _vector(joint_count)
            self._target_fields = tuple(targets)
            self._add(
                "control_s0",
                f"{description} {extra}".strip(),
                targets=targets,
                skill=_choices(common),
                target_object_id=_choices(object_names),
                steps=steps,
            )

        self._add(
            "wait",
            "Hold the latest command for the requested control steps.",
            steps=steps,
        )
        self._add("finish", "End this attempt. Success is determined by physics.")

    def _add(
        self,
        name: str,
        description: str,
        *,
        targets: dict | None = None,
        **required: Any,
    ) -> None:
        fields = {key: (annotation, ...) for key, annotation in required.items()}
        if targets:
            if len(targets) == 1:
                fields["target_object_pose"] = (_Pose, ...)
            else:
                # An omitted field is allowed, but an explicit null is not.
                fields.update(
                    {key: (annotation, None) for key, annotation in targets.items()}
                )
                fields["target_contact_fingers"] = (
                    list[Annotated[str, Field(pattern=r"\S")]],
                    None,
                )
        model = create_model(name, __base__=_Arguments, **fields)
        schema = model.model_json_schema()
        for prop in schema["properties"].values():
            # Keep singleton and multi-choice fields uniform for tool clients.
            if "const" in prop:
                prop["enum"] = [prop.pop("const")]
            prop.pop("default", None)
        if targets and len(targets) > 1:
            schema["anyOf"] = [{"required": [key]} for key in targets]
        self._models[name] = model
        self._schemas.append(
            {"name": name, "description": description, "parameters": schema}
        )

    @property
    def schemas(self) -> list[dict]:
        return deepcopy(self._schemas)

    def validate(self, name: str, arguments: dict) -> dict:
        """Return typed inputs ready for ToolEnvironment, never model-supplied private fields."""
        if not isinstance(name, str) or name not in self._models:
            raise ToolValidationError("Tool not available in the active mode")
        if not isinstance(arguments, dict):
            raise ToolValidationError("Tool arguments must be a JSON object")
        try:
            data = (
                self._models[name]
                .model_validate(arguments)
                .model_dump(exclude_unset=True)
            )
        except ValidationError as exc:
            error = exc.errors(include_input=False, include_url=False)[0]
            field = ".".join(map(str, error["loc"]))
            raise ToolValidationError(f"{name}.{field}: {error['msg']}") from None
        if name == "move_eef":
            data["pose"] = Pose6D.model_validate(data["pose"])
        elif name == "control_s0":
            if not any(k in data for k in self._target_fields):
                raise ToolValidationError("control_s0 requires a pose or joint target")
            steps = data.pop("steps")
            self._goal_number += 1
            goal = GoalSpec(
                goal_id=f"control_s0_{self._goal_number}", max_steps=steps, **data
            )
            return {"goal": goal, "steps": steps}
        return data
