"""Unified data schemas shared across Tracks 1-6 (including future background & Agent hooks)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, FiniteFloat, field_validator, model_validator

from .taxonomy import SplitTag, TrackId


class Pose6D(BaseModel):
    """6D rigid pose with position (m) and unit quaternion [w, x, y, z]."""

    pos: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.3])
    quat_wxyz: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])

    @classmethod
    def from_pos_quat_xyzw(cls, pos: list[float], quat_xyzw: list[float]) -> "Pose6D":
        x, y, z, w = [float(v) for v in quat_xyzw]
        norm = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
        return cls(pos=[float(v) for v in pos], quat_wxyz=[w / norm, x / norm, y / norm, z / norm])

    @classmethod
    def from_matrix(cls, mat: np.ndarray) -> "Pose6D":
        from scipy.spatial.transform import Rotation

        pos = [float(v) for v in mat[:3, 3]]
        xyzw = Rotation.from_matrix(mat[:3, :3]).as_quat()
        return cls.from_pos_quat_xyzw(pos, xyzw.tolist())

    def position_error(self, other: "Pose6D") -> float:
        a = np.asarray(self.pos, dtype=np.float64)
        b = np.asarray(other.pos, dtype=np.float64)
        return float(np.linalg.norm(a - b))

    def orientation_error_rad(self, other: "Pose6D") -> float:
        q1 = np.asarray(self.quat_wxyz, dtype=np.float64)
        q2 = np.asarray(other.quat_wxyz, dtype=np.float64)
        n1 = np.linalg.norm(q1) or 1.0
        n2 = np.linalg.norm(q2) or 1.0
        dot = float(np.clip(abs(np.dot(q1 / n1, q2 / n2)), 0.0, 1.0))
        return float(2.0 * math.acos(dot))


class CameraConfig(BaseModel):
    """Camera placement specification (used by Vision-based S0 & Tracks 4-6)."""

    name: str
    pos: list[float]
    quat_wxyz: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    fovy: float = 58.0
    width: int = 256
    height: int = 256
    modalities: list[Literal["rgb", "depth", "segmentation"]] = Field(
        default_factory=lambda: ["rgb", "depth"]
    )


class BackgroundSpec(BaseModel):
    """Reserved background & environment specification for Tracks 1-6.

    - Track 1-3: defaults to `preset="empty"` or `preset="tabletop"`.
    - Track 4-6: can mount rich functional backgrounds (`lab`, `kitchen`, `workbench`,
      or a custom MJCF file with static/articulated props, lighting, and distractors).
    """

    preset: Literal["empty", "tabletop", "workbench", "kitchen", "lab", "home", "custom"] = "tabletop"
    mjcf_path: str | None = None
    kitchen_offset_y_m: FiniteFloat = 0.0
    table_height: float = 0.0
    table_size_xy: list[float] = Field(default_factory=lambda: [1.0, 0.8])
    table_center_xy: list[float] = Field(default_factory=lambda: [0.0, 0.0])
    enable_support_pedestal: bool = False
    pedestal_height: float = 0.22
    static_props: list[dict[str, Any]] = Field(default_factory=list)
    articulated_fixtures: list[dict[str, Any]] = Field(default_factory=list)
    cameras: list[CameraConfig] = Field(default_factory=list)
    distractors: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def home(
        cls, *, static_props: list[dict[str, Any]] | None = None, mjcf_path: str | None = None
    ) -> BackgroundSpec:
        """Walnut dining table and kitchen, with an optional task fixture."""
        return cls(
            preset="home",
            table_center_xy=[0.0, 0.38],
            table_size_xy=[1.4, 1.6],
            static_props=static_props or [],
            mjcf_path=mjcf_path,
        )

    @classmethod
    def workbench(cls, *, static_props: list[dict[str, Any]] | None = None) -> BackgroundSpec:
        """Shared four-leg arm workstation. The robot base and working surface stay at Z=0."""
        return cls(
            preset="workbench",
            table_center_xy=[0.0, 0.38],
            table_size_xy=[1.4, 1.6],
            static_props=static_props or [],
        )


class ObjectPart(BaseModel):
    """One collision primitive or a visual mesh, relative to the object frame."""

    name: str
    shape: Literal["box", "cylinder", "capsule", "sphere", "mesh", "sdf"]
    size: list[float] = Field(default_factory=list)
    mesh_path: str | None = None
    pose: Pose6D = Field(default_factory=lambda: Pose6D(pos=[0, 0, 0]))
    mass_fraction: float = Field(ge=0, le=1)
    rgba: list[float]
    contype: int = Field(default=1, ge=0)
    conaffinity: int = Field(default=1, ge=0)
    contact_time_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class VerticalSlide(BaseModel):
    """World-Z guide. Travel is measured downwards from the initial position."""

    travel_m: float = Field(gt=0)
    friction_n: float = Field(ge=0)
    damping: float = Field(ge=0)


class PassiveHinge(BaseModel):
    """Passive rotation, optionally advancing along the same axis as a lead screw."""

    axis: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    travel_rad: float = Field(gt=0, allow_inf_nan=False)
    friction_nm: float = Field(ge=0, allow_inf_nan=False)
    lead_m_per_turn: FiniteFloat = Field(default=0, ge=0)
    damping: float = Field(ge=0, allow_inf_nan=False)

    @field_validator("axis")
    @classmethod
    def unit_axis(cls, value):
        if not math.isclose(math.hypot(*value), 1.0, abs_tol=1e-6):
            raise ValueError("Hinge axis must be a unit vector")
        return value


class ObjectSpec(BaseModel):
    """Manipulated rigid (or future articulated) object specification."""

    object_id: str
    name: str = "target_object"
    category: str = "cuboid"
    parts: list[ObjectPart] = Field(default_factory=list)
    vertical_slide: VerticalSlide | None = None
    hinge: PassiveHinge | None = None
    geometry_type: Literal["box", "cylinder", "sphere", "capsule", "mesh"] = "box"
    size: list[float] = Field(default_factory=lambda: [0.03, 0.03, 0.03])
    mesh_path: str | None = None
    mass: float = 0.08
    friction: list[float] = Field(default_factory=lambda: [0.9, 0.005, 0.0001])
    rgba: list[float] = Field(default_factory=lambda: [0.85, 0.35, 0.2, 1.0])
    initial_pose: Pose6D = Field(default_factory=Pose6D)


class HandMount(Pose6D):
    """Explicit pose of the hand root in the arm's terminal link frame."""

    pos: list[FiniteFloat] = Field(min_length=3, max_length=3)
    quat_wxyz: list[FiniteFloat] = Field(min_length=4, max_length=4)

    @field_validator("quat_wxyz")
    @classmethod
    def unit_quaternion(cls, values: list[float]) -> list[float]:
        if not math.isclose(math.hypot(*values), 1.0, abs_tol=1e-5):
            raise ValueError("Hand mount requires a unit WXYZ quaternion")
        return values


class HandSideConfig(BaseModel):
    model_name: str
    base_body: str
    eef_body: str
    arm_mounts: dict[str, HandMount]
    fingertip_bodies: dict[str, str]
    joint_names: list[str]


class HandConfig(BaseModel):
    robot_id: str
    display_name: str
    default_side: Literal["left", "right"] = "right"
    left_mjcf: str
    right_mjcf: str
    left: HandSideConfig
    right: HandSideConfig
    home_xy: tuple[FiniteFloat, FiniteFloat]
    default_qpos: list[FiniteFloat]


class ArmPosture(BaseModel):
    base_yaw_rad: FiniteFloat
    default_qpos: list[FiniteFloat]


class RobotConfig(BaseModel):
    """Resolved standalone hand or arm and hand assembly."""

    robot_id: str = "wuji2"
    display_name: str = "Wuji Hand 2.2"
    status: Literal["active", "reserved"] = "active"
    floating_wrist: bool = False
    default_side: Literal["right", "left", "bimanual"] = "right"
    supported_modes: list[str] = Field(default_factory=lambda: ["single_right"])
    base_body: str = "right_palm_link"
    mjcf_candidates: list[str] = Field(default_factory=list)
    # Explicit partitions, independent of the simulator actuator order.
    arm_joint_names: list[str] = Field(default_factory=list)
    hand_joint_names: list[str] = Field(default_factory=list)
    eef_body: str | None = None
    model_name: str | None = None
    home_xy: tuple[float, float] | None = None
    arm_mounts: dict[str, HandMount] = Field(default_factory=dict)
    mounted_hand_model: str | None = None
    arm_id: str | None = None
    hand_id: str | None = None
    hand_root: str | None = None
    hand_mjcf: str | None = None
    flange_body: str | None = None
    mount: Pose6D | None = None
    base_yaw_rad: float = 0.0
    base_radius_m: float = Field(default=0.0, ge=0)
    eef_bias_compensation: bool = False
    wrist_camera: str | None = None
    num_actuated_joints: int = 20
    joint_names: list[str] = Field(default_factory=list)
    fingertip_bodies: dict[str, str] = Field(default_factory=dict)
    default_qpos: list[float] = Field(default_factory=list)
    notes: str = ""
    bimanual: BimanualConfig | None = None


class DualBase(BaseModel, extra="forbid", frozen=True):
    """World positions of two level, symmetric bases in metres."""

    left: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    right: tuple[FiniteFloat, FiniteFloat, FiniteFloat]

    @model_validator(mode="after")
    def validate_symmetry(self):
        x, y, z = self.right
        if x <= 0 or self.left != (-x, y, z):
            raise ValueError("Expected mirror-symmetric bases with identical Y and Z")
        return self

    @property
    def spacing(self) -> float:
        return 2 * self.right[0]


class BimanualConfig(BaseModel):
    """Two mounted chains. Their origins are symmetric about the rig's Y axis."""

    base_spacing_m: FiniteFloat = Field(gt=0)
    base_y_m: FiniteFloat
    base_z_m: FiniteFloat = 0.0
    left: RobotConfig
    right: RobotConfig

    def placed(self, layout: DualBase) -> BimanualConfig:
        _, y, z = layout.right
        return self.model_copy(update={"base_spacing_m": layout.spacing, "base_y_m": y, "base_z_m": z})

    def base_xy(self, side: Literal["left", "right"]) -> tuple[float, float]:
        sign = -1 if side == "left" else 1
        return sign * self.base_spacing_m / 2, self.base_y_m


class SceneSpec(BaseModel):
    """Complete scene description: robot + objects + background."""

    robot_id: str = "wuji2"
    hand_mode: Literal["single_right", "single_left", "bimanual"] = "single_right"
    objects: list[ObjectSpec] = Field(default_factory=list)
    background: BackgroundSpec = Field(default_factory=BackgroundSpec)
    initial_hand_pose: Pose6D = Field(
        default_factory=lambda: Pose6D(pos=[0.0, 0.0, 0.25], quat_wxyz=[1.0, 0.0, 0.0, 0.0])
    )
    initial_robot_qpos: list[float] | None = None
    initial_robot_base_pose: Pose6D | None = None
    dual_base: DualBase | None = None
    arm_home_xy: tuple[float, float] | None = None


class GoalSpec(BaseModel):
    """Single goal (Track 1) or one step in a goal chain (Track 2) or branch target (Track 3)."""

    goal_id: str
    skill: str = "in_hand_rotation"
    target_object_id: str = "target_object"
    target_object_pose: Pose6D | None = None
    target_hand_pose: Pose6D | None = None
    target_robot_qpos: list[float] | None = None
    target_contact_fingers: list[str] = Field(default_factory=list)
    pos_tol_m: float = 0.03
    rot_tol_rad: float = 0.35
    hold_steps: int = 10
    max_steps: int = 150
    metadata: dict[str, Any] = Field(default_factory=dict)


class PerturbationEvent(BaseModel):
    """Deterministic mid-episode or reset-time event (primary driver for Track 3)."""

    event_id: str
    event_type: Literal[
        "goal_switch",
        "external_force",
        "physics_shift",
        "actuator_fault",
        "support_removal",
    ]
    trigger_step: int = 0
    trigger_progress: float | None = None
    duration_steps: int = 1
    severity: float = 1.0
    params: dict[str, Any] = Field(default_factory=dict)


class PromptContext(BaseModel):
    """Reserved task prompt container for Part II Tracks 4, 5, and 6."""

    language_instruction: str | None = None
    demo_video_path: str | None = None
    demo_stage_annotations: list[dict[str, Any]] = Field(default_factory=list)
    functional_checker_id: str | None = None
    functional_checker_params: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EpisodeSpec(BaseModel):
    """Universal episode contract shared across Tracks 1-6."""

    episode_id: str
    track: TrackId
    source_dataset: str
    source_sequence: str
    skill: str
    split: SplitTag = SplitTag.ID
    scene: SceneSpec
    goals: list[GoalSpec]
    events: list[PerturbationEvent] = Field(default_factory=list)
    prompt: PromptContext = Field(default_factory=PromptContext)
    drop_height_m: float = 0.05
    max_episode_steps: int = 200
    metadata: dict[str, Any] = Field(default_factory=dict)


class FullSimState(BaseModel):
    """Privileged full physics snapshot maintained inside the benchmark environment."""

    step_index: int
    sim_time_s: float
    robot_qpos: list[float]
    robot_qvel: list[float]
    hand_pose: Pose6D
    fingertip_poses: dict[str, Pose6D] = Field(default_factory=dict)
    object_poses: dict[str, Pose6D] = Field(default_factory=dict)
    object_linvels: dict[str, list[float]] = Field(default_factory=dict)
    object_angvels: dict[str, list[float]] = Field(default_factory=dict)
    object_hinge_angles: dict[str, float] = Field(default_factory=dict)
    tactile_forces: dict[str, float] = Field(default_factory=dict)
    camera_frames: dict[str, Any] = Field(default_factory=dict)


class ObsPacket(BaseModel):
    """Filtered observation & projected goal delivered to an S0 controller (anti-leakage)."""

    episode_id: str
    step_index: int
    sim_time_s: float
    active_goal_index: int
    proprio: dict[str, Any] = Field(default_factory=dict)
    object_state: dict[str, Any] | None = None
    tactile: dict[str, Any] | None = None
    vision: dict[str, Any] | None = None
    goal: dict[str, Any] = Field(default_factory=dict)


class ActionCmd(BaseModel):
    """S0 command. EEF modes pack world xyz, two rotation columns and hand targets."""

    joint_targets: list[float]
    wrist_pose_target: Pose6D | None = None
    mode: Literal[
        "joint_position", "joint_delta", "torque",
        "absolute_qpos", "delta_qpos", "absolute_eef_pose", "delta_eef_pose",
    ] = "joint_position"
    metadata: dict[str, Any] = Field(default_factory=dict)


class StepRecord(BaseModel):
    """Per-step telemetry used by Track evaluators."""

    step_index: int
    active_goal_index: int
    pos_error_m: float
    rot_error_rad: float
    dropped: bool
    goal_reached: bool
    action_l2_delta: float = 0.0
    events_triggered: list[str] = Field(default_factory=list)


class EpisodeResult(BaseModel):
    """Unified evaluation output for one episode across Tracks 1-6."""

    episode_id: str
    track: TrackId
    skill: str
    split: SplitTag
    source_dataset: str
    success: bool
    dropped: bool
    steps_taken: int
    goals_completed: int
    total_goals: int
    final_pos_error_m: float
    final_rot_error_rad: float
    mean_action_smoothness: float
    metrics: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
