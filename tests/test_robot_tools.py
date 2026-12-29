"""Robot tool discovery and validation must agree before the first physics action."""

import json

import pytest

from controller_bench.adapters.goal_formatter import format_goal_for_manifest
from controller_bench.adapters.robot_tools import RobotTools, ToolValidationError
from controller_bench.core.taxonomy import ControllerManifest, GoalType
from controller_bench.core.types import GoalSpec, Pose6D

POSE = {"pos": [0.01, 0, 0.3], "quat_wxyz": [1, 0, 0, 0]}
BASE = {"skill": "lift", "target_object_id": "cup", "steps": 10}


def tools(**overrides):
    return RobotTools(
        **{
            "mode": "s0",
            "manifest": ControllerManifest(name="test"),
            "skills": ("lift", "tip"),
            "object_names": ("cup", "bottle"),
            "joint_count": 26,
            "arm_joint_count": 6,
            "observation": "proprio",
            "max_tool_steps": 10,
            **overrides,
        }
    )


def schemas(robot):
    return {tool["name"]: tool["parameters"] for tool in robot.schemas}


def test_s0_schema_intersects_public_skills_and_keeps_metadata_private():
    manifest = ControllerManifest(
        name="test",
        metadata={
            "supported_skills": ["lift", "throw"],
            "control_s0_description": "Use world coordinates.",
            "private": "HIDDEN",
            "checker": "HIDDEN",
        },
    )
    robot = tools(manifest=manifest)
    assert set(schemas(robot)) == {"get_robot_state", "control_s0", "wait", "finish"}
    desc = json.dumps(robot.schemas)
    assert "Use world coordinates." in desc and "HIDDEN" not in desc
    spec = schemas(robot)["control_s0"]
    assert set(spec["required"]) == set(BASE) | {"target_object_pose"}
    assert spec["properties"]["skill"]["enum"] == ["lift"]
    assert spec["properties"]["target_object_id"]["enum"] == ["cup", "bottle"]
    assert spec["properties"]["steps"]["maximum"] == 10
    assert "target_hand_pose" not in spec["properties"]
    spec["properties"]["skill"]["enum"].append("tip")
    for skill in ("tip", "throw"):
        with pytest.raises(ToolValidationError):
            robot.validate(
                "control_s0", {**BASE, "target_object_pose": POSE, "skill": skill}
            )
    parsed = robot.validate("control_s0", {**BASE, "target_object_pose": POSE})
    assert set(parsed) == {"goal", "steps"}
    goal = parsed["goal"]
    assert isinstance(goal, GoalSpec)
    assert goal.target_object_pose == Pose6D(**POSE)
    assert goal.metadata == {} and goal.max_steps == parsed["steps"] == 10
    assert format_goal_for_manifest(goal, manifest)["target_object_pose"] == POSE


@pytest.mark.parametrize("skills", [[], ["throw"], "lift", [5], None])
def test_bad_or_incompatible_controller_skills_fail_at_setup(skills):
    with pytest.raises(ValueError):
        tools(
            manifest=ControllerManifest(
                name="test", metadata={"supported_skills": skills}
            )
        )


@pytest.mark.parametrize("kind", [GoalType.HAND_CENTRIC, GoalType.HAND_OBJECT])
def test_hand_or_combined_goal_schema_and_runtime(kind):
    manifest = ControllerManifest(name="test", goal_type=kind)
    robot = tools(manifest=manifest)
    spec = schemas(robot)["control_s0"]
    assert spec["properties"]["target_robot_qpos"]["minItems"] == 26
    assert ("target_object_pose" in spec["properties"]) == (
        kind == GoalType.HAND_OBJECT
    )
    assert spec["anyOf"]
    for extra in (
        {},
        {"target_contact_fingers": ["index"]},
        {"target_robot_qpos": [0] * 20},
        {"target_robot_qpos": None},
        {"target_hand_pose": POSE, "target_contact_fingers": [" "]},
    ):
        with pytest.raises(ToolValidationError):
            robot.validate("control_s0", {**BASE, **extra})
    hand = robot.validate("control_s0", {**BASE, "target_hand_pose": POSE})["goal"]
    assert hand.target_hand_pose == Pose6D(**POSE)
    joints = robot.validate("control_s0", {**BASE, "target_robot_qpos": [0] * 26})[
        "goal"
    ]
    assert joints.goal_id != hand.goal_id
    assert format_goal_for_manifest(joints, manifest)["target_robot_qpos"] == [0] * 26
    both = {**BASE, "target_object_pose": POSE, "target_hand_pose": POSE}
    if kind == GoalType.HAND_CENTRIC:
        with pytest.raises(ToolValidationError):
            robot.validate("control_s0", both)
    else:
        goal = robot.validate("control_s0", both)["goal"]
        assert goal.target_object_pose == goal.target_hand_pose == Pose6D(**POSE)


@pytest.mark.parametrize(
    "bad",
    [
        {"target_object_id": "absent"},
        {"target_hand_pose": POSE},
        {"metadata": {}},
        {"hold_steps": 1},
        {"max_steps": 100},
        {"goal_id": "spoof"},
        {"pos_tol_m": 1},
        {"target_object_pose": None},
        {"target_object_pose": {"pos": [1, 2, 3]}},
        {"target_object_pose": {**POSE, "extra": 1}},
        {"target_object_pose": {**POSE, "quat_wxyz": [0, 0, 0, 0]}},
        {"target_object_pose": {**POSE, "quat_wxyz": [1, 0, 0]}},
        {"target_object_pose": {**POSE, "pos": [0, 0, float("nan")]}},
    ],
)
def test_object_goal_rejects_non_public_and_malformed_inputs(bad):
    with pytest.raises(ToolValidationError):
        tools().validate("control_s0", {**BASE, "target_object_pose": POSE, **bad})


def test_ik_and_observations_are_mode_scoped():
    ik = tools(mode="ik", observation="state")
    assert set(schemas(ik)) == {
        "move_eef",
        "set_hand_joints",
        "wait",
        "finish",
        "get_robot_state",
        "get_object_state",
    }
    assert ik.validate("move_eef", {"pose": POSE, "steps": 3}) == {
        "pose": Pose6D(**POSE),
        "steps": 3,
    }
    args = {"steps": 1, "joints": [0] * 20}
    assert ik.validate("set_hand_joints", args) == args
    assert ik.validate("get_object_state", {"object_id": "cup"}) == {"object_id": "cup"}
    assert ik.validate("finish", {}) == {}
    for joints in ([0] * 26, [False] * 20, [float("inf")] * 20, ["0"] * 20):
        with pytest.raises(ToolValidationError):
            ik.validate("set_hand_joints", {"steps": 1, "joints": joints})
    for name, arguments in [
        ("get_object_state", {"object_id": "ghost"}),
        ("get_camera_image", {"camera": "front"}),
        ("control_s0", {**BASE, "target_object_pose": POSE}),
        ("finish", {"success": True}),
        ("wait", []),
        ("set_object_goal", {}),
        ([], {}),
    ]:
        with pytest.raises(ToolValidationError):
            ik.validate(name, arguments)
    with pytest.raises(ValueError, match="actuated arm"):
        tools(mode="ik", arm_joint_count=0, joint_count=20)
    assert "control_s0" in schemas(tools(mode="s0", arm_joint_count=0, joint_count=20))
    with pytest.raises(ValueError, match="RGB camera"):
        tools(observation="vision")
    visual = tools(observation="vision", rgb_cameras=("front",))
    with pytest.raises(ToolValidationError):
        visual.validate("get_camera_image", {"camera": "undeclared"})
    assert "get_object_state" not in schemas(visual)
    assert visual.validate("get_camera_image", {"camera": "front"}) == {
        "camera": "front"
    }
    with pytest.raises(ToolValidationError):
        visual.validate("get_camera_image", {"camera": " "})


@pytest.mark.parametrize("steps", [-1, 0, 11, True, 1.5, 1.0, "5", None])
def test_steps_are_strict_bounded_control_counts(steps):
    with pytest.raises(ToolValidationError):
        tools().validate("wait", {"steps": steps})
