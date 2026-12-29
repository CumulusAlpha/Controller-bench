"""Turn-driven execution crosses the same controller, IK and scoring boundaries."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fixtures import task_plugin  # noqa: F401

from controller_bench.adapters import HoldController
from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.taxonomy import GoalType, TrackId
from controller_bench.core.types import ActionCmd, CameraConfig, FullSimState, Pose6D
from controller_bench.runtime.runtime import TaskRuntime
from controller_bench.runtime.tool_env import ToolEnvironment, ToolExecutionError
from controller_bench.tasks import get_task


class ReplayEnv(BaseTaskEnv):
    def __init__(self):
        super().__init__()
        self.actions = []
        self.ik = Mock(return_value=[0.7, 0.8])

    def reset(self, episode):
        self.episode = episode
        self.sim = SimpleNamespace(
            robot_config=SimpleNamespace(arm_joint_names=["a", "b"], hand_joint_names=["x", "y"]),
            actuator_joint_names=["a", "x", "y", "b"],
            solve_arm_ik=self.ik,
        )
        self.measured = FullSimState(
            step_index=0,
            sim_time_s=0,
            robot_qpos=[0.1, 0.2, 0.3, 0.4],
            robot_qvel=[0.0] * 4,
            hand_pose=episode.scene.initial_hand_pose,
            object_poses={"block": episode.scene.objects[0].initial_pose},
            camera_frames={"side": np.array([[[1, 2, 3]]])},
        )
        return self.measured

    def step(self, action):
        self.actions.append(action)
        self.measured.step_index += 1
        self.measured.sim_time_s += self.sim_dt * self.substeps
        return self.measured

    def close(self):
        self.sim = None


@pytest.fixture
def session():
    episode = get_task("tip_block").build_episode(TrackId.TRACK4_LANGUAGE_ATOMIC, seed=7)
    episode.scene.background.cameras = [
        CameraConfig(name="side", pos=[1, 0, 0], width=1, height=1),
        CameraConfig(name="depth", pos=[0, 1, 0], modalities=["depth"]),
    ]
    runtime = TaskRuntime(ReplayEnv())
    controller = HoldController()
    controller.reset = Mock(wraps=controller.reset)
    controller.act = Mock(wraps=controller.act)
    with runtime.session(episode) as task:

        def tools(mode="s0", budget=12, observation="proprio"):
            return ToolEnvironment(
                runtime,
                task,
                controller,
                mode=mode,
                budget=budget,
                max_tool_steps=8,
                observation=observation,
            )

        yield tools, runtime, controller, episode


@pytest.mark.parametrize("observation", ["proprio", "state", "vision"])
def test_observation_is_explicit_detached_and_does_not_step(session, observation):
    tools, runtime, controller, ep = session
    env = tools(observation=observation)
    state = env.execute("get_robot_state", {})
    assert not {"object_poses", "camera_frames", "goals", "metrics", "success"} & state.keys()
    state["robot_qpos"][0] = 99
    assert env.state.robot_qpos[0] == 0.1
    if observation == "state":
        item = env.execute("get_object_state", {"object_id": "block"})
        item["pose"]["pos"][0] = 99
        assert ep.scene.objects[0].initial_pose.pos[0] != 99
        with pytest.raises(ToolExecutionError):
            env.execute("get_object_state", {"object_id": "absent"})
    else:
        with pytest.raises(ToolExecutionError):
            env.execute("get_object_state", {"object_id": "block"})
    if observation == "vision":
        assert env.execute("get_camera_image", {"camera": "side"})["image"] == [[[1, 2, 3]]]
        with pytest.raises(ToolExecutionError):
            env.execute("get_camera_image", {"camera": "absent"})
    else:
        with pytest.raises(ToolExecutionError):
            env.execute("get_camera_image", {"camera": "side"})
    assert env.steps == 0 and not runtime.evaluation_manager.sampled
    controller.reset.assert_not_called()


def test_s0_goals_share_history_but_do_not_override_scoring(session):
    tools, runtime, controller, ep = session
    env = tools(observation="state")
    controller.manifest.goal_type = GoalType.HAND_CENTRIC
    goal = ep.goals[0].model_copy(deep=True)
    goal.target_object_pose = None
    goal.target_robot_qpos = [0.0] * 4
    env.execute("control_s0", {"goal": goal, "steps": 2})
    goal.target_robot_qpos[0] = 1.0
    env.execute("control_s0", {"goal": goal, "steps": 3})
    packets = [c.args[0] for c in controller.act.call_args_list]
    assert [o.active_goal_index for o in packets] == [0, 0, 1, 1, 1]
    assert all(o.object_state is None and "target_object_pose" not in o.goal for o in packets)
    assert packets[0].goal["target_robot_qpos"][0] == 0.0
    assert packets[-1].goal["target_robot_qpos"][0] == 1.0
    assert controller.reset.call_count == 1
    assert controller.reset.call_args.args[0]["action_schema"]["arm_joint_names"] == ["a", "b"]
    assert not env.done
    env.execute("finish", {})
    result = runtime.evaluation_manager.result(truncated=False)
    assert result["success"] is False and result["failure_reason"] == "agent_finished"
    assert env.done and env.steps == 5


def test_skill_end_and_wait_do_not_repeat_deltas(session):
    tools, runtime, controller, ep = session
    env = tools()
    controller.act.return_value = ActionCmd(
        mode="joint_delta", joint_targets=[0.1] * 4, metadata={"skill_done": True}
    )
    result = env.execute("control_s0", {"goal": ep.goals[0], "steps": 8})
    assert result["steps_taken"] == 1 and result["skill_done"] is True
    env.execute("wait", {"steps": 2})
    assert controller.act.call_count == 1 and env.steps == 3
    for action in runtime.env.actions:
        assert action.joint_targets == pytest.approx([0.2, 0.3, 0.4, 0.5])


def test_ik_tracks_both_targets_and_recovers_from_unreachable_pose(session):
    tools, runtime, controller, _ = session
    env = tools(mode="ik")
    with pytest.raises(ToolExecutionError):
        env.execute("control_s0", {})
    target = Pose6D(pos=[0.4, 0.5, 0.6])
    env.execute("move_eef", {"pose": target, "steps": 1})
    assert runtime.env.actions[-1].joint_targets == [0.7, 0.2, 0.3, 0.8]
    env.execute("set_hand_joints", {"joints": [0.6, 0.5], "steps": 2})
    assert runtime.env.ik.call_args.args[0] == target
    runtime.env.ik.side_effect = ValueError("unreachable")
    with pytest.raises(ToolExecutionError, match="IK"):
        env.execute("move_eef", {"pose": Pose6D(), "steps": 1})
    assert env.steps == 3 and len(runtime.env.actions) == 3
    runtime.env.ik.side_effect = None
    env.execute("wait", {"steps": 1})
    assert runtime.env.ik.call_args.args[0] == target
    assert runtime.env.actions[-1].joint_targets == [0.7, 0.6, 0.5, 0.8]
    controller.act.assert_not_called()


def test_budgets_preserve_terminal_physics_and_stop_after_missing_sample(session):
    tools, runtime, _, _ = session
    env = tools(budget=5)
    for args in [{"steps": 0}, {"steps": 9}, {"steps": True}]:
        with pytest.raises(ToolExecutionError):
            env.execute("wait", args)
    with pytest.raises(ToolExecutionError):
        env.execute("move_eef", {})
    assert env.steps == 0
    env.state.object_poses.clear()
    env.execute("wait", {"steps": 5})
    assert env.done and env.steps == 1
    with pytest.raises(ToolExecutionError):
        env.execute("finish", {})
    assert runtime.evaluation_manager.result(truncated=True)["status"] == "incomplete"


@pytest.mark.parametrize("budget", [3, 5, 7])
def test_first_terminal_step_or_global_budget_wins(session, budget):
    tools, runtime, controller, ep = session
    env = tools(budget=budget)
    goal = ep.goals[0]
    env.state.object_poses["block"] = goal.target_object_pose
    out = env.execute("control_s0", {"goal": goal, "steps": 8})
    assert out["done"] and out["steps_taken"] == min(budget, goal.hold_steps)
    assert controller.act.call_count == env.steps
    result = runtime.evaluation_manager.result(truncated=not runtime.evaluation_manager.done)
    assert result["success"] == (budget >= goal.hold_steps)
    with pytest.raises(ToolExecutionError, match="ended"):
        env.execute("wait", {"steps": 1})


def test_checker_faults_propagate(session):
    tools, _, _, _ = session
    env = tools(mode="ik")
    env.task.extract_signals = Mock(side_effect=ValueError("checker bug"))
    with pytest.raises(ValueError, match="checker bug"):
        env.execute("wait", {"steps": 1})


def test_ik_requires_arm(session):
    tools, runtime, _, _ = session
    runtime.robot_manager.arm = []
    with pytest.raises(ValueError, match="actuated arm"):
        tools(mode="ik")


def test_motrix_tools_hold_ik_and_stop_at_budget():
    from controller_bench.core.registry import load_robot_config
    from controller_bench.core.scene import resolve_robot_mjcf

    robot = load_robot_config("ur5e_wuji2")
    if resolve_robot_mjcf(robot) is None:
        pytest.skip("Bundled UR5e/Wuji2 model not installed")
    episode = get_task("tip_block").build_episode(TrackId.TRACK4_LANGUAGE_ATOMIC, seed=7)
    episode.scene.robot_id = robot.robot_id
    episode.scene.initial_robot_qpos = robot.default_qpos
    runtime = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
    with runtime.session(episode) as task:
        env = ToolEnvironment(
            runtime,
            task,
            HoldController(),
            mode="ik",
            budget=30,
            max_tool_steps=30,
            observation="state",
        )
        target = env.state.hand_pose.model_copy(deep=True)
        target.pos[0] += 0.04
        fingers = list(robot.default_qpos[6:])
        fingers[0] += 0.15
        env.execute("move_eef", {"pose": target, "steps": 10})
        env.execute("set_hand_joints", {"joints": fingers, "steps": 10})
        assert env.execute("wait", {"steps": 20})["steps_taken"] == 10
        assert env.done and env.steps == 30
        assert env.state.hand_pose.position_error(target) < 0.002
        assert env.state.robot_qpos[6] > robot.default_qpos[6] + 0.08
        assert runtime.evaluation_manager.result(truncated=True)["failure_reason"] == "timeout"


def test_rgb_permission_and_missing_renderer(session, monkeypatch):
    tools, _, _, _ = session
    env = tools(observation="vision")
    render = Mock()
    monkeypatch.setattr("controller_bench.runtime.tool_env.render_rgb", render)
    for name in ("unlisted", "depth"):
        env.state.camera_frames[name] = np.zeros((1, 1, 3))
        with pytest.raises(ToolExecutionError, match="declared RGB"):
            env.execute("get_camera_image", {"camera": name})
    env.state.camera_frames["side"] = {"rgb": np.ones((1, 1, 3)), "depth": [[42]]}
    assert env.execute("get_camera_image", {"camera": "side"})["image"] == [[[1, 1, 1]]]
    render.assert_not_called()
    from controller_bench.runtime.tool_camera import CameraUnavailable

    env.state.camera_frames.clear()
    render.side_effect = CameraUnavailable("Renderer unavailable")
    with pytest.raises(ToolExecutionError, match="Renderer unavailable"):
        env.execute("get_camera_image", {"camera": "side"})
    assert env.steps == 0


def test_motrix_on_demand_rgb_does_not_step_or_mutate_physics():
    import os

    if not os.getenv("MUJOCO_GL") and not os.getenv("DISPLAY"):
        pytest.skip("No rendering context configured")
    pytest.importorskip("mujoco")
    episode = get_task("tip_block").build_episode(TrackId.TRACK4_LANGUAGE_ATOMIC, seed=7)
    episode.scene.background.cameras = [
        CameraConfig(name="front", pos=[0, 0, 0.6], width=80, height=64, modalities=["rgb"])
    ]
    runtime = TaskRuntime(BaseTaskEnv(backend_type="motrix"))
    with runtime.session(episode) as task:
        env = ToolEnvironment(
            runtime, task, HoldController(), mode="s0", budget=4, max_tool_steps=4, observation="vision"
        )
        env.execute("wait", {"steps": 1})
        before = runtime.env.sim.get_full_state()
        result = env.execute("get_camera_image", {"camera": "front"})
        rgb = np.asarray(result["image"])
        assert rgb.shape == (64, 80, 3) and rgb.std() > 0
        assert result["steps_taken"] == 0 and env.steps == 1
        assert runtime.env.sim.get_full_state() == before
