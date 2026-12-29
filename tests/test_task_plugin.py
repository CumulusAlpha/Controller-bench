"""Check the manager protocol against a test-only plugin."""

import pytest
from fixtures import task_plugin  # noqa: F401 - register test-only tasks
from fixtures.tool_agent import ObservedPoseAgent

from controller_bench.core.base_env import BaseTaskEnv
from controller_bench.core.taxonomy import TrackId
from controller_bench.core.types import FullSimState
from controller_bench.runtime.evaluation import EvaluationManager
from controller_bench.tasks import get_task


def test_language_task_starts_outside_goal():
    task = get_task("tip_block")
    ep = task.build_episode(TrackId.TRACK4_LANGUAGE_ATOMIC)
    goal = ep.goals[0]
    assert goal.skill in task.available_skills
    assert ep.prompt.language_instruction
    assert ep.scene.objects[0].initial_pose.position_error(goal.target_object_pose) > goal.pos_tol_m
    with pytest.raises(ValueError):
        task.build_episode(TrackId.TRACK5_FUNCTIONAL)


def test_paired_functional_episodes_change_only_modality_and_track():
    task = get_task("seat_block")
    language = task.build_episode(TrackId.TRACK5_FUNCTIONAL, seed=7)
    video = task.build_episode(TrackId.TRACK6_VIDEO_CONDITIONED, seed=7, demo_video_path="clip.mp4")
    assert language.scene == video.scene
    assert language.goals == video.goals
    assert language.prompt.functional_checker_id == video.prompt.functional_checker_id
    assert language.prompt.functional_checker_params == video.prompt.functional_checker_params
    assert language.prompt.language_instruction and not language.prompt.demo_video_path
    assert not video.prompt.language_instruction and video.prompt.demo_video_path == "clip.mp4"
    assert task.build_episode(language.track, seed=8).scene != language.scene


@pytest.fixture
def seated():
    task = get_task("seat_block")
    ep = task.build_episode(TrackId.TRACK5_FUNCTIONAL)
    env = BaseTaskEnv()
    env.episode = ep
    state = FullSimState(
        step_index=1,
        sim_time_s=0.02,
        robot_qpos=[],
        robot_qvel=[],
        hand_pose=ep.scene.initial_hand_pose,
        object_poses={"block": ep.goals[0].target_object_pose.model_copy(deep=True)},
        object_linvels={"block": [0, 0, 0]},
        object_angvels={"block": [0, 0, 0]},
    )
    return task, env, state


def test_seating_requires_clearance_rest_height_and_low_speed(seated):
    task, env, state = seated
    assert env.check_functional_success(state)
    block = state.object_poses["block"]
    block.pos[0] += 0.003  # within the 4 mm goal tolerance, beyond the physical stop
    assert task.extract_signals(state, env)["goal_reached"]
    assert not env.check_functional_success(state)
    block.pos[0] -= 0.003
    block.pos[2] += 0.003
    assert not env.check_functional_success(state)
    block.pos[2] -= 0.003
    state.object_linvels["block"][0] = 0.1
    assert not env.check_functional_success(state)
    state.object_linvels["block"][0] = 0
    state.object_angvels["block"][0] = 2.0
    assert not env.check_functional_success(state)
    state.object_angvels.clear()
    assert "functional_success" not in task.extract_signals(state, env)


def test_approach_scores_once_but_seating_requires_final_state(seated):
    task, env, state = seated
    evaluation = EvaluationManager()
    task.run_reward(evaluation, env.episode, 0.02)
    evaluation.step(task.extract_signals(state, env), time_s=0.02)
    state.object_poses["block"] = env.episode.scene.objects[0].initial_pose
    evaluation.step(task.extract_signals(state, env), time_s=0.04)
    result = evaluation.result(truncated=True)
    assert result["success"] is False
    assert result["stage_points"] == {"near_slot": 25, "seated": 0}
    assert result["metrics"]["slot_distance_m"] == pytest.approx(0.024)


def test_motrix_task_runtime_roundtrip():
    from controller_bench.adapters import HoldController
    from controller_bench.runtime.runtime import TaskRuntime

    episode = get_task("tip_block").build_episode(TrackId.TRACK4_LANGUAGE_ATOMIC)
    env = BaseTaskEnv()
    result = TaskRuntime(env).run_episode(
        episode, HoldController(), agent=ObservedPoseAgent(), max_steps=2
    )
    assert result["steps_taken"] == 2
    assert result["api_valid"]
    assert result["failure_reason"] == "timeout"
    assert result["metrics"]["pos_error_m"] > episode.goals[0].pos_tol_m
    assert env.sim is None
