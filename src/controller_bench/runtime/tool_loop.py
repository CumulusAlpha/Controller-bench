"""Turn-driven scheduling. Only the runner and physics know task evaluation data."""

from copy import deepcopy
from time import perf_counter
from typing import TYPE_CHECKING

from ..adapters.agent_api import FirstPassLimit
from ..adapters.robot_tools import RobotTools, ToolValidationError
from ..adapters.tool_agent import ToolAgent, ToolCall, ToolOptions
from .tool_env import ToolEnvironment, ToolExecutionError

if TYPE_CHECKING:
    from .runtime import TaskRuntime


def run_tool_episode(
    runtime: "TaskRuntime",
    episode,
    controller,
    agent: ToolAgent,
    options: ToolOptions,
    budget: int,
    single_pass: bool,
) -> dict:
    evaluation = runtime.evaluation_manager
    with runtime.session(episode) as task:
        env = ToolEnvironment(
            runtime,
            task,
            controller,
            mode=options.mode,
            budget=budget,
            max_tool_steps=options.max_tool_steps,
            observation=options.observation,
        )
        objects = tuple(obj.name for obj in episode.scene.objects)
        robot = runtime.robot_manager
        rgb_cameras = tuple(
            c.name for c in episode.scene.background.cameras if "rgb" in c.modalities
        )
        tools = RobotTools(
            mode=options.mode,
            manifest=controller.manifest,
            skills=task.available_skills,
            object_names=objects,
            joint_count=len(env.state.robot_qpos),
            arm_joint_count=len(robot.arm),
            rgb_cameras=rgb_cameras,
            observation=options.observation,
            max_tool_steps=options.max_tool_steps,
        )
        turn_limit = 1 if single_pass else options.max_turns
        context = {
            "mode": options.mode,
            "robot": episode.scene.robot_id,
            "object_names": list(objects),
            # Tool steps stay on the task clock. S0 decisions can be more or less frequent.
            "control_dt": runtime.env.sim_dt * runtime.env.substeps,
            **({"policy_dt": env.scheduler.dt} if env.scheduler else {}),
            "joint_names": list(robot.joint_names),
            "hand_joint_names": list(robot.hand_names),
            "max_steps": budget,
            "max_turns": turn_limit,
            "max_tools_per_turn": options.max_tools_per_turn,
            "max_tool_steps": options.max_tool_steps,
        }
        if options.observation == "vision":
            context["cameras"] = list(rgb_cameras)
        agent.reset_metrics()
        agent.single_pass = single_pass
        start = perf_counter()
        agent.begin_episode(
            runtime.description_manager.prompt.model_copy(deep=True),
            deepcopy(tools.schemas),
            context,
        )
        events = []
        results = []
        api_valid = True
        num_calls = 0
        first_requests = None
        turns = 0
        stop_reason = "turn_budget"
        for turn in range(1, turn_limit + 1):
            try:
                calls = agent.next_turn(results)
            except FirstPassLimit:
                first_requests = agent.metrics.llm_calls
                stop_reason = "first_pass_request_limit"
                api_valid = False
                break
            turns += 1
            if turn == 1:
                first_requests = agent.metrics.llm_calls
            if single_pass and (first_requests != 1 or agent.request_limit_exceeded):
                stop_reason = (
                    "unverified_request_count"
                    if first_requests is None
                    else "first_pass_request_limit"
                )
                api_valid = False
                break
            if isinstance(calls, list):
                num_calls += len(calls)
            if (
                not isinstance(calls, list)
                or not calls
                or len(calls) > options.max_tools_per_turn
            ):
                stop_reason = "invalid_tool_batch"
                api_valid = False
                break
            results = []
            for call in calls:
                before = env.steps
                if not isinstance(call, ToolCall) or not isinstance(call.name, str):
                    stop_reason = "invalid_tool_call"
                    api_valid = False
                    break
                try:
                    args = tools.validate(call.name, call.arguments)
                    output = env.execute(call.name, args)
                except (ToolValidationError, ToolExecutionError) as exc:
                    if isinstance(exc, ToolValidationError):
                        api_valid = False
                    output = {"error": str(exc)}
                results.append({"name": call.name, **output})
                events.append(
                    {
                        "turn": turn,
                        "name": call.name,
                        "start_step": before,
                        "end_step": env.steps,
                        "status": "error" if "error" in output else "ok",
                    }
                )
                if env.done or evaluation.missing_signals:
                    break
                if "error" in output:
                    # Later commands can depend on a failed grasp / invalid target.
                    results.extend(
                        {
                            "name": c.name if isinstance(c, ToolCall) else "invalid",
                            "error": "skipped after earlier tool error",
                        }
                        for c in calls[len(results) :]
                    )
                    break
            if (
                stop_reason == "invalid_tool_call"
                or env.done
                or evaluation.missing_signals
            ):
                break
        elapsed = perf_counter() - start
        if not evaluation.done and not evaluation.missing_signals and env.remaining > 0:
            evaluation.failure_reason = stop_reason
        outcome = evaluation.result(truncated=not evaluation.done)
        metric = agent.metrics.as_dict(
            success=outcome["success"], score=outcome["score_0_100"], include_plan_updates=False
        )
        latency = metric["inference_time_s"]
        requests = metric["llm_calls"]
        row = {
            "episode_id": episode.episode_id,
            "track": episode.track.value,
            "task_id": task.task_id,
            "robot_id": episode.scene.robot_id,
            "seed": episode.metadata.get("seed", 0),
            "agent": type(agent).__name__,
            "tool_mode": options.mode,
            "api_valid": api_valid,
            "has_stage_scoring": bool(evaluation.stages),
            "action_modes": sorted(env.action_modes),
            "steps_taken": env.steps,
            **({"timing": env.scheduler.report()} if env.scheduler else {}),
            "simulation_time_s": env.steps * runtime.env.sim_dt * runtime.env.substeps,
            "end_to_end_time_s": elapsed,
            "task_completion_time_s": elapsed if outcome["success"] else None,
            "closed_loop": not single_pass,
            "single_pass": single_pass,
            "first_pass_eligible": single_pass and requests is not None,
            "first_pass_request_count": first_requests,
            "first_pass_request_limit_ok": first_requests == 1
            and not agent.request_limit_exceeded
            if single_pass and requests is not None
            else None,
            "tool_calls_attempted": len(events),
            "model_turns": turns,
            "tool_calls": num_calls,
            "tool_events": events,
            "agent_metrics": metric,
            "total_tokens": metric["total_tokens"],
            "llm_calls": requests,
            "llm_inference_time_s": latency,
            "average_llm_latency_s": latency / requests
            if requests and latency is not None
            else None,
            **outcome,
        }
        if single_pass:
            row["first_pass_success"] = row["success"] if requests is not None else None
        return row
