"""A local language planner for single-object pose goals, with constrained decoding."""

import json
import math
import os

from controller_bench.adapters import BaseAgent
from controller_bench.core.types import GoalSpec, Pose6D


class PoseAgent(BaseAgent):
    """Translate language to a relative pose operation and resolve it geometrically."""

    supports_closed_loop = False

    def __init__(self, model=None):
        if model is None:
            path = os.environ.get("CBENCH_GGUF")
            if not path:
                raise ValueError("Set CBENCH_GGUF to a local instruct GGUF model")
            from llama_cpp import Llama

            model = Llama(
                model_path=path, n_ctx=2048, n_threads=4, seed=7, verbose=False
            )
        self.model = model

    def plan_goals(self, prompt, initial_state, available_skills):
        if not prompt.language_instruction or prompt.demo_video_path:
            raise ValueError("PoseAgent requires a language instruction without video")
        objects = initial_state.object_poses
        if not objects or not available_skills:
            return []
        choices = {
            "object": list(objects),
            "skill": list(available_skills),
            "orientation": ["upright", "inverted", "unchanged"],
            "translation": ["keep_center", "raise_10cm", "raise_5cm"],
        }
        schema = {
            "type": "object",
            "properties": {
                k: {"type": "string", "enum": v} for k, v in choices.items()
            },
            "required": list(choices),
            "additionalProperties": False,
        }
        # Show the actual starting orientation separately from the desired outcome.
        orientation = {}
        for name, pose in objects.items():
            _, x, y, _ = pose.quat_wxyz
            z_up = 1 - 2 * (x * x + y * y)
            orientation[name] = (
                "upright" if z_up > 0.9 else "inverted" if z_up < -0.9 else "tilted"
            )
        messages = [
            {
                "role": "system",
                "content": (
                    "Plan one object pose in a Z-up world. Return only JSON. Select the requested FINAL "
                    "orientation after executing the instruction, not the starting orientation. "
                    "Inverted means upside down. Upright means standing on its base. "
                    "For turning an object over in place choose keep_center. "
                    "For lifting without rotation choose unchanged. Use only these choices: "
                    + json.dumps(choices)
                ),
            },
            {
                "role": "user",
                "content": f"Initial orientation: {orientation}. Instruction: {prompt.language_instruction} What is the final pose?",
            },
        ]
        with self.model_request() as log:
            result = self.model.create_chat_completion(
                messages=messages,
                temperature=0,
                max_tokens=128,
                response_format={"type": "json_object", "schema": schema},
            )
            log["usage"] = result.get("usage")
        try:
            intent = json.loads(result["choices"][0]["message"]["content"])
        except (ValueError, TypeError, IndexError, KeyError):
            return []
        if (
            not isinstance(intent, dict)
            or intent.keys() != choices.keys()
            or any(intent[k] not in values for k, values in choices.items())
        ):
            return []
        source = objects[intent["object"]]
        if not all(map(math.isfinite, source.pos + source.quat_wxyz)):
            return []
        # Symmetric top/bottom support distances are assumed for in-place flips.
        x, y, z = source.pos
        dz = {"keep_center": 0, "raise_10cm": 0.10, "raise_5cm": 0.05}[
            intent["translation"]
        ]
        quat = {
            "upright": [1, 0, 0, 0],
            "inverted": [0, 1, 0, 0],
            "unchanged": source.quat_wxyz,
        }[intent["orientation"]]
        goal = GoalSpec(
            goal_id="pose",
            skill=intent["skill"],
            target_object_id=intent["object"],
            target_object_pose=Pose6D(pos=[x, y, z + dz], quat_wxyz=quat),
        )
        print(
            json.dumps(
                {"intent": intent, "target": goal.target_object_pose.model_dump()}
            )
        )
        return [goal]
