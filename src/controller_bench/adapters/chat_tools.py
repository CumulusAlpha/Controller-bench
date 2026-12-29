"""Opt-in Chat Completions client for the tool loop. Never runs generated code."""

import base64
import io
import json
import os
from urllib.request import Request, urlopen

from .tool_agent import ToolAgent, ToolCall


def _image_part(pixels):
    import numpy as np
    from PIL import Image

    with io.BytesIO() as data:
        image = Image.fromarray(np.asarray(pixels, dtype=np.uint8)).convert("RGB")
        image.thumbnail((768, 768))
        image.save(data, format="JPEG", quality=90)
        url = "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode(
            "ascii"
        )
    return {"type": "image_url", "image_url": {"url": url}}


def _video_parts(path):
    """Uniform frame sampling keeps the public demo path off the wire."""
    import imageio.v2 as imageio

    with imageio.get_reader(path, format="ffmpeg") as reader:
        n = reader.count_frames()
        if n < 1:
            raise ValueError("No frames in public demo")
        indices = {round(i * (n - 1) / 7) for i in range(8)}
        return [_image_part(reader.get_data(i)) for i in sorted(indices)]


class ChatToolAgent(ToolAgent):
    """One HTTP request per turn. Credentials and endpoint come from the caller."""

    def __init__(self):
        self.endpoint = os.environ["CBENCH_CHAT_URL"]
        self.model = os.environ["CBENCH_CHAT_MODEL"]

    def begin_episode(self, prompt, tools, context):
        self.tools = [{"type": "function", "function": tool} for tool in tools]
        self.pending = []
        system = (
            "Control the simulated robot using only the listed tools. Choose when to observe. "
            "Calls in a response execute in order. Later calls cannot read earlier results until "
            "your next response. A failed call cancels the rest of its batch. "
            "Use metres, radians and unit WXYZ quaternions in the world frame. "
            "Query robot state for the current pose. Finish ends the episode; "
            "success depends on physical execution. Public configuration: "
            + json.dumps(context)
        )
        if prompt.demo_video_path:
            text = (
                "Perform the task shown in these demo frames, in chronological order."
            )
            if prompt.demo_stage_annotations:
                text += " Public stages: " + json.dumps(prompt.demo_stage_annotations)
            content = [
                {"type": "text", "text": text},
                *_video_parts(prompt.demo_video_path),
            ]
        else:
            content = prompt.language_instruction
        self.messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]

    def next_turn(self, results):
        images = []
        for call_id, result in zip(self.pending, results, strict=True):
            result = dict(result)
            if "image" in result:
                images.append(
                    {"type": "text", "text": "Public camera result for " + call_id}
                )
                images.append(_image_part(result.pop("image")))
            self.messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)}
            )
        if images:
            self.messages.append({"role": "user", "content": images})
        payload = {
            "model": self.model,
            "messages": self.messages,
            "tools": self.tools,
            "tool_choice": "required",
        }
        request = Request(
            self.endpoint,
            data=json.dumps(payload, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"},
        )
        if key := os.getenv("CBENCH_CHAT_KEY"):
            request.add_header("Authorization", "Bearer " + key)
        with self.model_request(kind="continuation" if results else "plan") as log:
            with urlopen(request, timeout=120) as response:
                body = json.load(response)
            log["usage"] = body.get("usage")
        message = body["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        self.messages.append(
            {
                "role": "assistant",
                "content": message.get("content"),
                "tool_calls": calls,
            }
        )
        self.pending = []
        batch = []
        for call in calls:
            try:
                fn = call["function"]
                self.pending.append(call["id"])
                args = json.loads(fn["arguments"])
                batch.append(ToolCall(fn["name"], args))
            except (KeyError, TypeError, ValueError):
                return []  # Malformed model output is an invalid turn.
        return batch
