"""Offline protocol probes. No model requests, secrets or private task state."""

from controller_bench.adapters import ToolAgent, ToolCall


class HammerProbe(ToolAgent):
    """Exercise the public hammer policy and IK path using measured state."""

    def begin_episode(self, prompt, tools, context):
        self.mode = context["mode"]
        self.joints = context["joint_names"]
        self.fingers = context["hand_joint_names"]
        self.limit = context["max_tool_steps"]

    def next_turn(self, results):
        if not results:
            return [
                ToolCall("get_robot_state", {}),
                ToolCall("get_object_state", {"object_id": "nail"}),
            ]
        if results[0]["name"] != "get_robot_state":
            return [ToolCall("finish", {})]
        if self.mode == "ik":
            # Command the measured starting configuration. Expected negative control.
            hand = [
                results[0]["robot_qpos"][self.joints.index(name)]
                for name in self.fingers
            ]
            return [
                ToolCall(
                    "move_eef", {"pose": results[0]["hand_pose"], "steps": self.limit}
                ),
                ToolCall("set_hand_joints", {"joints": hand, "steps": self.limit}),
            ]
        target = results[1]["pose"]
        target["pos"][2] -= 0.03
        command = ToolCall(
            "control_s0",
            {
                "skill": "hammer_nail",
                "target_object_id": "nail",
                "target_object_pose": target,
                "steps": self.limit,
            },
        )
        return [command, command]
