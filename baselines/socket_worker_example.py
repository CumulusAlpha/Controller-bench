"""Run with PYTHONPATH=src python -S baselines/socket_worker_example.py --socket /tmp/s0.sock."""

from __future__ import annotations

import argparse
import math
import signal

from cbench_worker import S0SocketServer


class ExamplePolicy:
    """Replace the observation encoding, inference and action decoding with your own."""

    def __init__(self, mode: str, robot_id: str):
        self.hold = mode == "hold"
        self.manifest = {
            "robot_id": robot_id,
            "control_dt": 0.02,
            "name": "baseline_hold" if self.hold else "baseline_reactive_grasp",
            "goal_type": "object_centric" if self.hold else "hand_object",
            "obs_modality": "proprio_only" if self.hold else "state",
            "generalist_level": "generalist",
        }

    def reset(self, episode_meta: dict) -> None:
        self.initial = None
        self.step = 0

    def encode_observation(self, obs: dict) -> tuple:
        q = obs["proprio"]["robot_qpos"]
        self.step += 1
        if self.initial is None:
            self.initial = list(q)
        return q, obs["goal"].get("target_robot_qpos")

    def predict(self, inputs: tuple) -> list:
        q, goal = inputs
        if self.hold:
            targets = self.initial
        elif goal is not None and len(goal) == len(q):
            targets = [x + 0.25 * (y - x) for x, y in zip(q, goal)]
        else:
            targets = [x + 0.08 * math.sin(0.05 * self.step) for x in q]
        return targets

    def decode_action(self, targets: list) -> dict:
        return {"mode": "joint_position", "joint_targets": targets}

    def act(self, obs: dict) -> dict:
        inputs = self.encode_observation(obs)
        return self.decode_action(self.predict(inputs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Standard-library-only S0 worker")
    parser.add_argument("--socket", required=True)
    parser.add_argument("--robot-id", default="wuji2")
    parser.add_argument("--mode", default="reactive", choices=["hold", "reactive"])
    args = parser.parse_args()
    server = S0SocketServer(ExamplePolicy(args.mode, args.robot_id), args.socket)
    signal.signal(signal.SIGTERM, lambda *_: server.stop())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
