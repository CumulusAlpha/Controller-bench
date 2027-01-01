"""Launch with the SimToolReal Python environment. No simulator imports."""

import argparse
import signal
from pathlib import Path
from typing import ClassVar

import torch
import yaml
from deployment.rl_player import RlPlayer
from simtoolreal_shared import robot
from simtoolreal_shared.policy import decode_targets

from cbench_worker import S0SocketServer

from .observation import FRAMES, Encoder, training_limits


class SimToolRealPolicy:
    manifest: ClassVar[dict] = {
        "name": "simtoolreal",
        "version": "1.0.0",
        "robot_id": "kuka_iiwa_14_sharpa",
        "control_dt": 1 / 60,
        "goal_type": "object_centric",
        "obs_modality": "state",
        "generalist_level": "multi_object",
        "requires_privileged_object_pose": True,
        "metadata": {"robot_frames": FRAMES, "hand_mode": "single_left"},
    }

    def __init__(self, player, calibration):
        self.player = player
        self.calibration = calibration
        self.limits = training_limits()

    def reset(self, episode_meta):
        self.encoder = Encoder(episode_meta, self.calibration, self.limits)
        self.player.player.init_rnn()
        self.first = True

    def decode_action(self, action):
        enc = self.encoder
        if action.shape != (1, 29) or not torch.isfinite(action).all():
            raise ValueError("Expected 29 finite policy outputs")
        enc.targets = decode_targets(enc.targets, action, enc.low, enc.high)
        return {
            "mode": "joint_position",
            "joint_targets": enc.targets[0, enc.inverse].tolist(),
        }

    @torch.no_grad()
    def act(self, obs):
        features = self.encoder.encode(obs)
        if self.first:
            # Native rollout applies one zero normalized action before inference.
            self.first = False
            return self.decode_action(torch.zeros(1, 29))
        action = self.player.get_normalized_action(
            features.to(self.player.device), deterministic_actions=True
        )
        return self.decode_action(action.cpu())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--policy-dir",
        type=Path,
        default=Path(robot.__file__).resolve().parents[1] / "pretrained_policy",
    )
    parser.add_argument(
        "--calibration", type=Path, default=Path(__file__).with_name("calibration.yaml")
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    player = RlPlayer(
        140,
        29,
        str(args.policy_dir / "config.yaml"),
        str(args.policy_dir / "model.pth"),
        args.device,
    )
    policy = SimToolRealPolicy(player, yaml.safe_load(args.calibration.read_text()))
    server = S0SocketServer(policy, args.socket)
    signal.signal(signal.SIGTERM, lambda *_: server.stop())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
