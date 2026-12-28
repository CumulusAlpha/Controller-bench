"""Dual-mode S0 controller interface: In-process Python ABC + Out-of-process Unix Socket Worker."""

from __future__ import annotations

import os
import socket
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from ..core.taxonomy import ControllerManifest, GeneralistLevel, GoalType, ObsModality
from ..core.types import ActionCmd, ObsPacket
from .wire_protocol import PROTOCOL_VERSION, recv_message, send_message


class S0Controller(ABC):
    """Mode A — In-process Python S0 Controller protocol."""

    @property
    @abstractmethod
    def manifest(self) -> ControllerManifest:
        """Declare controller taxonomy (goal_type, obs_modality, generalist_level)."""

    def reset(self, episode_meta: dict[str, Any]) -> None:
        """Reset internal recurrent/history state at the start of an episode."""

    @abstractmethod
    def act(self, obs: ObsPacket) -> ActionCmd:
        """Compute next control command given taxonomy-filtered `ObsPacket`."""

    def close(self) -> None:
        """Release resources."""


class HoldController(S0Controller):
    """Minimal reference baseline: holds initial joint configuration."""

    def __init__(
        self,
        *,
        name: str = "baseline_hold",
        obs_modality: ObsModality = ObsModality.PROPRIO_ONLY,
        goal_type: GoalType = GoalType.OBJECT_CENTRIC,
    ) -> None:
        self._manifest = ControllerManifest(
            name=name,
            version="0.1.0",
            goal_type=goal_type,
            obs_modality=obs_modality,
            generalist_level=GeneralistLevel.GENERALIST,
        )
        self._init_qpos: list[float] | None = None

    @property
    def manifest(self) -> ControllerManifest:
        return self._manifest

    def reset(self, episode_meta: dict[str, Any]) -> None:
        self._init_qpos = None

    def act(self, obs: ObsPacket) -> ActionCmd:
        q = list(obs.proprio.get("robot_qpos", []))
        if self._init_qpos is None:
            self._init_qpos = list(q)
        return ActionCmd(joint_targets=list(self._init_qpos), mode="joint_position")


class ReactiveGraspController(S0Controller):
    """Lightweight state-based heuristic baseline for smoke-testing Tracks 1-3."""

    def __init__(self, *, name: str = "baseline_reactive_grasp") -> None:
        self._manifest = ControllerManifest(
            name=name,
            version="0.1.0",
            goal_type=GoalType.HAND_OBJECT,
            obs_modality=ObsModality.STATE,
            generalist_level=GeneralistLevel.GENERALIST,
        )
        self._step = 0

    @property
    def manifest(self) -> ControllerManifest:
        return self._manifest

    def reset(self, episode_meta: dict[str, Any]) -> None:
        self._step = 0

    def act(self, obs: ObsPacket) -> ActionCmd:
        self._step += 1
        q = np.asarray(obs.proprio.get("robot_qpos", []), dtype=np.float32)
        target_q = obs.goal.get("target_robot_qpos")
        if target_q is not None and len(target_q) == len(q):
            tgt = np.asarray(target_q, dtype=np.float32)
            cmd = q + 0.25 * (tgt - q)
        else:
            # Gentle curling grasp modulation driven by goal direction
            phase = 0.08 * np.sin(0.05 * self._step)
            cmd = q + phase * np.ones_like(q)
        return ActionCmd(joint_targets=cmd.tolist(), mode="joint_position")


class SocketS0Controller(S0Controller):
    """Mode B — Out-of-process Unix Domain Socket S0 Client.

    Allows evaluating external S0 policies (POISE / DexGO / DexHOT / DexTrack / custom RL)
    living in separate virtualenvs or containers with zero dependency conflicts.
    """

    def __init__(self, socket_path: str | Path, *, timeout_s: float = 30.0) -> None:
        self.socket_path = str(socket_path)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.settimeout(timeout_s)
        self._sock.connect(self.socket_path)
        send_message(self._sock, {"type": "hello", "protocol": PROTOCOL_VERSION})
        reply = recv_message(self._sock)
        if reply.get("type") != "manifest":
            raise RuntimeError(f"Expected manifest reply from S0 worker, got: {reply}")
        self._manifest = ControllerManifest.model_validate(reply["manifest"])

    @property
    def manifest(self) -> ControllerManifest:
        return self._manifest

    def reset(self, episode_meta: dict[str, Any]) -> None:
        send_message(self._sock, {"type": "reset", "episode_meta": episode_meta})
        reply = recv_message(self._sock)
        if reply.get("type") != "ok":
            raise RuntimeError(f"S0 worker reset failed: {reply}")

    def act(self, obs: ObsPacket) -> ActionCmd:
        send_message(self._sock, {"type": "act", "obs": obs.model_dump(mode="json")})
        reply = recv_message(self._sock)
        if reply.get("type") != "action":
            raise RuntimeError(f"S0 worker act failed: {reply}")
        return ActionCmd.model_validate(reply["action"])

    def close(self) -> None:
        try:
            send_message(self._sock, {"type": "close"})
        except Exception:
            pass
        try:
            self._sock.close()
        except Exception:
            pass


class S0SocketServer:
    """Unix socket server wrapper to expose any `S0Controller` out-of-process."""

    def __init__(self, controller: S0Controller, socket_path: str | Path) -> None:
        self.controller = controller
        self.socket_path = str(socket_path)
        self._stop_event = threading.Event()
        self._server_sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

    def _serve_conn(self, conn: socket.socket) -> None:
        with conn:
            while not self._stop_event.is_set():
                try:
                    msg = recv_message(conn)
                except EOFError:
                    break
                mtype = msg.get("type")
                if mtype == "hello":
                    send_message(
                        conn,
                        {
                            "type": "manifest",
                            "protocol": PROTOCOL_VERSION,
                            "manifest": self.controller.manifest.model_dump(mode="json"),
                        },
                    )
                elif mtype == "reset":
                    self.controller.reset(msg.get("episode_meta", {}))
                    send_message(conn, {"type": "ok"})
                elif mtype == "act":
                    obs = ObsPacket.model_validate(msg["obs"])
                    cmd = self.controller.act(obs)
                    send_message(conn, {"type": "action", "action": cmd.model_dump(mode="json")})
                elif mtype == "close":
                    break
                else:
                    send_message(conn, {"type": "error", "message": f"Unknown message type: {mtype}"})

    def serve_forever(self) -> None:
        if os.path.exists(self.socket_path):
            os.unlink(self.socket_path)
        Path(self.socket_path).parent.mkdir(parents=True, exist_ok=True)
        self._server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server_sock.bind(self.socket_path)
        self._server_sock.listen(4)
        self._server_sock.settimeout(0.5)
        while not self._stop_event.is_set():
            try:
                conn, _ = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._serve_conn(conn)

    def start_background(self) -> None:
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        # Wait briefly until socket file appears
        import time

        for _ in range(50):
            if os.path.exists(self.socket_path):
                return
            time.sleep(0.02)

    def stop(self) -> None:
        self._stop_event.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass


def build_builtin_controller(name: str, socket_path: str | None = None) -> S0Controller:
    if socket_path:
        return SocketS0Controller(socket_path)
    if name in {"hold", "baseline_hold"}:
        return HoldController()
    if name in {"reactive", "reactive_grasp", "baseline_reactive_grasp"}:
        return ReactiveGraspController()
    raise ValueError(f"Unknown built-in controller {name!r}. Use hold, reactive, or --socket <unix.sock>.")
