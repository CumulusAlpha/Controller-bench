"""Exercise the actual external worker with no site-packages or benchmark source."""

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cbench_worker import PROTOCOL_VERSION, S0SocketServer
from cbench_worker.wire_protocol import recv_message, send_message
from controller_bench.adapters import SocketS0Controller
from controller_bench.core.types import ObsPacket

ROOT = Path(__file__).resolve().parents[1]


def observation(q):
    return ObsPacket(
        episode_id="episode",
        step_index=0,
        sim_time_s=0,
        active_goal_index=0,
        proprio={"robot_qpos": q},
    )


def test_isolated_example_worker(tmp_path):
    shutil.copytree(ROOT / "src/cbench_worker", tmp_path / "cbench_worker")
    shutil.copyfile(ROOT / "baselines/socket_worker_example.py", tmp_path / "worker.py")
    path = tmp_path / "s.sock"
    proc = subprocess.Popen(
        [sys.executable, "-S", "worker.py", "--socket", str(path), "--mode", "hold"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": ""},
    )
    try:
        deadline = time.monotonic() + 5
        while not path.is_socket():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.01)
        for _ in range(2):
            client = SocketS0Controller(path, timeout_s=2)
            try:
                assert client.manifest.name == "baseline_hold"
                client.reset({})
                assert client.act(observation([1, 2])).joint_targets == [1, 2]
                assert client.act(observation([3, 4])).joint_targets == [1, 2]
                client.reset({})
                assert client.act(observation([3, 4])).joint_targets == [3, 4]
            finally:
                client.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    assert proc.returncode == 0
    assert not path.exists()


def test_invalid_connection_does_not_kill_worker(tmp_path):
    class Policy:
        def __init__(self):
            self.manifest = {"name": "test"}

        def reset(self, meta):
            pass

        def act(self, obs):
            return {"joint_targets": [0]}

    path = tmp_path / "s.sock"
    server = S0SocketServer(Policy(), path)
    server.start_background()
    try:
        with pytest.raises(OSError):
            S0SocketServer(Policy(), path).start_background()
        for version in ["invalid", PROTOCOL_VERSION]:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(2)
                conn.connect(str(path))
                send_message(conn, {"type": "hello", "protocol": version})
                if version == PROTOCOL_VERSION:
                    assert recv_message(conn)["type"] == "manifest"
                    send_message(conn, {"type": "act", "obs": {}})
                assert recv_message(conn)["type"] == "error"
        client = SocketS0Controller(path, timeout_s=2)
        try:
            client.reset({})
            assert client.act(observation([1])).joint_targets == [0]
        finally:
            client.close()
    finally:
        server.stop()
    assert not path.exists()
