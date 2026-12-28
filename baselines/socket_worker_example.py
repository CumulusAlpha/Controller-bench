"""Example out-of-process S0 controller worker communicating over a Unix domain socket.

Usage:
    # Terminal 1: start isolated S0 worker (can live in any separate Python/CUDA venv!)
    uv run python baselines/socket_worker_example.py --socket /tmp/cbench_s0.sock --mode reactive

    # Terminal 2: evaluate on Track 1 / 2 / 3
    uv run python tracks/track1_atomic/eval.py --socket /tmp/cbench_s0.sock --max-episodes 5
"""

from __future__ import annotations

import argparse

from controller_bench.adapters.controller_api import S0SocketServer, build_builtin_controller


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an out-of-process S0 Unix socket worker.")
    parser.add_argument("--socket", type=str, required=True, help="Unix socket path to bind")
    parser.add_argument("--mode", type=str, default="reactive", choices=["hold", "reactive"])
    args = parser.parse_args()

    ctrl = build_builtin_controller(args.mode)
    server = S0SocketServer(ctrl, args.socket)
    print(f"[S0 Worker] Serving {ctrl.manifest.name} on unix://{args.socket} ...")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
