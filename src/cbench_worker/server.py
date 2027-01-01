"""Serve a single stateful policy over the Controller Bench v1 Unix socket protocol."""

from __future__ import annotations

import socket
import threading
from contextlib import suppress
from pathlib import Path
from typing import Any

from .wire_protocol import PROTOCOL_VERSION, recv_message, send_message


class S0SocketServer:
    """The policy exposes a manifest dict, reset(meta) and act(obs) -> action dict.

    Connections are serialized because the policy may retain history between calls.
    A client close ends its session. The caller owns the policy and its resources.
    """

    def __init__(self, controller: Any, socket_path: str | Path) -> None:
        self.controller = controller
        self.socket_path = str(socket_path)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._conn: socket.socket | None = None

    def _manifest(self) -> dict:
        return self.controller.manifest

    def _act(self, obs: dict) -> dict:
        return self.controller.act(obs)

    def _serve_conn(self, conn: socket.socket) -> None:
        msg = recv_message(conn)
        if msg.get("type") != "hello" or msg.get("protocol") != PROTOCOL_VERSION:
            send_message(
                conn,
                {"type": "error", "message": f"Expected hello for {PROTOCOL_VERSION}"},
            )
            return
        send_message(
            conn,
            {
                "type": "manifest",
                "protocol": PROTOCOL_VERSION,
                "manifest": self._manifest(),
            },
        )
        ready = False
        while not self._stop.is_set():
            msg = recv_message(conn)
            kind = msg.get("type")
            if kind == "close":
                return
            if kind == "reset":
                self.controller.reset(msg.get("episode_meta", {}))
                ready = True
                send_message(conn, {"type": "ok"})
            elif kind == "act" and ready:
                send_message(conn, {"type": "action", "action": self._act(msg["obs"])})
            else:
                raise ValueError(
                    f"Unexpected request {kind!r} (reset required before act)"
                )

    def _listen(self) -> socket.socket:
        path = Path(self.socket_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Never unlink an existing file or displace another worker.
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(self.socket_path)
            listener.listen(4)
            listener.settimeout(0.2)
        except BaseException:
            listener.close()
            raise
        return listener

    def _run(self, listener: socket.socket) -> None:
        path = Path(self.socket_path)
        bound = path.stat()
        try:
            with listener:
                while not self._stop.is_set():
                    try:
                        conn, _ = listener.accept()
                    except socket.timeout:  # noqa: UP041 - also support Python 3.8/3.9 workers
                        continue
                    with conn:
                        self._conn = conn
                        try:
                            if not self._stop.is_set():
                                self._serve_conn(conn)
                        except (EOFError, ConnectionError):
                            pass
                        except Exception as exc:  # noqa: BLE001 - isolate third-party policy failures
                            # An invalid packet or a policy error ends this session only.
                            with suppress(OSError):
                                send_message(
                                    conn, {"type": "error", "message": str(exc)[:2048]}
                                )
                        finally:
                            self._conn = None
        finally:
            with suppress(FileNotFoundError):
                if path.stat().st_ino == bound.st_ino:
                    path.unlink()

    def serve_forever(self) -> None:
        self._run(self._listen())

    def start_background(self) -> None:
        # Bind synchronously so callers can connect immediately or see bind errors.
        listener = self._listen()
        self._thread = threading.Thread(target=self._run, args=(listener,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        conn = self._conn
        if conn is not None:
            with suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
