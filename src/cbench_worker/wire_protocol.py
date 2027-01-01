"""Stdlib-only length-framed JSON wire protocol over AF_UNIX sockets.

Design inspired by `DexRetargetBench/h2r-bench` (`h2r_io.client`).
Zero third-party dependencies so external S0 controller repos can copy or import
this file directly inside completely isolated virtualenvs or containers.
"""

from __future__ import annotations

import json
import math
import socket
import struct
from typing import Any

PROTOCOL_VERSION = "controller-bench-s0-v1"
MAX_MESSAGE_BYTES = 32 * 1024 * 1024


def encode_message(payload: dict[str, Any]) -> bytes:
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_MESSAGE_BYTES:
        raise ValueError(f"Wire message exceeds {MAX_MESSAGE_BYTES} bytes")
    return raw


def send_message(sock: socket.socket, payload: dict[str, Any]) -> None:
    raw = encode_message(payload)
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("Peer closed Unix socket connection")
        buf.extend(chunk)
    return bytes(buf)


def _reject_non_finite(val: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite float in wire payload: {val}")
    return f


def recv_message(sock: socket.socket) -> dict[str, Any]:
    (size,) = struct.unpack("!I", _recv_exact(sock, 4))
    if not (0 < size <= MAX_MESSAGE_BYTES):
        raise ValueError(f"Invalid wire message size: {size}")
    data = json.loads(
        _recv_exact(sock, size).decode("utf-8"),
        parse_float=_reject_non_finite,
        parse_constant=lambda c: (_ for _ in ()).throw(
            ValueError(f"Invalid JSON constant: {c}")
        ),
    )
    if not isinstance(data, dict):
        raise ValueError("Wire message must be a JSON object")  # noqa: TRY004 - invalid wire value
    return data
