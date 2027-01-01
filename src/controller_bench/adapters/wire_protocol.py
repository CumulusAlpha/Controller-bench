"""Compatibility imports for the shared, standard-library-only S0 protocol."""

from cbench_worker.wire_protocol import (
    MAX_MESSAGE_BYTES,
    PROTOCOL_VERSION,
    encode_message,
    recv_message,
    send_message,
)

__all__ = [
    "MAX_MESSAGE_BYTES",
    "PROTOCOL_VERSION",
    "encode_message",
    "recv_message",
    "send_message",
]
