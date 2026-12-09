"""Length-prefixed frames between the front end and the model worker. Standard library only: the front end imports this.

A frame is a 4-byte big-endian header length, a JSON object header whose `size` is the body's length, then the body.
Limits are checked before anything they cover is read, so a bad peer can't make either side allocate past them.
"""

import json
import math
import struct

MAX_HEADER = 64 * 1024
MAX_BODY = 16 * 1024 * 1024
_LENGTH = struct.Struct(">I")


class FrameError(ValueError):
    """A frame over the limits, malformed, or cut short."""


def send_frame(sock, header: dict, body: bytes = b"") -> None:
    body = bytes(body)
    if len(body) > MAX_BODY:
        raise FrameError("frame body over the limit")
    data = json.dumps({**header, "size": len(body)}, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > MAX_HEADER:
        raise FrameError("frame header over the limit")
    sock.sendall(_LENGTH.pack(len(data)) + data)
    if body:
        sock.sendall(body)


def _exact(sock, count: int, *, at_start: bool = False) -> bytes:
    chunks, received = [], 0
    while received < count:
        chunk = sock.recv(min(count - received, 1 << 20))
        if not chunk:
            if at_start and received == 0:
                raise EOFError("peer closed between frames")
            raise FrameError("frame cut short")
        chunks.append(chunk)
        received += len(chunk)
    return b"".join(chunks)


def _reject_constant(name):
    raise FrameError(f"frame header has {name}")


def recv_frame(sock) -> tuple[dict, bytes]:
    """One frame; EOFError on a clean close between frames, FrameError on anything else wrong."""
    (length,) = _LENGTH.unpack(_exact(sock, _LENGTH.size, at_start=True))
    if length > MAX_HEADER:
        raise FrameError("frame header over the limit")
    try:
        header = json.loads(_exact(sock, length), parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise FrameError("frame header is not JSON") from None
    if not isinstance(header, dict):
        raise FrameError("frame header is not an object")
    size = header.get("size")
    if type(size) is not int or size < 0:
        raise FrameError("frame size missing or invalid")
    if size > MAX_BODY:
        raise FrameError("frame body over the limit")
    return header, _exact(sock, size) if size else b""
