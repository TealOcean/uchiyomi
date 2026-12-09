"""Frame codec over real socket pairs: no files, no models."""

import json
import socket
import struct

import pytest

from vhelper.frames import MAX_BODY, MAX_HEADER, FrameError, recv_frame, send_frame


@pytest.fixture
def pair():
    a, b = socket.socketpair()
    b.settimeout(2)
    yield a, b
    a.close()
    b.close()


def test_round_trip(pair):
    a, b = pair
    send_frame(a, {"op": "read", "page_id": "p1"}, b"\x00image bytes\xff")
    send_frame(a, {"op": "stats"})
    assert recv_frame(b) == ({"op": "read", "page_id": "p1", "size": 13}, b"\x00image bytes\xff")
    assert recv_frame(b) == ({"op": "stats", "size": 0}, b"")


def test_clean_close_is_eof(pair):
    a, b = pair
    a.close()
    with pytest.raises(EOFError):
        recv_frame(b)


def test_send_refuses_oversize(pair):
    a, _ = pair
    with pytest.raises(FrameError):
        send_frame(a, {"pad": "x" * MAX_HEADER})
    with pytest.raises(FrameError):
        send_frame(a, {}, bytes(MAX_BODY + 1))


def test_oversize_header_refused_before_reading_it(pair):
    a, b = pair
    a.sendall(struct.pack(">I", MAX_HEADER + 1))
    # Nothing else is sent: reading on would time out instead of raising FrameError.
    with pytest.raises(FrameError):
        recv_frame(b)


def test_oversize_body_refused_before_reading_it(pair):
    a, b = pair
    header = json.dumps({"op": "read", "size": MAX_BODY + 1}).encode()
    a.sendall(struct.pack(">I", len(header)) + header)
    with pytest.raises(FrameError):
        recv_frame(b)


@pytest.mark.parametrize("data", [
    b"\x00\x00",  # half a length prefix
    struct.pack(">I", 20) + b'{"op":',  # half a header
    struct.pack(">I", 13) + b'{"size": 10 }' + b"12345",  # half a body
])
def test_truncated_stream_raises(pair, data):
    a, b = pair
    a.sendall(data)
    a.close()
    with pytest.raises(FrameError):
        recv_frame(b)


@pytest.mark.parametrize("header", [b"not json", b"[1, 2]", b'{"op": "x"}', b'{"size": -1}', b'{"size": 1.5}',
                                    b'{"size": true}', b'{"size": NaN}'])
def test_malformed_header_raises(pair, header):
    a, b = pair
    a.sendall(struct.pack(">I", len(header)) + header + b"x")
    with pytest.raises(FrameError):
        recv_frame(b)
