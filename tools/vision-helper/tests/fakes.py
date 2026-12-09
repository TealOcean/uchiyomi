"""Fakes for the front end's tests: a fake model worker that speaks real frames on the real socket path, and a
launcher that starts it in a thread instead of a process. No models, no network, no subprocesses."""

import json
import os
import select
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import threading
import time

from vhelper.config import Config
from vhelper.frames import recv_frame, send_frame

KEY = "k" * 40
SECRET_TEXT = "SECRET-READING"
PATCH_BYTES = b"\x89PNG-fake-patch-bytes"
W, H = 300, 200


def caption_page():
    """A bubble and a caption: the caption gets a cleanup patch."""
    return [
        {"id": "r0", "cls": "bubble", "box": [10, 10, 100, 100], "shape": {"size": [H, W], "counts": [0]},
         "ink": {"size": [H, W], "counts": [0]}, "blocks": [[20, 20, 40, 90]], "fill": [0, 0, 0],
         "outline": None, "tilt": 0.0, "text": SECRET_TEXT},
        {"id": "r1", "cls": "caption", "box": [150, 10, 200, 100], "shape": {"size": [H, W], "counts": [0]},
         "ink": {"size": [H, W], "counts": [0]}, "blocks": [[150, 10, 200, 100]], "fill": [0, 0, 0],
         "outline": None, "tilt": 0.0, "text": SECRET_TEXT},
    ]


def bubble_page():
    """Only a bubble: nothing to clean."""
    return caption_page()[:1]


class IdleExit(Exception):
    """The fake worker's idle timer fired as an op arrived."""


class Script:
    """What every fake worker answers; shared by all workers one launcher starts, so tests can steer them."""

    def __init__(self):
        self.regions = caption_page
        self.footprint_gb = 1.0
        self.ops = []  # (worker number, op, page_id)
        self.gates = {}  # op -> threading.Event the op waits on
        self.arrived = {}  # op -> threading.Event set when the op arrives
        self.crash_on = set()  # ops after which the worker dies without answering
        self.exit_once = set()  # ops the worker meets as its idle timer fires: it exits cleanly (status 0), once
        self.load_error = None  # an error name: every `load` answers `{error: load_error}` (models that won't load)
        self.lock = threading.Lock()

    def gate(self, op):
        self.gates[op] = threading.Event()
        self.arrived[op] = threading.Event()
        return self.gates[op]

    def handle(self, number, header, body):
        op = header.get("op")
        with self.lock:
            self.ops.append((number, op, header.get("page_id")))
        if op in self.arrived:
            self.arrived[op].set()
        if op in self.gates:
            assert self.gates[op].wait(10), f"gate {op} never opened"
        if op in self.crash_on:
            raise ConnectionAbortedError("fake crash")
        if op in self.exit_once:
            self.exit_once.discard(op)
            raise IdleExit()
        if op == "load":
            return ({"error": self.load_error} if self.load_error else {"ok": True}), b""
        if op == "read":
            regions = self.regions()
            return {"width": W, "height": H, "count": len(regions)}, json.dumps(regions).encode()
        if op == "clean":
            return {"patches": [{"region_id": "r1", "x": 150, "y": 10, "w": 50, "h": 90,
                                 "size": len(PATCH_BYTES)}]}, PATCH_BYTES
        if op == "drop":
            return {}, b""
        if op == "stats":
            return {"footprint_gb": self.footprint_gb, "pages": 0, "held": 0}, b""
        return {"error": "ValueError"}, b""


class FakeWorkerProcess:
    """Stands in for `python -m vhelper.worker`: binds the socket, serves frames, exits after idle_s.

    Its sockets are closed only by its own thread: `terminate()` and `kill()` set a flag it polls, so no test thread
    pulls a descriptor from under a blocked call (a reused descriptor number could then serve the wrong socket).
    """

    POLL = 0.02

    def __init__(self, number, path, idle_s, script):
        self.number, self.path, self.idle_s, self.script = number, Path(path), idle_s, script
        self.pid = 900000 + number
        self.returncode = None
        self.terminated = False
        self._stop_code = None
        self._done = threading.Event()
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(str(self.path))
        self._listener.listen(1)
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        code = 0
        deadline = time.monotonic() + self.idle_s
        try:
            with self._listener:
                while self._stop_code is None and time.monotonic() < deadline:
                    if not select.select([self._listener], [], [], self.POLL)[0]:
                        continue
                    connection, _ = self._listener.accept()
                    with connection:
                        result = self._converse(connection, deadline)
                    if result is None:
                        return
                    if isinstance(result, int):
                        code = result
                        return
                    deadline = result
        finally:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            self.returncode = self._stop_code if self._stop_code is not None else code
            self._done.set()

    def _converse(self, connection, deadline):
        """New deadline when the client hangs up, None on idle exit, an exit code when the worker dies."""
        connection.settimeout(0.5)
        while self._stop_code is None:
            if time.monotonic() >= deadline:
                return None
            if not select.select([connection], [], [], self.POLL)[0]:
                continue
            try:
                header, body = recv_frame(connection)
            except (EOFError, OSError):
                return deadline
            try:
                reply, data = self.script.handle(self.number, header, body)
            except ConnectionAbortedError:
                return -9
            except IdleExit:
                return 0
            deadline = time.monotonic() + self.idle_s
            if self._stop_code is not None:
                break  # Terminated while working: a real process would be gone.
            try:
                send_frame(connection, reply, data)
            except OSError:
                return deadline
        return deadline

    def _stop(self, code):
        if self._stop_code is None and not self._done.is_set():
            self._stop_code = code

    def poll(self):
        return self.returncode if self._done.is_set() else None

    def terminate(self):
        self.terminated = True
        self._stop(-15)

    def kill(self):
        self._stop(-9)

    def wait(self, timeout=None):
        if not self._done.wait(timeout):
            raise subprocess.TimeoutExpired("fake-worker", timeout)
        return self.returncode


class Launcher:
    """`launch(argv, env)` for the front end: records each launch and starts a fake worker."""

    def __init__(self, script):
        self.script = script
        self.calls = []  # (argv, env)
        self.processes = []

    def __call__(self, argv, env):
        self.calls.append((list(argv), dict(env)))
        path = argv[argv.index("--socket") + 1]
        idle_s = float(argv[argv.index("--idle-s") + 1])
        process = FakeWorkerProcess(len(self.processes) + 1, path, idle_s, self.script)
        self.processes.append(process)
        return process


def make_root():
    """A short root under /tmp: macOS limits Unix-socket paths to 103 bytes."""
    root = Path(tempfile.mkdtemp(prefix="vh-", dir="/tmp"))
    return root


def remove_root(root):
    shutil.rmtree(root, ignore_errors=True)


def config(root, **overrides):
    values = dict(root=root, listen_host="127.0.0.1", listen_port=0, key=KEY, idle_s=30.0, restart_after_pages=100,
                  max_gb=10.0, label="test-vision", menu_label="test-vision-menu")
    values.update(overrides)
    return Config(**values)


def wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def ensure_run(root):
    run = Path(root) / "run"
    run.mkdir(mode=0o700, exist_ok=True)
    os.chmod(run, 0o700)
    return run
