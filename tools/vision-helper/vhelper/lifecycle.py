"""The model worker's lifecycle: started on demand, ended to give its memory back. Never imports Torch.

One thread (the dispatcher in `pages`) uses a `Lifecycle` at a time; `state()`, `loaded_at` and `footprint_gb` are
also read from other threads, which only ever see a consistent snapshot under the lock.

- `state()` is `started` while a worker process is alive, else `idle`. A worker that exits on its own idle timer is
  noticed by its process exit, without error; the next `ensure_worker()` starts a fresh one.
- `after_page()` reads the worker's footprint (`stats`) and counts pages; a restart falls due after
  `restart_after_pages` pages or when the footprint passes `max_gb` (an unknown footprint is never over). The
  dispatcher calls `restart_if_due()` only when no page has step-2 work left in the worker.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, UTC
import os
import socket
import subprocess
import sys
import threading
import time

from vbench.helper import ensure_run, peer_uid

from .config import Config, run_dir
from .frames import FrameError, recv_frame, send_frame

Launch = Callable[[list[str], Mapping[str, str]], "subprocess.Popen"]
# How long an op that broke waits for the worker's exit status (to tell an idle exit from a crash).
EXIT_STATUS_WAIT_S = 1.0


class WorkerFailed(RuntimeError):
    """The worker could not be started or reached, or died during an op; it has been ended."""


def default_launch(argv, env):
    return subprocess.Popen(argv, env=dict(env), stdin=subprocess.DEVNULL, close_fds=True)


class Lifecycle:
    def __init__(self, cfg: Config, launch: Launch = default_launch, *, connect_timeout: float = 60.0,
                 op_timeout: float = 600.0, stop_timeout: float = 5.0):
        self.cfg = cfg
        self.launch = launch
        self.connect_timeout = connect_timeout
        self.op_timeout = op_timeout
        self.stop_timeout = stop_timeout
        self.socket_path = run_dir(cfg) / "worker.sock"
        self._lock = threading.Lock()
        self._process = None
        self._connection = None
        self._loaded_at = None
        self._footprint_gb = None
        self._pages = 0  # read by the current worker
        self._restart_due = False
        self._closed = False

    # Read from any thread.

    def state(self) -> str:
        with self._lock:
            process = self._process
        return "started" if process is not None and process.poll() is None else "idle"

    @property
    def loaded_at(self) -> str | None:
        with self._lock:
            return self._loaded_at if self._alive() else None

    @property
    def footprint_gb(self) -> float | None:
        with self._lock:
            return self._footprint_gb if self._alive() else None

    @property
    def closing(self) -> bool:
        """True once `close()` has begun: a failure from then on is the Stop's, not a page's."""
        return self._closed

    @property
    def restart_due(self) -> bool:
        return self._restart_due

    def _alive(self):
        return self._process is not None and self._process.poll() is None

    # Used by the dispatcher thread only.

    def argv(self) -> list[str]:
        return [sys.executable, "-m", "vhelper.worker", "--socket", str(self.socket_path),
                "--idle-s", str(self.cfg.idle_s)]

    def env(self) -> dict[str, str]:
        env = {name: value for name, value in os.environ.items() if not name.startswith("VISION_")}
        # The kit's model_dir finds the weights under <root>/models; weights load offline only. The worker never
        # sees the key.
        env.update(VISION_BENCH_ROOT=str(self.cfg.root), HF_HUB_OFFLINE="1")
        return env

    def ensure_worker(self) -> None:
        if self._alive() and self._connection is not None:
            return
        self.stop()  # Reap a worker that exited (idle timer or crash) and its connection.
        if self._closed:
            raise WorkerFailed("front end closing")
        ensure_run(run_dir(self.cfg))
        try:
            process = self.launch(self.argv(), self.env())
        except OSError as error:
            raise WorkerFailed("worker could not be started") from error
        with self._lock:
            self._process = process
            self._loaded_at = datetime.now(UTC).isoformat(timespec="seconds")
            self._footprint_gb = None
            closed = self._closed  # Set under this lock by close(), which then sees this process or none.
        if closed:  # close() ran during the launch and missed this process: end it here.
            self.stop()
            raise WorkerFailed("front end closing")
        self._pages = 0
        self._restart_due = False
        try:
            self._connection = self._connect(process)
        except WorkerFailed:
            self.stop()
            raise

    def _connect(self, process):
        deadline = time.monotonic() + self.connect_timeout
        while True:
            if process.poll() is not None:
                raise WorkerFailed("worker exited while starting")
            connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                connection.settimeout(max(0.01, deadline - time.monotonic()))
                connection.connect(str(self.socket_path))
                if peer_uid(connection) != os.getuid():
                    raise WorkerFailed("worker socket belongs to another user")
                return connection
            except (FileNotFoundError, ConnectionRefusedError, socket.timeout):
                connection.close()
            except WorkerFailed:
                connection.close()
                raise
            except OSError as error:
                connection.close()
                raise WorkerFailed("worker socket unusable") from error
            if time.monotonic() >= deadline:
                raise WorkerFailed("worker did not listen in time")
            time.sleep(0.05)

    def call(self, header: dict, body: bytes = b"", *, start: bool = False,
             retry_idle_exit: bool = False) -> tuple[dict, bytes]:
        """One op. A worker error reply (`{error}`) is returned as is; a broken worker raises WorkerFailed.

        Only `start=True` (a page's step 1) may start a worker; any other op on a worker that is gone fails, since
        the pages it held went with it. With `retry_idle_exit`, an op that met a worker which had just exited
        cleanly on its own idle timer (exit status 0: the race between its timer and this op) is sent once more to
        a fresh worker. A crash (any other status) is never retried.
        """
        fresh = not (self._alive() and self._connection is not None)
        if start:
            self.ensure_worker()
        elif fresh:
            raise WorkerFailed("no worker running")
        connection, process = self._connection, self._process
        if connection is None or process is None:
            raise WorkerFailed("worker ended")
        try:
            connection.settimeout(self.op_timeout)
            send_frame(connection, header, body)
            return recv_frame(connection)
        except (OSError, FrameError, EOFError) as error:
            try:
                idle_exit = process.wait(EXIT_STATUS_WAIT_S) == 0
            except subprocess.TimeoutExpired:
                idle_exit = False
            self.stop()
            if start and retry_idle_exit and idle_exit and not fresh and not self._closed:
                return self.call(header, body, start=True)
            raise WorkerFailed("worker failed during an op") from error

    def after_page(self, read: bool) -> None:
        """After a read or a clean: count it and check the footprint."""
        if read:
            self._pages += 1
            if self._pages >= self.cfg.restart_after_pages:
                self._restart_due = True
        if not self._alive():
            return
        try:
            reply, _ = self.call({"op": "stats"})
        except WorkerFailed:
            return
        footprint = reply.get("footprint_gb")
        if not isinstance(footprint, (int, float)) or isinstance(footprint, bool):
            footprint = None  # Unknown never counts as over.
        with self._lock:
            self._footprint_gb = footprint
        if footprint is not None and footprint > self.cfg.max_gb:
            self._restart_due = True

    def restart_if_due(self) -> bool:
        if self._restart_due:
            self.stop()
            return True
        return False

    def unload(self) -> None:
        """End the worker now. The dispatcher calls this only once no page has work left in it."""
        self.stop()

    def close(self) -> None:
        """From any thread: nothing starts a worker afterwards, and an op in flight is broken off (socket shut down,
        worker terminated). The thread that owns the lifecycle then calls `stop()` to release the rest; closing the
        socket here could pull its file descriptor from under that thread's blocked read."""
        with self._lock:
            self._closed = True
            connection, process = self._connection, self._process
        if connection is not None:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if process is not None and process.poll() is None:
            process.terminate()

    def stop(self) -> None:
        """End the worker and forget it; safe to call when none is running."""
        connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()
        with self._lock:
            process, self._process = self._process, None
            self._loaded_at = None
            self._footprint_gb = None
        self._restart_due = False
        self._pages = 0
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(self.stop_timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(self.stop_timeout)
        else:
            process.wait(self.stop_timeout)  # Reap it.
