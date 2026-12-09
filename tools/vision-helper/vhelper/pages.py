"""Page bookkeeping between a page's two steps, and the one thread that talks to the model worker. No Torch.

The dispatcher runs every worker op on its own thread, one at a time, in this order: a waiting step 1 (`read`)
before any step 2 (`clean`), since readings gate translation; an `unload` only once neither is left. Between jobs,
when no page has step-2 work left in the worker, a restart that fell due (restart cap, memory guard) ends it.

An exception nobody expected fails only the job it came from (503) and is logged by type alone; the thread goes on.
A read is two worker ops: `load` (the models), then `read` (the page). Any failure at `load` (including a worker
that can't start) is the helper's: 503, never counted against the page. Once the models are ready, a `read` the
worker fails without blaming the page (an `{error}` reply without `page`, a crash, a timeout) is 503, but the same
request failing that way twice in a row is the page's fault after all: 422, so uchiyomi stops retrying it.
On close, reads still queued are refused and step-2 work queued or in flight gets up to DRAIN_S to finish, so the
patches of a page translated across a Stop are kept.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import logging
import secrets
import threading
import time

from .lifecycle import Lifecycle, WorkerFailed

log = logging.getLogger("vhelper.pages")

RETENTION_S = 600.0
# Stop's worst case, every wait at its coded bound: main's 1 s poll for the signal, 12 s of drain, 1 s for an op in
# flight to read the worker's exit status, 2 x 5 s to stop the worker (Lifecycle's stop_timeout: SIGTERM, wait,
# SIGKILL, wait; a worker that has not exited 5 s after SIGTERM is killed), 0.1 s for the HTTP server's poll and
# 2 x 1 s of thread joins = 26.1 s, inside launchd's ExitTimeOut of 30 s (plists.py) by 3.9 s. test_install checks
# the sum.
DRAIN_S = 12.0
CAPACITY = 16
MAX_WAITING = 8


class QueueFull(Exception):
    """More than MAX_WAITING pages waiting for step 1 (HTTP 429)."""


class Unavailable(Exception):
    """The worker failed, could not start, or the front end is closing (HTTP 503)."""


class Refused(Exception):
    """The worker ran and refused this page with an `{error, page: true}` reply (HTTP 422): retrying the page won't
    help. Any other `{error}` reply is the worker's own failure (Unavailable, 503) and ends it."""


@dataclass
class Entry:
    done: threading.Event = field(default_factory=threading.Event)
    patches: list | None = None  # [{region_id, x, y, w, h, png: bytes}] once done
    failed: bool = False
    expires: float | None = None  # set when done; a pending page never expires by time
    fetched: bool = False  # its patches were served at least once


class PageStore:
    """Finished pages' patches for RETENTION_S, at most CAPACITY pages (oldest dropped, finished or not)."""

    def __init__(self, clock=time.monotonic, retention_s: float = RETENTION_S, capacity: int = CAPACITY):
        self.clock, self.retention_s, self.capacity = clock, retention_s, capacity
        self._entries: OrderedDict[str, Entry] = OrderedDict()
        self._lock = threading.Lock()

    def _expire(self):
        now = self.clock()
        for page_id in [key for key, entry in self._entries.items()
                        if entry.expires is not None and entry.expires <= now]:
            del self._entries[page_id]

    def add(self, page_id: str) -> Entry:
        with self._lock:
            self._expire()
            entry = self._entries[page_id] = Entry()
            while len(self._entries) > self.capacity:
                _, dropped = self._entries.popitem(last=False)
                self._end(dropped, failed=True)
            return entry

    def get(self, page_id: str) -> Entry | None:
        with self._lock:
            self._expire()
            return self._entries.get(page_id)

    def unfetched(self) -> int:
        """Pages whose finished patches nobody has fetched yet: a stopping front end waits a little for them."""
        with self._lock:
            return sum(1 for entry in self._entries.values()
                       if entry.done.is_set() and not entry.failed and entry.patches and not entry.fetched)

    def finish(self, page_id: str, patches: list) -> None:
        with self._lock:
            entry = self._entries.get(page_id)
            if entry is not None:  # Dropped or failed meanwhile: nobody can ask for it.
                entry.patches = patches
                entry.expires = self.clock() + self.retention_s
                entry.done.set()

    def fail(self, page_id: str) -> None:
        """Forget a page whose cleanup was lost; step 2 then answers 404 and uchiyomi keeps it without patches."""
        with self._lock:
            entry = self._entries.pop(page_id, None)
        if entry is not None:
            self._end(entry, failed=True)

    @staticmethod
    def _end(entry, failed):
        entry.failed = failed
        entry.done.set()  # Wakes anyone waiting for its patches.


@dataclass
class _Read:
    lang: str
    body: bytes
    future: Future


class Dispatcher:
    def __init__(self, lifecycle: Lifecycle, store: PageStore, max_waiting: int = MAX_WAITING):
        self.lifecycle, self.store, self.max_waiting = lifecycle, store, max_waiting
        self._cond = threading.Condition()
        self._reads: deque[_Read] = deque()
        self._cleans: deque[tuple[str, bool]] = deque()  # (page_id, needs cleaning)
        self._unloads: list[threading.Event] = []
        self._waiting = 0  # pages reserved, queued or running for step 1
        self._closing = False  # no new work; queued and in-flight cleans still run
        self._closed = False  # nothing more runs
        self._thread = None
        self.pages_served = 0
        # sha256 of the last read (language and image) the worker failed at the read stage, if the very last read
        # did. Only the dispatcher thread touches it.
        self._last_failed: bytes | None = None

    @property
    def waiting(self) -> int:
        with self._cond:
            return self._waiting

    @property
    def unloads_waiting(self) -> int:
        with self._cond:
            return len(self._unloads)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="vhelper-dispatcher", daemon=True)
        self._thread.start()

    def close(self, drain_s: float = DRAIN_S) -> None:
        """Stop taking work and refuse the reads still queued; give queued and in-flight cleans up to `drain_s` to
        finish; then fail what is left and end the worker."""
        with self._cond:
            self._closing = True
            reads, self._reads = list(self._reads), deque()
            unloads, self._unloads = self._unloads, []
            self._cond.notify_all()
        for job in reads:
            self._release()
            job.future.set_exception(Unavailable("closing"))
        for event in unloads:
            event.set()
        if self._thread is not None:
            self._thread.join(drain_s)  # The thread ends by itself once no clean is left.
        with self._cond:
            self._closed = True
            dropped, self._cleans = [page_id for page_id, _ in self._cleans], deque()
            self._cond.notify_all()
        for page_id in dropped:
            self.store.fail(page_id)  # Step 2 answers 404 at once rather than waiting.
        # Ending the worker first breaks an op in flight, so the dispatcher thread can finish.
        self.lifecycle.close()
        if self._thread is not None:
            self._thread.join(30)
        self.lifecycle.stop()

    @contextmanager
    def reserve(self):
        """Hold a step-1 slot while a request body is read and checked; QueueFull when none is free."""
        with self._cond:
            if self._closing:
                raise Unavailable("closing")
            if self._waiting >= self.max_waiting:
                raise QueueFull()
            self._waiting += 1
        ticket = {"submitted": False}
        try:
            yield ticket
        finally:
            if not ticket["submitted"]:
                self._release()

    def _release(self):
        with self._cond:
            self._waiting -= 1

    def submit(self, ticket, lang: str, body: bytes) -> Future:
        future = Future()
        with self._cond:
            if self._closing:
                raise Unavailable("closing")
            ticket["submitted"] = True
            self._reads.append(_Read(lang, body, future))
            self._cond.notify_all()
        return future

    def read(self, lang: str, body: bytes) -> dict:
        """Step 1 for an already checked page: {page_id, width, height, regions}."""
        with self.reserve() as ticket:
            future = self.submit(ticket, lang, body)
        return future.result()

    def unload(self, timeout: float | None = None) -> bool:
        """End the worker once no page is in step 1 or 2; True when done."""
        event = threading.Event()
        with self._cond:
            if self._closing:
                return True
            self._unloads.append(event)
            self._cond.notify_all()
        return event.wait(timeout)

    def _next(self):
        with self._cond:
            while True:
                if self._closed:
                    return None
                if self._reads:
                    return "read", self._reads.popleft()
                if self._cleans:
                    return "clean", self._cleans.popleft()
                if self._closing:
                    return None  # Drained: close() ends the worker.
                if self._unloads:
                    unloads, self._unloads = self._unloads, []
                    return "unload", unloads
                self._cond.wait()

    def _run(self):
        while (job := self._next()) is not None:
            kind, item = job
            try:
                if kind == "read":
                    self._read(item)
                elif kind == "clean":
                    self._clean(*item)
                else:
                    self.lifecycle.unload()
                with self._cond:
                    cleans_left = bool(self._cleans)
                if not cleans_left:
                    self.lifecycle.restart_if_due()  # Between pages, never with step-2 work in the worker.
            except Exception as error:  # Never let one job end the thread every later page waits on.
                # The type only: a message could carry anything, and the page never goes to a log.
                log.error("dispatcher %s job failed: %s", kind, type(error).__name__)
                self._fail(kind, item)
            finally:
                if kind == "unload":
                    for event in item:
                        event.set()

    def _fail(self, kind, item):
        """After an unexpected exception: fail the job's page (503 for a read, 404 at step 2 for a clean) and free
        its slot."""
        if kind == "read" and not item.future.done():  # Done means its slot was already released.
            self._release()
            item.future.set_exception(Unavailable("unexpected error"))
        elif kind == "clean":
            entry = self.store.get(item[0])
            if entry is not None and not entry.done.is_set():  # Patches already stored stay served.
                self.store.fail(item[0])

    def _read(self, job: _Read):
        page_id = secrets.token_urlsafe(16)
        request = hashlib.sha256(job.lang.encode() + b"\0" + job.body).digest()
        # Taken and cleared: only a failure at the read stage remembers a request again, so any other outcome (a
        # success, a page refusal, a load failure) breaks the run (review M1).
        previous, self._last_failed = self._last_failed, None
        try:
            self._load()
            result = self._read_page(job, page_id, request, previous)
        except (Unavailable, Refused) as error:
            self._release()
            job.future.set_exception(error)
            return
        regions = result["regions"]
        self.store.add(page_id)
        cleanable = any(region.get("cls") == "caption" for region in regions if isinstance(region, dict))
        if not cleanable:
            self.store.finish(page_id, [])  # Nothing to clean: step 2 answers at once.
        with self._cond:
            self._cleans.append((page_id, cleanable))
            self.pages_served += 1
        self._release()
        job.future.set_result(result)
        self.lifecycle.after_page(read=True)

    def _load(self):
        """Make sure the worker's models are loaded before the page is handed over. Any failure here (no worker, a
        load error, a crash or timeout) is the helper's: 503, worker ended, never counted against the page."""
        try:
            reply, _ = self.lifecycle.call({"op": "load"}, start=True, retry_idle_exit=True)
        except WorkerFailed as error:
            raise Unavailable("worker failed") from error
        if reply.get("ok") is not True:
            self.lifecycle.stop()  # A broken worker: the next page starts a fresh one.
            raise Unavailable("models did not load")

    def _read_page(self, job, page_id, request, previous):
        """The read itself, on a worker whose models are ready. A failure that isn't plainly the page's (an error
        reply without `page`, a crash, a timeout) is 503 the first time and 422 when the same request fails this
        way again straight after (it may be the page: an image that runs the worker out of memory)."""
        try:
            try:
                reply, data = self.lifecycle.call({"op": "read", "page_id": page_id, "lang": job.lang}, job.body)
            except WorkerFailed as error:
                self._count_failure(request, previous, error)
            if "error" in reply:
                if reply.get("page") is True:
                    raise Refused("worker refused the page")
                self._count_failure(request, previous, None)
            regions = json.loads(data)
            if not isinstance(regions, list):
                raise Unavailable("worker reply malformed")
            return dict(page_id=page_id, width=reply["width"], height=reply["height"], regions=regions)
        except (KeyError, TypeError, ValueError) as error:
            raise Unavailable("worker reply malformed") from error

    def _count_failure(self, request, previous, cause):
        self.lifecycle.stop()  # A broken worker: the next page starts a fresh one, as after a crash.
        if self.lifecycle.closing:  # A Stop broke the read: not the page's fault, so neither counted nor kept.
            raise Unavailable("closing") from cause
        if previous == request:  # Twice in a row: the page, so stop it being retried (and forget it).
            raise Refused("worker failed the page twice") from cause
        self._last_failed = request
        raise Unavailable("worker failed") from cause

    def _clean(self, page_id: str, cleanable: bool):
        if cleanable and self.store.get(page_id) is not None:
            try:
                reply, data = self.lifecycle.call({"op": "clean", "page_id": page_id})
                self.store.finish(page_id, _patches(reply, data))
            except (WorkerFailed, KeyError, TypeError, ValueError):
                self.store.fail(page_id)
        if self.lifecycle.state() == "started":
            try:
                self.lifecycle.call({"op": "drop", "page_id": page_id})
            except WorkerFailed:
                pass
            self.lifecycle.after_page(read=False)


def _patches(reply: dict, data: bytes) -> list:
    if "error" in reply:
        raise ValueError("worker could not clean the page")
    patches, offset = [], 0
    for item in reply["patches"]:
        size = item["size"]
        if type(size) is not int or size < 0 or offset + size > len(data):
            raise ValueError("patch sizes do not match the body")
        patches.append(dict(region_id=item["region_id"], x=item["x"], y=item["y"], w=item["w"], h=item["h"],
                            png=data[offset:offset + size]))
        offset += size
    if offset != len(data):
        raise ValueError("patch sizes do not match the body")
    return patches
