"""Page bookkeeping between a page's two steps, and the one thread that talks to the model worker. No Torch.

The dispatcher runs every worker op on its own thread, one at a time, in this order: a waiting step 1 (`read`)
before any step 2 (`clean`), since readings gate translation; an `unload` only once neither is left. Between jobs,
when no page has step-2 work left in the worker, a restart that fell due (restart cap, memory guard) ends it.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import secrets
import threading
import time

from .lifecycle import Lifecycle, WorkerFailed

RETENTION_S = 600.0
CAPACITY = 16
MAX_WAITING = 8


class QueueFull(Exception):
    """More than MAX_WAITING pages waiting for step 1 (HTTP 429)."""


class Unavailable(Exception):
    """The worker failed, could not start, or the front end is closing (HTTP 503)."""


@dataclass
class Entry:
    done: threading.Event = field(default_factory=threading.Event)
    patches: list | None = None  # [{region_id, x, y, w, h, png: bytes}] once done
    failed: bool = False
    expires: float | None = None  # set when done; a pending page never expires by time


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
        self._closed = False
        self._thread = None
        self.pages_served = 0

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

    def close(self) -> None:
        """Stop taking work, fail what is queued, end the worker."""
        with self._cond:
            self._closed = True
            reads, self._reads = list(self._reads), deque()
            self._cleans.clear()
            unloads, self._unloads = self._unloads, []
            self._cond.notify_all()
        for job in reads:
            job.future.set_exception(Unavailable("closing"))
        for event in unloads:
            event.set()
        # Ending the worker first breaks an op in flight, so the dispatcher thread can finish.
        self.lifecycle.close()
        if self._thread is not None:
            self._thread.join(30)
        self.lifecycle.stop()

    @contextmanager
    def reserve(self):
        """Hold a step-1 slot while a request body is read and checked; QueueFull when none is free."""
        with self._cond:
            if self._closed:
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
            if self._closed:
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
            if self._closed:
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
                if self._unloads:
                    unloads, self._unloads = self._unloads, []
                    return "unload", unloads
                self._cond.wait()

    def _run(self):
        while (job := self._next()) is not None:
            kind, item = job
            if kind == "read":
                self._read(item)
            elif kind == "clean":
                self._clean(*item)
            else:
                self.lifecycle.unload()
                for event in item:
                    event.set()
            with self._cond:
                cleans_left = bool(self._cleans)
            if not cleans_left:
                self.lifecycle.restart_if_due()  # Between pages, never with step-2 work in the worker.

    def _read(self, job: _Read):
        page_id = secrets.token_urlsafe(16)
        try:
            try:
                reply, data = self.lifecycle.call({"op": "read", "page_id": page_id, "lang": job.lang}, job.body,
                                                  start=True, retry_idle_exit=True)
                if "error" in reply:
                    raise Unavailable("worker refused the page")
                regions = json.loads(data)
                if not isinstance(regions, list):
                    raise Unavailable("worker reply malformed")
                result = dict(page_id=page_id, width=reply["width"], height=reply["height"], regions=regions)
            except WorkerFailed as error:
                raise Unavailable("worker failed") from error
            except (KeyError, TypeError, ValueError) as error:
                raise Unavailable("worker reply malformed") from error
        except Unavailable as error:
            self._release()
            job.future.set_exception(error)
            return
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
