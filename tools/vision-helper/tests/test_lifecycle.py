"""Model-worker lifecycle and the page dispatcher, with fake workers on real Unix sockets."""

import sys
import threading
import time

import pytest

from fakes import (Launcher, Script, bubble_page, config, make_root, remove_root, wait_until)
from vhelper.lifecycle import Lifecycle, WorkerFailed
from vhelper.pages import Dispatcher, PageStore, QueueFull, Refused, Unavailable


@pytest.fixture
def root():
    path = make_root()
    yield path
    remove_root(path)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def build(root, script=None, **overrides):
    script = script or Script()
    launcher = Launcher(script)
    cfg = config(root, **overrides)
    lifecycle = Lifecycle(cfg, launcher, connect_timeout=5, op_timeout=10)
    store = PageStore(clock=Clock())
    dispatcher = Dispatcher(lifecycle, store)
    dispatcher.start()
    return script, launcher, lifecycle, store, dispatcher


@pytest.fixture
def parts(root, request):
    built = []

    def make(**overrides):
        built.append(build(root, **overrides))
        return built[-1]
    yield make
    for _, _, lifecycle, _, dispatcher in built:
        dispatcher.close()
        lifecycle.stop()


def ops(script, op=None):
    return [item for item in script.ops if op is None or item[1] == op]


def test_launch_argv_and_env(root, parts):
    script, launcher, lifecycle, _, _ = parts()
    assert lifecycle.state() == "idle" and launcher.calls == []
    lifecycle.ensure_worker()
    ((argv, env),) = launcher.calls
    assert argv == [sys.executable, "-m", "vhelper.worker", "--socket", str(root / "run" / "worker.sock"),
                    "--idle-s", "30.0"]
    assert env["VISION_BENCH_ROOT"] == str(root) and env["HF_HUB_OFFLINE"] == "1"
    assert "VISION_KEY" not in env
    assert lifecycle.state() == "started" and lifecycle.loaded_at is not None
    assert (root / "run").stat().st_mode & 0o777 == 0o700
    lifecycle.ensure_worker()
    assert len(launcher.calls) == 1


def test_two_steps(parts):
    script, launcher, _, store, dispatcher = parts()
    page = dispatcher.read("ja", b"image")
    assert (page["width"], page["height"]) == (300, 200)
    assert [r["id"] for r in page["regions"]] == ["r0", "r1"]
    entry = store.get(page["page_id"])
    assert entry.done.wait(5)
    assert entry.patches == [{"region_id": "r1", "x": 150, "y": 10, "w": 50, "h": 90,
                              "png": b"\x89PNG-fake-patch-bytes"}]
    assert wait_until(lambda: ops(script, "drop"))
    assert [op for _, op, _ in ops(script) if op != "stats"] == ["load", "read", "clean", "drop"]
    assert len(launcher.calls) == 1 and dispatcher.pages_served == 1


def test_empty_page(parts):
    script, _, _, store, dispatcher = parts()
    script.regions = list
    page = dispatcher.read("ja", b"image")
    assert page["regions"] == []
    entry = store.get(page["page_id"])
    assert entry.done.is_set() and entry.patches == []  # Ready at once.
    assert wait_until(lambda: ops(script, "drop"))
    assert ops(script, "clean") == []


def test_page_without_captions_not_cleaned(parts):
    script, _, _, store, dispatcher = parts()
    script.regions = bubble_page
    page = dispatcher.read("ja", b"image")
    assert store.get(page["page_id"]).patches == []
    assert ops(script, "clean") == []


def test_ordering(parts):
    script, _, _, _, dispatcher = parts()
    gate = script.gate("read")
    results = {}
    first = threading.Thread(target=lambda: results.setdefault("a", dispatcher.read("ja", b"a")))
    first.start()
    assert script.arrived["read"].wait(5)
    second = threading.Thread(target=lambda: results.setdefault("b", dispatcher.read("ja", b"b")))
    second.start()
    assert wait_until(lambda: dispatcher.waiting == 2)
    gate.set()
    first.join(5), second.join(5)
    a, b = results["a"]["page_id"], results["b"]["page_id"]
    assert wait_until(lambda: len(ops(script, "clean")) == 2)
    sequence = [(op, page) for _, op, page in ops(script) if op in ("read", "clean")]
    # B's step 1 reaches the worker before A's step 2.
    assert sequence == [("read", a), ("read", b), ("clean", a), ("clean", b)]


def test_queue_full(parts):
    script, _, _, _, dispatcher = parts()
    gate = script.gate("read")
    results, threads = [], []
    for _ in range(8):
        thread = threading.Thread(target=lambda: results.append(dispatcher.read("ja", b"x")))
        thread.start()
        threads.append(thread)
    assert wait_until(lambda: dispatcher.waiting == 8)
    with pytest.raises(QueueFull):
        dispatcher.read("ja", b"x")
    gate.set()
    for thread in threads:
        thread.join(5)
    assert len(results) == 8
    assert dispatcher.waiting == 0
    dispatcher.read("ja", b"x")  # Room again.


def test_reservation_released_on_failure(parts):
    _, _, _, _, dispatcher = parts()
    with pytest.raises(RuntimeError):
        with dispatcher.reserve():
            assert dispatcher.waiting == 1
            raise RuntimeError("bad image")
    assert dispatcher.waiting == 0


def test_restart_cap(parts):
    script, launcher, _, store, dispatcher = parts(restart_after_pages=2)
    first = dispatcher.read("ja", b"1")
    assert store.get(first["page_id"]).done.wait(5)
    gate = script.gate("clean")
    second = dispatcher.read("ja", b"2")  # Cap reached, but its step 2 is pending: no restart yet.
    assert script.arrived["clean"].wait(5)
    worker = launcher.processes[0]
    assert worker.poll() is None
    gate.set()
    assert store.get(second["page_id"]).done.wait(5)
    assert store.get(second["page_id"]).patches  # Delivered by the first worker.
    assert wait_until(lambda: worker.poll() is not None)
    assert worker.terminated
    assert all(number == 1 for number, _, _ in ops(script))
    third = dispatcher.read("ja", b"3")
    assert store.get(third["page_id"]).done.wait(5)
    assert len(launcher.calls) == 2 and ops(script, "read")[-1][0] == 2
    assert first["page_id"] != second["page_id"] != third["page_id"]


def test_memory_guard(parts):
    script, launcher, _, store, dispatcher = parts(max_gb=10.0)
    script.footprint_gb = 10.5
    page = dispatcher.read("ja", b"1")
    assert store.get(page["page_id"]).done.wait(5)
    assert store.get(page["page_id"]).patches  # The current page finishes first.
    assert wait_until(lambda: launcher.processes[0].poll() is not None)
    script.footprint_gb = 1.0
    dispatcher.read("ja", b"2")
    assert len(launcher.calls) == 2


def test_memory_unknown_is_not_over(parts):
    script, launcher, lifecycle, store, dispatcher = parts(max_gb=10.0)
    script.footprint_gb = None
    for number in range(3):
        page = dispatcher.read("ja", str(number).encode())
        assert store.get(page["page_id"]).done.wait(5)
    assert wait_until(lambda: len(ops(script, "drop")) == 3)
    assert len(launcher.calls) == 1 and lifecycle.state() == "started"
    assert lifecycle.footprint_gb is None


def test_unload_waits(parts):
    script, launcher, lifecycle, store, dispatcher = parts()
    gate = script.gate("clean")
    page = dispatcher.read("ja", b"1")
    assert script.arrived["clean"].wait(5)
    done = threading.Event()
    threading.Thread(target=lambda: (dispatcher.unload(), done.set()), daemon=True).start()
    assert not done.wait(0.3)
    assert lifecycle.state() == "started"
    gate.set()
    assert done.wait(5)
    assert store.get(page["page_id"]).patches  # Delivered.
    assert lifecycle.state() == "idle" and launcher.processes[0].terminated
    dispatcher.read("ja", b"2")  # A new page starts the worker again.
    assert len(launcher.calls) == 2


def test_double_unload_mid_clean(parts):
    script, launcher, lifecycle, store, dispatcher = parts()
    gate = script.gate("clean")
    page = dispatcher.read("ja", b"1")
    assert script.arrived["clean"].wait(5)
    finished = []
    threads = [threading.Thread(target=lambda: finished.append(dispatcher.unload())) for _ in range(2)]
    for thread in threads:
        thread.start()
    assert wait_until(lambda: dispatcher.unloads_waiting == 2)
    gate.set()
    for thread in threads:
        thread.join(5)
    assert finished == [True, True]
    entry = store.get(page["page_id"])
    assert entry.done.is_set() and entry.patches  # Review Focus 3: still delivered.
    assert lifecycle.state() == "idle" and len(launcher.calls) == 1


def test_unload_when_idle(parts):
    _, launcher, lifecycle, _, dispatcher = parts()
    assert dispatcher.unload() is True
    assert launcher.calls == [] and lifecycle.state() == "idle"


def test_worker_crash(parts):
    script, launcher, lifecycle, _, dispatcher = parts()
    script.crash_on = {"read"}
    with pytest.raises(Unavailable):
        dispatcher.read("ja", b"1")
    assert wait_until(lambda: lifecycle.state() == "idle")
    script.crash_on = set()
    page = dispatcher.read("ja", b"2")
    assert page["regions"] and len(launcher.calls) == 2


def test_worker_crash_mid_clean_drops_page(parts):
    script, launcher, _, store, dispatcher = parts()
    script.crash_on = {"clean"}
    page = dispatcher.read("ja", b"1")
    assert wait_until(lambda: store.get(page["page_id"]) is None)  # Step 2 then answers 404.
    script.crash_on = set()
    dispatcher.read("ja", b"2")
    assert len(launcher.calls) == 2


def test_worker_page_error_is_refused(parts):
    script, launcher, lifecycle, _, dispatcher = parts()
    original = script.handle

    def failing(number, header, body):
        if header.get("op") == "read":
            return {"error": "UnidentifiedImageError", "page": True}, b""
        return original(number, header, body)
    script.handle = failing
    with pytest.raises(Refused):  # The page, not the worker: 422, never retried as if the helper were down.
        dispatcher.read("ja", b"1")
    assert lifecycle.state() == "started" and len(launcher.calls) == 1  # A worker that answered is still usable.


def test_worker_runtime_error_is_unavailable_and_replaced(parts):
    """An error that isn't the page's (model load, MPS runtime): 503 so the page waits, and the worker is ended so
    the next page starts a fresh one, as after a crash."""
    script, launcher, lifecycle, _, dispatcher = parts()
    original = script.handle

    def failing(number, header, body):
        if header.get("op") == "read":
            return {"error": "RuntimeError"}, b""
        return original(number, header, body)
    script.handle = failing
    with pytest.raises(Unavailable):
        dispatcher.read("ja", b"1")
    assert lifecycle.state() == "idle" and dispatcher.waiting == 0
    script.handle = original
    assert dispatcher.read("ja", b"2")["regions"]
    assert len(launcher.calls) == 2


def fail_reads_of(script, bodies):
    """Make the worker answer `{error}` (not the page's) to a read of any of `bodies`; other reads succeed."""
    original = script.handle

    def failing(number, header, body):
        if header.get("op") == "read" and body in bodies:
            return {"error": "RuntimeError"}, b""
        return original(number, header, body)
    script.handle = failing


def test_same_page_failing_twice_is_refused(parts):
    """A page that fails in the worker every time would be retried forever, reloading the models each time: the
    second failure in a row of the same request is answered 422, and then forgotten."""
    script, launcher, lifecycle, _, dispatcher = parts()
    fail_reads_of(script, {b"bad"})
    with pytest.raises(Unavailable):  # First failure: maybe the helper's, so the page waits (503).
        dispatcher.read("ja", b"bad")
    assert lifecycle.state() == "idle"  # The worker was replaced.
    with pytest.raises(Refused):  # The same page again: the page's fault after all (422).
        dispatcher.read("ja", b"bad")
    with pytest.raises(Unavailable):  # Forgotten once refused: a third try counts as a first failure again.
        dispatcher.read("ja", b"bad")
    assert dispatcher.waiting == 0


def test_different_failing_pages_both_wait(parts):
    """Two different pages failing in a row is a broken helper, not a bad page: both 503."""
    script, _, _, _, dispatcher = parts()
    fail_reads_of(script, {b"one", b"two"})
    for body in (b"one", b"two", b"one"):
        with pytest.raises(Unavailable):
            dispatcher.read("ja", body)


def test_same_bytes_in_another_language_is_another_request(parts):
    """The hash covers the language as well as the image, so a page read in another language never matches."""
    script, _, _, _, dispatcher = parts()
    fail_reads_of(script, {b"bad"})
    with pytest.raises(Unavailable):
        dispatcher.read("ja", b"bad")
    with pytest.raises(Unavailable):
        dispatcher.read("ko", b"bad")


def test_a_success_between_failures_resets(parts):
    """Any page read successfully clears the remembered failure: the same page failing again is 503 once more."""
    script, _, _, _, dispatcher = parts()
    fail_reads_of(script, {b"bad"})
    with pytest.raises(Unavailable):
        dispatcher.read("ja", b"bad")
    assert dispatcher.read("ja", b"good")["regions"]
    with pytest.raises(Unavailable):
        dispatcher.read("ja", b"bad")
    with pytest.raises(Refused):
        dispatcher.read("ja", b"bad")


def steer_reads(script, crash=(), error=(), refuse=()):
    """Per request body at `read`: crash the worker, answer `{error}` (not the page's), or refuse it (`page: true`).
    Other reads succeed."""
    original = script.handle

    def steered(number, header, body):
        if header.get("op") == "read":
            if body in crash:
                raise ConnectionAbortedError("fake crash")
            if body in error:
                return {"error": "RuntimeError"}, b""
            if body in refuse:
                return {"error": "ValueError", "page": True}, b""
        return original(number, header, body)
    script.handle = steered


@pytest.mark.parametrize("broken", ["error", "crash"])
def test_broken_helper_never_refuses(parts, broken):
    """Review I1: models that won't load fail every page. Each page is retried first, so p1, p1, p2, p2 must all
    wait (503): a load failure is the helper's, never the page's, and no page is handed over."""
    script, launcher, lifecycle, _, dispatcher = parts()
    if broken == "error":
        script.load_error = "RuntimeError"
    else:
        script.crash_on = {"load"}
    for body in (b"p1", b"p1", b"p2", b"p2"):
        with pytest.raises(Unavailable):
            dispatcher.read("ja", body)
        assert wait_until(lambda: lifecycle.state() == "idle")  # Ended: the next page starts a fresh one.
    assert ops(script, "read") == [] and len(launcher.calls) == 4
    assert dispatcher.waiting == 0


def test_page_crashing_the_worker_twice_is_refused(parts):
    """Owner decision: a page that crashes the worker outright once the models are ready (out of memory on a huge
    image) counts against it too: 503, then 422 for the same request, so it isn't retried forever."""
    script, _, lifecycle, _, dispatcher = parts()
    script.crash_on = {"read"}
    with pytest.raises(Unavailable):
        dispatcher.read("ja", b"huge")
    assert wait_until(lambda: lifecycle.state() == "idle")
    with pytest.raises(Refused):
        dispatcher.read("ja", b"huge")
    assert dispatcher.waiting == 0


def test_in_a_row_means_consecutive(parts):
    """Review M1: A fails at read, B crashes at read, A fails at read: B came between, so all three wait (503)."""
    script, _, _, _, dispatcher = parts()
    steer_reads(script, crash={b"B"}, error={b"A"})
    for body in (b"A", b"B", b"A"):
        with pytest.raises(Unavailable):
            dispatcher.read("ja", body)


@pytest.mark.parametrize("between", ["success", "page refusal", "load error", "load crash", "launch failure"])
def test_any_other_outcome_resets(root, between):
    """Review M1: anything between two read failures of the same request (a success, a page refusal, a load that
    fails, a worker that can't be started) clears the remembered request, so the second failure is 503 again."""
    script = Script()
    launcher = Launcher(script)
    refuse_launch = []

    def launch(argv, env):
        if refuse_launch:
            raise OSError("cannot start")
        return launcher(argv, env)
    lifecycle = Lifecycle(config(root), launch, connect_timeout=5, op_timeout=10)
    dispatcher = Dispatcher(lifecycle, PageStore(clock=Clock()))
    dispatcher.start()
    try:
        steer_reads(script, error={b"bad"}, refuse={b"refused"})
        with pytest.raises(Unavailable):
            dispatcher.read("ja", b"bad")
        if between == "success":
            assert dispatcher.read("ja", b"good")["regions"]
        elif between == "page refusal":
            with pytest.raises(Refused):
                dispatcher.read("ja", b"refused")
        else:
            if between == "load error":
                script.load_error = "RuntimeError"
            elif between == "load crash":
                script.crash_on = {"load"}
            else:
                refuse_launch.append(True)
            with pytest.raises(Unavailable):  # The same request, failing before it is handed over.
                dispatcher.read("ja", b"bad")
            script.load_error, script.crash_on = None, set()
            refuse_launch.clear()
        with pytest.raises(Unavailable):
            dispatcher.read("ja", b"bad")
        with pytest.raises(Refused):  # Now twice in a row at read.
            dispatcher.read("ja", b"bad")
    finally:
        dispatcher.close()


def test_launch_failure_never_counts(root):
    """A worker that can't be started is the helper's fault: the same page meeting it again and again stays 503."""
    def launch(argv, env):
        raise OSError("cannot start")
    lifecycle = Lifecycle(config(root), launch, connect_timeout=1, op_timeout=1)
    dispatcher = Dispatcher(lifecycle, PageStore())
    dispatcher.start()
    try:
        for _ in range(3):
            with pytest.raises(Unavailable):
                dispatcher.read("ja", b"1")
    finally:
        dispatcher.close()


def test_models_loaded_before_the_page_is_handed_over(parts):
    """Every read is preceded by a `load` on the same worker."""
    script, _, _, _, dispatcher = parts()
    dispatcher.read("ja", b"1")
    dispatcher.read("ja", b"2")
    assert [op for _, op, _ in script.ops if op in ("load", "read")] == ["load", "read", "load", "read"]


def test_idle_exit_noticed(parts):
    script, launcher, lifecycle, store, dispatcher = parts(idle_s=0.3)
    page = dispatcher.read("ja", b"1")
    assert store.get(page["page_id"]).done.wait(5)
    assert lifecycle.state() == "started"
    assert wait_until(lambda: lifecycle.state() == "idle")  # The worker exited on its own timer.
    assert launcher.processes[0].returncode == 0
    page = dispatcher.read("ja", b"2")  # No error: a fresh worker.
    assert page["regions"] and len(launcher.calls) == 2


def test_launch_failure_is_unavailable(root):
    def launch(argv, env):
        raise OSError("cannot start")
    lifecycle = Lifecycle(config(root), launch, connect_timeout=1, op_timeout=1)
    dispatcher = Dispatcher(lifecycle, PageStore())
    dispatcher.start()
    try:
        with pytest.raises(Unavailable):
            dispatcher.read("ja", b"1")
        assert lifecycle.state() == "idle"
    finally:
        dispatcher.close()


def test_worker_that_never_listens(root):
    class Silent:
        returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        kill = terminate

        def wait(self, timeout=None):
            return self.returncode
    process = Silent()
    lifecycle = Lifecycle(config(root), lambda argv, env: process, connect_timeout=0.3, op_timeout=1)
    with pytest.raises(WorkerFailed):
        lifecycle.ensure_worker()
    assert process.returncode == -15 and lifecycle.state() == "idle"


# The page store on its own.

def test_store_retention():
    clock = Clock()
    store = PageStore(clock=clock)
    store.add("a")
    store.finish("a", [])
    clock.now += 599
    assert store.get("a") is not None
    clock.now += 2
    assert store.get("a") is None


def test_store_pending_never_expires_by_time():
    clock = Clock()
    store = PageStore(clock=clock)
    store.add("a")
    clock.now += 10_000
    assert store.get("a") is not None


def test_store_capacity_drops_oldest():
    store = PageStore(clock=Clock())
    for number in range(17):
        store.add(f"p{number}")
    assert store.get("p0") is None
    assert all(store.get(f"p{number}") is not None for number in range(1, 17))


def test_store_finish_after_drop_is_ignored():
    store = PageStore(clock=Clock())
    store.add("a")
    store.fail("a")
    store.finish("a", [])
    assert store.get("a") is None


def test_idle_exit_race_retried_once(parts):
    script, launcher, _, _, dispatcher = parts()
    dispatcher.read("ja", b"1")
    # The worker's timer fires just as the next page's first op (`load`) arrives: it exits with status 0.
    script.exit_once = {"load"}
    page = dispatcher.read("ja", b"2")
    assert page["regions"] and len(launcher.calls) == 2
    assert launcher.processes[0].returncode == 0


def test_crash_on_fresh_worker_not_retried(parts):
    script, launcher, _, _, dispatcher = parts()
    script.exit_once = {"load"}  # Even a clean exit is not retried on a worker started for this very op.
    with pytest.raises(Unavailable):
        dispatcher.read("ja", b"1")
    assert len(launcher.calls) == 1


def test_unload_waits_for_queued_clean(parts):
    script, launcher, lifecycle, store, dispatcher = parts()
    gate = script.gate("read")
    result = {}
    reader = threading.Thread(target=lambda: result.setdefault("page", dispatcher.read("ja", b"1")))
    reader.start()
    assert script.arrived["read"].wait(5)
    unloaded = threading.Event()
    threading.Thread(target=lambda: (dispatcher.unload(), unloaded.set()), daemon=True).start()
    assert wait_until(lambda: dispatcher.unloads_waiting == 1)
    gate.set()  # The page's step 2 is queued only now, after the unload: it still goes first.
    reader.join(5)
    assert unloaded.wait(5)
    entry = store.get(result["page"]["page_id"])
    assert entry is not None and entry.done.is_set() and entry.patches
    assert [op for _, op, _ in ops(script) if op in ("read", "clean")] == ["read", "clean"]
    assert lifecycle.state() == "idle" and len(launcher.calls) == 1


def test_unexpected_error_fails_only_that_job(parts, monkeypatch, caplog):
    """M2: an exception nobody expected (here PermissionError from preparing the run folder) fails that job with
    Unavailable and frees its slot; the dispatcher thread lives on and the next page is read. The log names the
    exception type, never its message or the page."""
    import vhelper.lifecycle as lifecycle_module
    real, raised = lifecycle_module.ensure_run, []

    def flaky(path):
        if not raised:
            raised.append(True)
            raise PermissionError("SECRET-DETAIL")
        return real(path)
    monkeypatch.setattr(lifecycle_module, "ensure_run", flaky)
    _, _, _, _, dispatcher = parts()
    with dispatcher.reserve() as ticket:
        first = dispatcher.submit(ticket, "ja", b"1")
    with pytest.raises(Unavailable):
        first.result(timeout=5)
    assert dispatcher.waiting == 0
    with dispatcher.reserve() as ticket:
        second = dispatcher.submit(ticket, "ja", b"1")
    assert second.result(timeout=5)["width"] == 300
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "PermissionError" in text and "SECRET-DETAIL" not in text


def test_close_finishes_cleans_and_refuses_queued_reads(parts):
    """M1: on close, a clean in flight finishes (its patches are kept) and a read still queued is refused."""
    script, _, lifecycle, store, dispatcher = parts()
    gate = script.gate("clean")
    page = dispatcher.read("ja", b"1")
    assert script.arrived["clean"].wait(5)
    with dispatcher.reserve() as ticket:
        queued = dispatcher.submit(ticket, "ja", b"2")
    closer = threading.Thread(target=dispatcher.close)
    closer.start()
    with pytest.raises(Unavailable):
        queued.result(timeout=5)
    gate.set()
    closer.join(10)
    assert not closer.is_alive()
    entry = store.get(page["page_id"])
    assert entry is not None and entry.done.is_set() and not entry.failed and len(entry.patches) == 1
    assert lifecycle.state() == "idle"


def test_close_gives_up_on_cleans_after_the_limit(parts):
    script, _, lifecycle, store, dispatcher = parts()
    gate = script.gate("clean")
    page = dispatcher.read("ja", b"1")
    assert script.arrived["clean"].wait(5)
    started = time.monotonic()
    closer = threading.Thread(target=dispatcher.close, kwargs={"drain_s": 0.3})
    closer.start()
    # The fake worker sits in its gate until released; a real one dies on the SIGTERM close sends.
    assert wait_until(lambda: dispatcher._closed)
    gate.set()
    closer.join(10)
    assert not closer.is_alive() and time.monotonic() - started < 5
    assert store.get(page["page_id"]) is None  # Failed: step 2 answers 404 rather than waiting.
    assert lifecycle.state() == "idle"


def test_stop_breaking_a_retry_never_counts_against_the_page(parts):
    """Fix 5.1: page P fails once at read (503); its retry's read is broken by close. That failure is the Stop's,
    not the page's: 503 again, never 422."""
    script, launcher, lifecycle, _, dispatcher = parts()
    original = script.handle
    fail_reads_of(script, {b"P"})
    with pytest.raises(Unavailable):
        dispatcher.read("ja", b"P")
    script.handle = original
    gate = script.gate("read")
    with dispatcher.reserve() as ticket:
        retry = dispatcher.submit(ticket, "ja", b"P")
    assert script.arrived["read"].wait(5)
    closer = threading.Thread(target=dispatcher.close, kwargs={"drain_s": 0.3})
    closer.start()
    # close() shuts the socket down before it terminates the worker, so the read is already broken here.
    assert wait_until(lambda: launcher.processes[-1].terminated)
    gate.set()
    with pytest.raises(Unavailable):
        retry.result(timeout=10)
    closer.join(10)
    assert not closer.is_alive() and dispatcher.waiting == 0


def test_close_during_a_launch_stops_the_new_worker(root):
    """Fix 5.2: close() racing a launch (here: called from inside it) leaves no worker running, and the op fails
    at once rather than waiting out op_timeout."""
    script = Script()
    launcher = Launcher(script)
    lifecycle = None

    def launch(argv, env):
        lifecycle.close()
        return launcher(argv, env)
    lifecycle = Lifecycle(config(root), launch, connect_timeout=5, op_timeout=30)
    started = time.monotonic()
    try:
        with pytest.raises(WorkerFailed):
            lifecycle.call({"op": "load"}, start=True)
        assert time.monotonic() - started < 5
        assert launcher.processes[0].terminated and lifecycle.state() == "idle"
    finally:
        lifecycle.stop()
