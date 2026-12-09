"""Model worker with fake models: no Torch, no weights, no files, no processes."""

import builtins
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from PIL import Image
import pytest

from vbench.layout import CLASSES, SIDE
from vhelper import frames, worker
from vhelper.frames import recv_frame, send_frame

W = H = 400
WHITE = 255


def rect(x0, y0, x1, y1):
    mask = np.zeros((H, W), bool)
    mask[y0:y1, x0:x1] = True
    return mask


def ellipse(cx, cy, rx, ry):
    y, x = np.mgrid[:H, :W]
    return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1


def layout_output(items):
    """Raw RF-DETR-shaped outputs that vbench.layout.postprocess turns back into `items` on a square page."""
    n = len(items)
    boxes = np.zeros((1, n, 4), np.float32)
    logits = np.full((1, n, 5), -20, np.float32)
    masks = np.full((1, n, H, W), -10, np.float32)
    for i, (cls, mask) in enumerate(items):
        y, x = np.nonzero(mask)
        x0, y0, x1, y1 = x.min(), y.min(), x.max() + 1, y.max() + 1
        boxes[0, i] = [(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H]
        logits[0, i, CLASSES.index(cls)] = 20
        masks[0, i][mask] = 10
    return boxes, logits, masks


class FakeReader:
    name = "fake"
    batch_size = 2

    def __init__(self, events):
        self.events, self.calls = events, []

    def load(self):
        self.events.append("reader.load")

    def read(self, images):
        self.calls.append(len(images))
        return [f"w{image.width}" for image in images]  # Each block's width stands in for its reading.


class FakeModels:
    def __init__(self, items, lama_fill=7):
        self.items, self.lama_fill = items, lama_fill
        self.events, self.emptied = [], 0
        self.reader_instance = FakeReader(self.events)

    def layout_runner(self):
        self.events.append("layout")

        def predict(tensor):
            assert tensor.shape == (1, 3, SIDE, SIDE)
            self.events.append("predict")
            return layout_output(self.items)
        return predict

    def reader(self):
        self.events.append("reader")
        self.reader_instance.load()
        return self.reader_instance

    def lama(self):
        self.events.append("lama")

        def clean(image, mask):
            self.events.append("lama.clean")
            return np.where(mask[..., None], np.uint8(self.lama_fill), image)
        return clean

    def empty_cache(self):
        self.emptied += 1


def png(page):
    buffer = io.BytesIO()
    Image.fromarray(page).save(buffer, format="PNG")
    return buffer.getvalue()


def blank():
    return np.full((H, W, 3), WHITE, np.uint8)


# A bubble with two tall blocks (right one 30 px wide, left 20), a caption on white, a caption inside a sound
# effect's mask (its ink is all sound effect, so nothing to clean) and the sound effect itself.
BUBBLE = ellipse(110, 110, 90, 100)
BLOCK_RIGHT = rect(120, 50, 150, 170)
BLOCK_LEFT = rect(80, 50, 100, 170)
CAPTION = rect(250, 40, 262, 140)
SFX = rect(230, 230, 390, 390)
HIDDEN = rect(300, 300, 316, 340)
ITEMS = [("bubble", BUBBLE), ("text", BLOCK_LEFT), ("text", BLOCK_RIGHT), ("text", CAPTION),
         ("onomatopoeia", SFX), ("text", HIDDEN)]


def lettered(background=None):
    page = blank() if background is None else background.copy()
    for mask in (BLOCK_RIGHT, BLOCK_LEFT, CAPTION, HIDDEN):
        page[mask] = 0
    return page


def call(w, header, body=b""):
    reply, data = w.handle(header, body)
    json.dumps(reply, allow_nan=False)
    return reply, data


def read(w, page_id, lang, body):
    """A read's reply header carries counts; its regions are JSON in the body (masks outgrow the header limit)."""
    reply, data = call(w, {"op": "read", "page_id": page_id, "lang": lang}, body)
    assert "error" not in reply, reply
    regions = json.loads(data)
    assert reply == {"width": W, "height": H, "count": len(regions)}
    return regions


def patches(reply, data):
    result, offset = [], 0
    for item in reply["patches"]:
        image = Image.open(io.BytesIO(data[offset:offset + item["size"]]))
        assert image.format == "PNG" and image.mode == "RGBA" and image.size == (item["w"], item["h"])
        result.append((item, np.array(image)))
        offset += item["size"]
    assert offset == len(data)
    return result


def test_read_then_clean():
    models = FakeModels(ITEMS)
    w = worker.Worker(models)
    regions = read(w, "p1", "ja", png(lettered()))
    by_cls = {}
    for region in regions:
        by_cls.setdefault(region["cls"], []).append(region)
    assert sorted(by_cls) == ["bubble", "caption", "sfx"]
    (bubble,) = by_cls["bubble"]
    assert bubble["text"] == "w30w20"  # blocks right to left, joined with '' for Japanese
    assert np.allclose(bubble["blocks"], [[120, 50, 150, 170], [80, 50, 100, 170]], atol=1e-3)
    assert sorted(r["text"] for r in by_cls["caption"]) == ["w12", "w16"]
    assert [r["text"] for r in by_cls["sfx"]] == [""]
    assert models.reader_instance.calls == [2, 2]  # four blocks, batch size 2; sound effects aren't read

    reply, data = call(w, {"op": "clean", "page_id": "p1"})
    caption = next(r for r in by_cls["caption"] if r["text"] == "w12")
    ((item, image),) = patches(reply, data)
    assert item["region_id"] == caption["id"]
    from vbench import rle
    ink = rle.decode(caption["ink"])
    y, x = np.nonzero(ink)
    assert (item["x"], item["y"], item["w"], item["h"]) == (x.min(), y.min(), x.max() + 1 - x.min(),
                                                            y.max() + 1 - y.min())
    window = ink[item["y"]:item["y"] + item["h"], item["x"]:item["x"] + item["w"]]
    assert np.array_equal(image[..., 3], np.where(window, 255, 0))
    assert (image[window][:, :3] == WHITE).all()  # flat tier: the lettering filled with the background
    assert "lama.clean" not in models.events


def test_lang_joins_with_spaces():
    w = worker.Worker(FakeModels(ITEMS))
    (bubble,) = [r for r in read(w, "p1", "en", png(lettered())) if r["cls"] == "bubble"]
    # Two tall blocks read in vertical order (reading_order decides by shape), joined with a space for English.
    assert bubble["text"] == "w30 w20"


def test_clean_uses_lama_on_textured_art():
    rng = np.random.default_rng(0)
    art = rng.integers(60, 200, (H, W, 3), dtype=np.uint8)
    models = FakeModels(ITEMS, lama_fill=7)
    w = worker.Worker(models)
    call(w, {"op": "read", "page_id": "p1", "lang": "ja"}, png(lettered(art)))
    reply, data = call(w, {"op": "clean", "page_id": "p1"})
    ((item, image),) = patches(reply, data)
    window = image[..., 3] == 255
    assert window.any() and (image[window][:, :3] == 7).all()
    assert "lama.clean" in models.events


def test_load_order_once():
    models = FakeModels(ITEMS)
    w = worker.Worker(models)
    assert models.events == []
    call(w, {"op": "read", "page_id": "p1", "lang": "ja"}, png(lettered()))
    assert models.events[:5] == ["layout", "reader", "reader.load", "lama", "predict"]
    call(w, {"op": "read", "page_id": "p2", "lang": "ja"}, png(lettered()))
    assert models.events.count("layout") == models.events.count("reader") == models.events.count("lama") == 1


def test_load_op():
    """`load` loads the models (in the read order) and touches no page."""
    models = FakeModels(ITEMS)
    w = worker.Worker(models)
    assert call(w, {"op": "load"}) == ({"ok": True}, b"")
    assert models.events == ["layout", "reader", "reader.load", "lama"]
    assert call(w, {"op": "stats"})[0]["held"] == 0


def test_load_failure_is_a_type_only_error():
    """Models that won't load: `{error}` without `page`, so the front end blames the helper, never the page."""
    assert call(worker.Worker(BrokenModels(ITEMS)), {"op": "load"}) == ({"error": "RuntimeError"}, b"")


def test_load_does_nothing_once_loaded():
    """A second request on the same worker doesn't reload: each model is loaded once across loads and reads."""
    models = FakeModels(ITEMS)
    w = worker.Worker(models)
    for page_id in ("p1", "p2"):
        assert call(w, {"op": "load"}) == ({"ok": True}, b"")
        read(w, page_id, "ja", png(lettered()))
    assert models.events.count("layout") == models.events.count("reader.load") == models.events.count("lama") == 1


def test_empty_page():
    w = worker.Worker(FakeModels([]))
    assert read(w, "p1", "ko", png(blank())) == []
    assert call(w, {"op": "clean", "page_id": "p1"}) == ({"patches": []}, b"")


def test_clean_unknown_page():
    w = worker.Worker(FakeModels(ITEMS))
    assert call(w, {"op": "clean", "page_id": "nope"}) == ({"error": "KeyError"}, b"")


def test_drop_and_stats(monkeypatch):
    monkeypatch.setattr(worker, "physical_footprint", lambda pid: 3 * 2**30)
    w = worker.Worker(FakeModels(ITEMS))
    call(w, {"op": "read", "page_id": "p1", "lang": "ja"}, png(lettered()))
    assert call(w, {"op": "stats"}) == ({"footprint_gb": 3.0, "pages": 1, "held": 1}, b"")
    assert call(w, {"op": "drop", "page_id": "p1"}) == ({}, b"")
    assert call(w, {"op": "clean", "page_id": "p1"}) == ({"error": "KeyError"}, b"")
    assert call(w, {"op": "drop", "page_id": "p1"}) == ({}, b"")
    monkeypatch.setattr(worker, "physical_footprint", lambda pid: float("inf"))
    assert call(w, {"op": "stats"}) == ({"footprint_gb": None, "pages": 1, "held": 0}, b"")


# `page: True` marks a problem with the page itself (the front end answers 422); anything else is the helper's own
# failure (503).
@pytest.mark.parametrize("header,body,page", [
    ({"op": "read", "page_id": "p1", "lang": "fr"}, "page", True),
    ({"op": "read", "page_id": "../p1", "lang": "ja"}, "page", False),
    ({"op": "read", "page_id": "p1", "lang": "ja"}, b"not an image", True),
    ({"op": "read", "page_id": "p1", "lang": "ja"}, b"", True),
    ({"op": "explode"}, b"", False),
])
def test_bad_requests_are_type_only_errors(header, body, page):
    models = FakeModels(ITEMS)
    w = worker.Worker(models)
    reply, data = call(w, header, png(lettered()) if body == "page" else body)
    assert set(reply) == ({"error", "page"} if page else {"error"}) and data == b""
    assert isinstance(reply["error"], str) and reply.get("page", True) is True
    assert models.events == []  # Refused before any model loads.


def test_gif_refused():
    buffer = io.BytesIO()
    Image.fromarray(lettered()).save(buffer, format="GIF")
    w = worker.Worker(FakeModels(ITEMS))
    reply, _ = call(w, {"op": "read", "page_id": "p1", "lang": "ja"}, buffer.getvalue())
    assert set(reply) == {"error", "page"} and reply["page"] is True


def test_page_over_pixel_limit_is_a_page_error(monkeypatch):
    monkeypatch.setattr(worker, "MAX_PIXELS", W * H - 1)
    reply, _ = call(worker.Worker(FakeModels(ITEMS)), {"op": "read", "page_id": "p1", "lang": "ja"},
                    png(lettered()))
    assert reply == {"error": "ValueError", "page": True}


class BrokenModels(FakeModels):
    def layout_runner(self):
        raise RuntimeError("MPS backend out of memory")


class BrokenReader(FakeReader):
    def read(self, images):
        raise RuntimeError("MPS kernel failed")


def test_runtime_errors_are_not_page_errors():
    """A model that fails to load or to run is the helper's problem: no `page` flag, so the page waits (503)."""
    w = worker.Worker(BrokenModels(ITEMS))
    assert call(w, {"op": "read", "page_id": "p1", "lang": "ja"}, png(lettered())) == ({"error": "RuntimeError"},
                                                                                         b"")
    models = FakeModels(ITEMS)
    models.reader_instance = BrokenReader(models.events)
    w = worker.Worker(models)
    assert call(w, {"op": "read", "page_id": "p1", "lang": "ja"}, png(lettered())) == ({"error": "RuntimeError"},
                                                                                         b"")


def test_held_pages_capped():
    w = worker.Worker(FakeModels([]))
    for number in range(worker.MAX_HELD + 1):
        call(w, {"op": "read", "page_id": f"p{number}", "lang": "ja"}, png(blank()))
    assert call(w, {"op": "clean", "page_id": "p0"}) == ({"error": "KeyError"}, b"")
    assert call(w, {"op": "clean", "page_id": "p1"}) == ({"patches": []}, b"")


def test_mps_cache_emptied():
    models = FakeModels(ITEMS)
    w = worker.Worker(models)
    ops = [({"op": "read", "page_id": "p1", "lang": "ja"}, png(lettered())), ({"op": "clean", "page_id": "p1"}, b""),
           ({"op": "stats"}, b""), ({"op": "drop", "page_id": "p1"}, b""), ({"op": "clean", "page_id": "p1"}, b"")]
    for count, (header, body) in enumerate(ops, 1):
        call(w, header, body)
        assert models.emptied == count


def test_page_held_in_memory_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    original_open = builtins.open

    def guarded(file, mode="r", *args, **kwargs):
        assert not set(mode) & set("wax+"), f"write to {file}"
        return original_open(file, mode, *args, **kwargs)
    before = sorted(tmp_path.rglob("*"))
    w = worker.Worker(FakeModels(ITEMS))
    monkeypatch.setattr(builtins, "open", guarded)
    call(w, {"op": "read", "page_id": "p1", "lang": "ja"}, png(lettered()))
    reply, _ = call(w, {"op": "clean", "page_id": "p1"})
    monkeypatch.setattr(builtins, "open", original_open)
    assert len(reply["patches"]) == 1
    assert sorted(tmp_path.rglob("*")) == before


def test_real_models_never_import_torch_until_used(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert name.split(".")[0] != "torch"
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    models = worker.RealModels()
    models.empty_cache()  # No runtime loaded: nothing to empty, nothing imported.
    assert "torch" not in sys.modules


def test_real_models_empty_loaded_mps_cache(monkeypatch):
    calls = []
    fake = type(sys)("torch")
    fake.backends = type("B", (), {"mps": type("M", (), {"is_available": staticmethod(lambda: True)})})
    fake.mps = type("P", (), {"empty_cache": staticmethod(lambda: calls.append("empty"))})
    monkeypatch.setitem(sys.modules, "torch", fake)
    worker.RealModels().empty_cache()
    assert calls == ["empty"]


# Socket tests bind under a short folder: macOS limits Unix-socket paths to 103 bytes.
@pytest.fixture
def short_root():
    root = Path(tempfile.mkdtemp(prefix="vh-", dir="/tmp"))
    yield root
    shutil.rmtree(root)


def serve_in_thread(path, w, idle_s):
    errors = []

    def run():
        try:
            worker.serve(path, w, idle_s)
        except BaseException as error:  # Reported by the test, not swallowed.
            errors.append(error)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not path.exists() and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)
    return thread, errors


def connect(path):
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(5)
    client.connect(str(path))
    return client


def test_idle_exit_and_socket_removed(short_root, monkeypatch):
    monkeypatch.setattr(worker, "physical_footprint", lambda pid: 2**30)
    path = short_root / "run" / "worker.sock"
    thread, errors = serve_in_thread(path, worker.Worker(FakeModels([])), 0.5)
    assert (path.parent.stat().st_mode & 0o777, path.stat().st_mode & 0o777) == (0o700, 0o600)
    with connect(path) as client:
        for _ in range(3):  # One connection carries many frames.
            send_frame(client, {"op": "stats"})
            assert recv_frame(client)[0] == {"footprint_gb": 1.0, "pages": 0, "held": 0, "size": 0}
        started = time.monotonic()
        thread.join(5)  # Exits while the connection is still open.
        assert not thread.is_alive() and time.monotonic() - started >= 0.4
    assert errors == [] and not path.exists()


def test_bad_frame_closes_connection_only(short_root):
    path = short_root / "run" / "worker.sock"
    thread, errors = serve_in_thread(path, worker.Worker(FakeModels([])), 1)
    with connect(path) as client:
        client.sendall(b"\xff\xff\xff\xff")
        assert recv_frame(client)[0] == {"error": "FrameError", "size": 0}
        assert client.recv(1) == b""
    with connect(path) as client:  # Still serving.
        send_frame(client, {"op": "drop", "page_id": "p1"})
        assert recv_frame(client)[0] == {"size": 0}
    thread.join(5)
    assert errors == [] and not path.exists()


def test_reply_too_big_to_frame_is_a_page_error(short_root, monkeypatch):
    """A page whose readings outgrow a frame can't be sent back, however often it is retried: a page error."""
    page = png(lettered())
    _, data = worker.Worker(FakeModels(ITEMS)).handle({"op": "read", "page_id": "p1", "lang": "ja"}, page)
    assert len(data) > len(page)
    monkeypatch.setattr(frames, "MAX_BODY", len(page))  # The page fits; its regions don't.
    path = short_root / "run" / "worker.sock"
    thread, errors = serve_in_thread(path, worker.Worker(FakeModels(ITEMS)), 1)
    with connect(path) as client:
        send_frame(client, {"op": "read", "page_id": "p1", "lang": "ja"}, page)
        assert recv_frame(client) == ({"error": "FrameError", "page": True, "size": 0}, b"")
    thread.join(5)
    assert errors == [] and not path.exists()


def test_peer_uid_refused(short_root, monkeypatch):
    monkeypatch.setattr(worker, "peer_uid", lambda connection: os.getuid() + 1)
    models = FakeModels([])
    path = short_root / "run" / "worker.sock"
    thread, errors = serve_in_thread(path, worker.Worker(models), 0.5)
    with connect(path) as client:
        send_frame(client, {"op": "stats"})
        assert client.recv(1) == b""  # Closed unanswered.
    thread.join(5)
    assert errors == [] and models.emptied == 0 and not path.exists()


def test_socket_path_must_be_run_worker_sock(short_root):
    for path in (short_root / "worker.sock", short_root / "run" / "other.sock", Path("run/worker.sock")):
        with pytest.raises(ValueError):
            worker.serve(path, worker.Worker(FakeModels([])), 1)
    assert list(short_root.iterdir()) == []


def test_live_worker_not_replaced(short_root):
    path = short_root / "run" / "worker.sock"
    thread, errors = serve_in_thread(path, worker.Worker(FakeModels([])), 1)
    with pytest.raises(ValueError, match="live"):
        worker.serve(path, worker.Worker(FakeModels([])), 1)
    thread.join(5)
    assert errors == []


@pytest.fixture
def no_process_starts(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected process start")
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(os, "system", forbidden)
    for name in dir(os):
        if name.startswith(("spawn", "posix_spawn", "exec", "fork")):
            monkeypatch.setattr(os, name, forbidden)


def test_no_subprocess(short_root, monkeypatch, no_process_starts):
    monkeypatch.setattr(worker, "physical_footprint", lambda pid: 2**30)
    path = short_root / "run" / "worker.sock"
    thread, errors = serve_in_thread(path, worker.Worker(FakeModels(ITEMS)), 1)
    with connect(path) as client:
        send_frame(client, {"op": "read", "page_id": "p1", "lang": "ja"}, png(lettered()))
        header, body = recv_frame(client)
        assert "error" not in header and len(json.loads(body)) == 4
        send_frame(client, {"op": "clean", "page_id": "p1"})
        header, body = recv_frame(client)
        assert len(header["patches"]) == 1 and len(body) == header["size"]
    thread.join(5)
    assert errors == []
