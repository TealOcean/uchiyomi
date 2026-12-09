import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading

from PIL import Image
import pytest

from vbench import sets


@pytest.fixture
def crops(tmp_path, monkeypatch):
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(sets, "REPO_ROOT", tmp_path / "repo")
    result = []
    for i, truth in enumerate(["あい", "うえ"]):
        path = tmp_path / f"c{i}.png"
        Image.new("RGB", (20, 10), (i, 0, 0)).save(path)
        result.append(sets.Crop(f"c{i}", "f-bj1", "speech", "plain", truth, None, None, path))
    return result


class FakeReader:
    name = "fake"
    batch_size = 2

    def load(self):
        pass

    def read(self, images):
        return ["あい" if im.getpixel((0, 0))[0] == 0 else "うお" for im in images]


def rows(tmp_path):
    return [json.loads(s) for s in (tmp_path / "out/read-fake.jsonl").read_text().splitlines()]


def test_run_scores_rows(crops, tmp_path):
    from vbench import read
    read.run(FakeReader(), crops, tmp_path / "out", batch=2)
    a, b, summary = rows(tmp_path)
    assert (a["id"], a["exact"], a["cer"], a["error"]) == ("c0", True, 0, None)
    assert (b["id"], b["exact"], b["cer"], b["error"]) == ("c1", False, .5, None)
    assert set(summary) == {"load_s", "ms_per_crop_batched", "ms_per_crop_single", "peak_gb"}
    assert all(v >= 0 for v in summary.values())


def test_failed_batch_falls_back_to_single(crops, tmp_path):
    from vbench import read
    class Reader(FakeReader):
        def read(self, images):
            if len(images) > 1:
                raise ValueError("batch failed")
            return super().read(images)
    read.run(Reader(), crops, tmp_path / "out", batch=2)
    assert [r["error"] for r in rows(tmp_path)[:-1]] == [None, None]


def test_failing_crop_keeps_row(crops, tmp_path):
    from vbench import read
    class Reader(FakeReader):
        def read(self, images):
            if any(im.getpixel((0, 0))[0] for im in images):
                raise RuntimeError("private detail must not escape")
            return super().read(images)
    read.run(Reader(), crops, tmp_path / "out", batch=2)
    a, b, _ = rows(tmp_path)
    assert a["exact"] is True
    assert (b["pred"], b["error"]) == ("", "RuntimeError")
    assert "private detail" not in (tmp_path / "out/read-fake.jsonl").read_text()


def test_qwen_requires_url(monkeypatch):
    from vbench.readers import get
    monkeypatch.delenv("BENCH_LLM_URL", raising=False)
    with pytest.raises(ValueError, match="BENCH_LLM_URL"):
        get("qwen").load()


@pytest.fixture
def http_stub(monkeypatch, request):
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))),)
            status = getattr(request, "param", 400)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": " あい "}}]}).encode()
                             if status == 200 else b"images refused")

        def log_message(self, *args):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("BENCH_LLM_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("BENCH_LLM_KEY", "fixture-key")
    monkeypatch.setenv("BENCH_LLM_MODEL", "fixture-model")
    try:
        yield requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_qwen_records_http_error(crops, tmp_path, http_stub):
    from vbench import read
    from vbench.readers import get
    read.run(get("qwen"), crops, tmp_path / "out", batch=1)
    records = [json.loads(s) for s in (tmp_path / "out/read-qwen.jsonl").read_text().splitlines()]
    assert [r["error"] for r in records[:-1]] == ["HTTPError", "HTTPError"]
    path, payload = http_stub[0]
    assert path == "/v1/chat/completions"
    assert payload["temperature"] == 0
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


@pytest.mark.parametrize("http_stub", [200], indirect=True)
def test_qwen_success_uses_png_prompt_model_and_timeout(crops, monkeypatch, http_stub):
    import base64
    from io import BytesIO
    from vbench.readers import get, qwen
    timeouts = []
    original = qwen.urlopen
    def call(request, **kwargs):
        timeouts.append(kwargs["timeout"])
        return original(request, **kwargs)
    monkeypatch.setattr(qwen, "urlopen", call)
    monkeypatch.setenv("BENCH_LLM_TIMEOUT_S", "1.5")
    reader = get("qwen"); reader.load()
    assert reader.read([Image.open(c.image) for c in crops]) == ["あい", "あい"]
    assert timeouts == [1.5, 1.5]
    assert len(http_stub) == 2
    for _, payload in http_stub:
        assert payload["model"] == "fixture-model"
        content = payload["messages"][0]["content"]
        assert content[0]["text"] == "Transcribe the Japanese text in this image exactly. Reply with the text only."
        with Image.open(BytesIO(base64.b64decode(content[1]["image_url"]["url"].split(",")[1]))) as im:
            assert im.format == "PNG" and im.size == (20, 10)


def test_timing_uses_reader_batch_warmup_and_first_32(crops, tmp_path, monkeypatch):
    from vbench import read
    clock = [0.]
    calls = []
    class Reader(FakeReader):
        batch_size = 7
        def load(self):
            clock[0] += 2
        def read(self, images):
            calls.append(len(images))
            clock[0] += 100 if len(calls) == 1 else .1 + len(images) * .01
            return ["あい"] * len(images)
    monkeypatch.setattr(read.time, "perf_counter", lambda: clock[0])
    measured = []
    def footprint(pid, *, peak=False):
        measured.append((pid, peak))
        return 3 * 2**30
    monkeypatch.setattr(read, "footprint", footprint)
    read.run(Reader(), [crops[0]] * 35, tmp_path / "out")
    summary = rows(tmp_path)[-1]
    assert summary["load_s"] == pytest.approx(102)
    assert summary["ms_per_crop_batched"] == pytest.approx(1000 * .85 / 35)
    assert summary["ms_per_crop_single"] == pytest.approx(110)
    assert summary["peak_gb"] == 3
    assert calls == [7] + [7] * 5 + [1] * 32
    assert measured and all(peak for _, peak in measured)


def test_tiny_and_unreadable_crops_keep_rows(crops, tmp_path):
    from vbench import read
    Image.new("RGB", (2, 3)).save(crops[0].image)
    crops[1].image.write_text("not an image")
    class Reader(FakeReader):
        def read(self, images):
            pytest.fail("tiny and unreadable images must not reach runtime")
    read.run(Reader(), crops, tmp_path / "out")
    a, b, summary = rows(tmp_path)
    assert (a["pred"], a["error"]) == ("", None)
    assert (b["pred"], b["error"]) == ("", "UnidentifiedImageError")
    assert summary["ms_per_crop_batched"] is None and summary["ms_per_crop_single"] is None


def test_cli_filters_sets_before_limit(crops, tmp_path, monkeypatch):
    from vbench import read
    from dataclasses import replace
    selected = [crops[0], replace(crops[1], set="jmb-handwritten")]
    monkeypatch.setattr(read.sets, "load", lambda path: selected)
    monkeypatch.setattr(read, "get", lambda name: FakeReader())
    monkeypatch.setattr("sys.argv", ["read", "paddle", str(tmp_path), str(tmp_path / "out"),
                                     "--sets", "jmb-handwritten", "--limit", "1", "--batch", "2"])
    read.main()
    assert [r["id"] for r in rows(tmp_path)[:-1]] == ["c1"]


def test_short_prediction_batch_retries_without_dropping_crop(crops, tmp_path):
    from vbench import read
    class Reader(FakeReader):
        def read(self, images):
            return super().read(images[:1])
    read.run(Reader(), crops, tmp_path / "out")
    assert [(r["id"], r["error"]) for r in rows(tmp_path)[:-1]] == [("c0", None), ("c1", None)]


def test_run_refuses_output_inside_worktree_before_load(crops, tmp_path, monkeypatch):
    from vbench import read
    monkeypatch.setattr(sets, "REPO_ROOT", tmp_path)
    class Reader(FakeReader):
        def load(self):
            pytest.fail("must refuse before loading any runtime")
    with pytest.raises(ValueError, match="worktree"):
        read.run(Reader(), crops, tmp_path / "out")
