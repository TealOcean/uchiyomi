"""The front end over real HTTP (127.0.0.1, port 0) and its control socket, with fake workers."""

import base64
import http.client
import io
import json
import logging
import os
import socket
import threading
import time

from PIL import Image
import pytest

from fakes import (KEY, PATCH_BYTES, SECRET_TEXT, Launcher, Script, config, make_root, remove_root, wait_until)
from vhelper import front


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def root():
    path = make_root()
    yield path
    remove_root(path)


@pytest.fixture
def running(root):
    started = []

    def start(patch_wait_s=5.0, drain_s=0.5, **overrides):
        script = Script()
        launcher = Launcher(script)
        clock = Clock()
        fe = front.FrontEnd(config(root, **overrides), launcher, clock=clock, patch_wait_s=patch_wait_s,
                            connect_timeout=5, op_timeout=10, drain_s=drain_s)
        fe.start()
        started.append(fe)
        return fe, script, launcher, clock
    yield start
    for fe in started:
        fe.close()


def image(fmt="PNG", size=(64, 48), mode="RGB"):
    buffer = io.BytesIO()
    Image.new(mode, size, 200 if mode == "L" else (200, 200, 200)).save(buffer, format=fmt)
    return buffer.getvalue()


def request(fe, method, path, body=None, key=KEY, headers=None):
    connection = http.client.HTTPConnection(*fe.http_address, timeout=10)
    try:
        sent = dict(headers or {})
        if key is not None:
            sent.setdefault("Authorization", f"Bearer {key}")
        connection.request(method, path, body=body, headers=sent)
        response = connection.getresponse()
        data = response.read()
        payload = json.loads(data) if data and response.getheader("Content-Type") == "application/json" else None
        return response.status, payload
    finally:
        connection.close()


def post_page(fe, body=None, lang="ja", **kwargs):
    return request(fe, "POST", f"/v1/pages?lang={lang}", body=image() if body is None else body, **kwargs)


def patches(fe, page_id, **kwargs):
    return request(fe, "GET", f"/v1/pages/{page_id}/patches", **kwargs)


ENDPOINTS = [("POST", "/v1/pages?lang=ja"), ("GET", "/v1/pages/abc/patches"), ("GET", "/v1/health"),
             ("GET", "/v1/other")]
BAD_AUTH = [{}, {"Authorization": "Bearer wrong"}, {"Authorization": f"Bearer {KEY[:-1]}"},
            {"Authorization": f"Basic {KEY}"}, {"Authorization": KEY}, {"Authorization": f"Bearer {KEY}x"}]


@pytest.mark.parametrize("method,path", ENDPOINTS)
@pytest.mark.parametrize("headers", BAD_AUTH)
def test_key_required(running, method, path, headers):
    fe, _, launcher, _ = running()
    body = image() if method == "POST" else None
    status, _ = request(fe, method, path, body=body, key=None, headers=headers)
    assert status == 401
    assert launcher.calls == []


def test_health_never_starts_worker(running):
    fe, _, launcher, _ = running()
    for _ in range(3):
        status, health = request(fe, "GET", "/v1/health")
        assert status == 200
        assert health == {"state": "idle", "loaded_at": None, "pages_served": 0, "version": "0.1.0"}
    assert launcher.calls == []
    assert post_page(fe)[0] == 200
    status, health = request(fe, "GET", "/v1/health")
    assert health["state"] == "started" and health["pages_served"] == 1 and isinstance(health["loaded_at"], str)
    assert len(launcher.calls) == 1


def corrupt_jpeg():
    return b"\xff\xd8\xff\xe0" + b"\x00\x10JFIF\x00" + os.urandom(64)


def truncated_jpeg():
    data = image("JPEG", (256, 256))
    return data[: len(data) // 2]


def huge_png():
    buffer = io.BytesIO()
    Image.new("1", (6500, 6500)).save(buffer, format="PNG")  # 42.25 megapixels, a few kilobytes
    assert len(buffer.getvalue()) < 16 * 2**20
    return buffer.getvalue()


def bad_zlib_png():
    """A 64x64 PNG whose IDAT is not zlib data but carries a correct CRC: verify() passes it, decoding does not."""
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", b"not zlib data at all" * 8) + chunk(b"IEND", b"")


@pytest.mark.parametrize("name,body,lang", [
    ("corrupt jpeg", corrupt_jpeg, "ja"),
    ("png with broken zlib", bad_zlib_png, "ja"),
    ("truncated jpeg", truncated_jpeg, "ja"),
    ("41 megapixel png", huge_png, "ja"),
    ("gif", lambda: image("GIF"), "ja"),
    ("empty", lambda: b"", "ja"),
    ("not an image", lambda: b"hello", "ja"),
    ("french", image, "fr"),
    ("no language", image, ""),
])
def test_bad_input(running, name, body, lang):
    fe, _, launcher, _ = running()
    status, payload = post_page(fe, body(), lang=lang)
    assert status == 400, name
    assert launcher.calls == [] and fe.dispatcher.waiting == 0


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_formats_accepted(running, fmt):
    fe, _, _, _ = running()
    assert post_page(fe, image(fmt))[0] == 200


def raw_post(fe, length, extra=b""):
    with socket.create_connection(fe.http_address, timeout=10) as client:
        client.sendall(b"POST /v1/pages?lang=ja HTTP/1.1\r\nHost: test\r\n"
                       + f"Authorization: Bearer {KEY}\r\n".encode()
                       + (f"Content-Length: {length}\r\n".encode() if length is not None else b"")
                       + b"\r\n" + extra)
        data = b""
        while chunk := client.recv(65536):
            data += chunk
            if b"\r\n\r\n" in data:
                break
        return int(data.split(b" ", 2)[1])


def test_too_large(running):
    fe, _, launcher, _ = running()
    assert raw_post(fe, 17 * 2**20) == 413  # Answered before the body is read.
    assert launcher.calls == []


def test_length_required(running):
    fe, _, launcher, _ = running()
    assert raw_post(fe, None) == 411
    assert launcher.calls == []


def test_two_steps(running):
    fe, _, launcher, clock = running()
    status, page = post_page(fe)
    assert status == 200
    assert set(page) == {"page_id", "width", "height", "regions"}
    assert (page["width"], page["height"]) == (300, 200)
    assert [region["id"] for region in page["regions"]] == ["r0", "r1"]
    assert page["regions"][0]["text"] == SECRET_TEXT
    status, body = patches(fe, page["page_id"])
    assert status == 200
    ((patch,),) = [body["patches"]]
    assert {k: patch[k] for k in ("region_id", "x", "y", "w", "h")} == dict(region_id="r1", x=150, y=10, w=50, h=90)
    assert base64.b64decode(patch["png"]) == PATCH_BYTES
    assert patches(fe, page["page_id"])[0] == 200  # Retries are answered again.
    clock.now += 601
    assert patches(fe, page["page_id"])[0] == 404  # Retained 600 s.
    assert len(launcher.calls) == 1


def test_seventeenth_page_drops_oldest(running):
    fe, script, _, _ = running()
    script.regions = list
    ids = [post_page(fe)[1]["page_id"] for _ in range(17)]
    assert len(set(ids)) == 17
    assert patches(fe, ids[0])[0] == 404
    assert all(patches(fe, page_id) == (200, {"patches": []}) for page_id in ids[1:])


@pytest.mark.parametrize("page_id", ["nope", "..%2Fx", "a" * 65, "%00"])
def test_unknown_page(running, page_id):
    fe, _, launcher, _ = running()
    assert patches(fe, page_id)[0] == 404
    assert launcher.calls == []


def test_patches_wait_then_504(running):
    fe, script, _, _ = running(patch_wait_s=0.3)
    gate = script.gate("clean")
    page_id = post_page(fe)[1]["page_id"]
    assert patches(fe, page_id)[0] == 504
    result = {}
    waiter = threading.Thread(target=lambda: result.setdefault("r", patches(fe, page_id)))
    waiter.start()
    gate.set()
    waiter.join(5)
    assert result["r"][0] == 200 and len(result["r"][1]["patches"]) == 1


def test_empty_page(running):
    fe, script, _, _ = running(patch_wait_s=5)
    script.regions = list
    status, page = post_page(fe)
    assert status == 200 and page["regions"] == []
    gate = script.gate("clean")  # Never reached: an empty page has nothing to clean.
    assert patches(fe, page["page_id"]) == (200, {"patches": []})
    assert not script.arrived["clean"].is_set()
    gate.set()


def test_worker_crash(running):
    fe, script, launcher, _ = running()
    script.crash_on = {"read"}
    assert post_page(fe)[0] == 503
    script.crash_on = set()
    assert post_page(fe)[0] == 200
    assert len(launcher.calls) == 2


def test_worker_refusal_is_422(running):
    """The worker ran and refused this page (an `{error, page: true}` reply): 422, so uchiyomi fails the page
    instead of retrying it forever; the worker stays up and the next page is read (I1)."""
    fe, script, launcher, _ = running()
    handle = script.handle

    def refuse_read(number, header, body):
        if header.get("op") == "read":
            return {"error": "ValueError", "page": True}, b""
        return handle(number, header, body)
    script.handle = refuse_read
    assert post_page(fe)[0] == 422
    assert fe.dispatcher.waiting == 0
    script.handle = handle
    assert post_page(fe)[0] == 200
    assert len(launcher.calls) == 1


def test_worker_runtime_error_is_503(running):
    """An `{error}` reply without `page` is the helper's failure: 503, so uchiyomi keeps the page waiting; the
    worker is replaced for the next page."""
    fe, script, launcher, _ = running()
    handle = script.handle

    def fail_read(number, header, body):
        if header.get("op") == "read":
            return {"error": "RuntimeError"}, b""
        return handle(number, header, body)
    script.handle = fail_read
    assert post_page(fe)[0] == 503
    assert fe.dispatcher.waiting == 0
    script.handle = handle
    assert post_page(fe)[0] == 200
    assert len(launcher.calls) == 2


def test_broken_helper_is_503_page_by_page(running):
    """Review I1's repro: models that won't load fail every page; uchiyomi retries each page once first. The order
    p1, p1, p2, p2 must be all 503, never 422: the chapter waits for the helper instead of failing page by page."""
    fe, script, _, _ = running()
    script.load_error = "RuntimeError"
    p1, p2 = image(size=(64, 48)), image(size=(48, 64))
    assert [post_page(fe, body)[0] for body in (p1, p1, p2, p2)] == [503, 503, 503, 503]
    assert fe.dispatcher.waiting == 0


def test_page_crashing_the_worker_twice_is_422(running):
    """A page that crashes the worker once the models are ready: 503, then 422 for the same page."""
    fe, script, _, _ = running()
    script.crash_on = {"read"}
    assert [post_page(fe)[0] for _ in range(2)] == [503, 422]


def test_failed_clean_is_404(running):
    fe, script, _, _ = running()
    gate = script.gate("clean")
    script.crash_on = {"clean"}
    page_id = post_page(fe)[1]["page_id"]
    result = {}
    waiter = threading.Thread(target=lambda: result.setdefault("r", patches(fe, page_id)))
    waiter.start()
    gate.set()
    waiter.join(5)
    assert result["r"][0] == 404  # Review Focus 2: uchiyomi stores the page without patches.


def test_queue_full(running):
    fe, script, _, _ = running()
    gate = script.gate("read")
    results, threads = [], []
    for _ in range(8):
        thread = threading.Thread(target=lambda: results.append(post_page(fe)[0]))
        thread.start()
        threads.append(thread)
    assert wait_until(lambda: fe.dispatcher.waiting == 8)
    assert post_page(fe)[0] == 429
    gate.set()
    for thread in threads:
        thread.join(10)
    assert results == [200] * 8


def test_logs_have_no_secrets(running, caplog):
    caplog.set_level(logging.DEBUG)
    fe, _, _, _ = running()
    page_id = post_page(fe)[1]["page_id"]
    patches(fe, page_id)
    request(fe, "GET", "/v1/health", key="wrong-key-value-that-is-long-enough")
    # A request's log line is written after its reply is sent (its duration includes the reply), so the client can
    # be answered before the server thread logs: wait for all three lines rather than racing them.
    deadline = time.monotonic() + 5
    wanted = ("POST /v1/pages 200", f"GET /v1/pages/{page_id}/patches 200", "GET /v1/health 401")
    while time.monotonic() < deadline and not all(
            any(r.getMessage().startswith(w) for r in list(caplog.records)) for w in wanted):
        time.sleep(0.01)
    text = "\n".join(record.getMessage() for record in caplog.records)
    lines = [r.getMessage() for r in caplog.records if r.name == "vhelper.front"]
    assert any(line.startswith("POST /v1/pages 200") and "regions=2" in line for line in lines)
    assert any(line.startswith(f"GET /v1/pages/{page_id}/patches 200") for line in lines)
    assert any(line.startswith("GET /v1/health 401") for line in lines)
    for secret in (KEY, "wrong-key-value", base64.b64encode(PATCH_BYTES).decode(), SECRET_TEXT, "Authorization",
                   "Bearer", "lang="):
        assert secret not in text


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "", " ", "::ffff:0.0.0.0", "::ffff:0:0"])
def test_wildcard_refused(root, host):
    with pytest.raises(ValueError):
        front.FrontEnd(config(root, listen_host=host), Launcher(Script()))
    assert not (root / "run").exists()


def control(fe, op):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(10)
        client.connect(str(fe.control_path))
        data = b""
        try:
            client.sendall(json.dumps({"op": op}).encode() + b"\n")
            while not data.endswith(b"\n"):
                chunk = client.recv(4096)
                if not chunk:
                    break
                data += chunk
        except (BrokenPipeError, ConnectionResetError):
            # A refused peer is closed at once; the close can land before the request is written. Unanswered either way.
            pass
        return json.loads(data) if data else None


def test_control_status_and_unload(running, root):
    fe, script, launcher, _ = running()
    path = root / "run" / "control.sock"
    assert fe.control_path == path
    assert ((root / "run").stat().st_mode & 0o777, path.stat().st_mode & 0o777) == (0o700, 0o600)
    assert control(fe, "status") == {"state": "idle", "pages_served": 0, "footprint_gb": None}
    script.footprint_gb = 2.5
    post_page(fe)
    assert wait_until(lambda: control(fe, "status")["footprint_gb"] == 2.5)
    assert control(fe, "status")["state"] == "started"
    assert control(fe, "unload") == {"ok": True}
    assert control(fe, "status") == {"state": "idle", "pages_served": 1, "footprint_gb": None}
    assert control(fe, "explode") == {"error": "unknown op"}
    assert len(launcher.calls) == 1


def test_control_client(running):
    fe, _, _, _ = running()
    assert front.control_call(fe.control_path, "status")["state"] == "idle"


def test_control_unload_waits_for_patches(running):
    fe, script, _, _ = running()
    gate = script.gate("clean")
    page_id = post_page(fe)[1]["page_id"]
    assert script.arrived["clean"].wait(5)
    replies = []
    threads = [threading.Thread(target=lambda: replies.append(control(fe, "unload"))) for _ in range(2)]
    for thread in threads:
        thread.start()
    assert wait_until(lambda: fe.dispatcher.unloads_waiting == 2)
    gate.set()
    for thread in threads:
        thread.join(5)
    assert replies == [{"ok": True}, {"ok": True}]
    status, body = patches(fe, page_id)
    assert status == 200 and len(body["patches"]) == 1


def test_control_peer_uid_refused(running, monkeypatch):
    monkeypatch.setattr(front, "peer_uid", lambda connection: os.getuid() + 1)
    fe, _, _, _ = running()
    assert control(fe, "status") is None  # Closed unanswered.


def test_close_stops_worker_and_removes_control_socket(running, root):
    fe, _, launcher, _ = running()
    post_page(fe)
    fe.close()
    assert launcher.processes[0].poll() is not None
    assert not (root / "run" / "control.sock").exists()


def test_env_file(tmp_path):
    path = tmp_path / "helper.env"
    path.write_text("# comment\n\nVISION_LISTEN_HOST=127.0.0.1\nVISION_KEY = 'quoted value'\n"
                    "export VISION_IDLE_S=\"12\"\n")
    path.chmod(0o600)
    assert front.read_env_file(path) == {"VISION_LISTEN_HOST": "127.0.0.1", "VISION_KEY": "quoted value",
                                         "VISION_IDLE_S": "12"}


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604])
def test_env_file_must_be_private(tmp_path, mode):
    path = tmp_path / "helper.env"
    path.write_text("VISION_KEY=x\n")
    path.chmod(mode)
    with pytest.raises(ValueError):
        front.read_env_file(path)


def test_env_file_bad_line(tmp_path):
    path = tmp_path / "helper.env"
    path.write_text("not a setting\n")
    path.chmod(0o600)
    with pytest.raises(ValueError):
        front.read_env_file(path)


def test_config_from_root(tmp_path):
    (tmp_path / "helper.env").write_text(f"VISION_LISTEN_HOST=127.0.0.1\nVISION_LISTEN_PORT=18000\nVISION_KEY={KEY}\n"
                                         "VISION_ROOT=/elsewhere\n")
    (tmp_path / "helper.env").chmod(0o600)
    cfg = front.config_from_root(tmp_path, {"VISION_IDLE_S": "5"})
    assert cfg.root == tmp_path and cfg.listen_port == 18000 and cfg.idle_s == 5.0 and cfg.key == KEY


def test_stop_during_step_two_delivers_patches(running):
    """M1: Stop while a page is in step 2: new pages get 503, the clean finishes, its patches are still served,
    then the front end stops."""
    fe, script, launcher, _ = running(drain_s=10)
    gate = script.gate("clean")
    page_id = post_page(fe)[1]["page_id"]
    assert script.arrived["clean"].wait(5)
    closer = threading.Thread(target=fe.close)
    closer.start()
    assert wait_until(lambda: post_page(fe)[0] == 503)
    gate.set()
    status, body = patches(fe, page_id)
    assert status == 200 and len(body["patches"]) == 1
    closer.join(10)
    assert not closer.is_alive()
    assert launcher.processes[0].poll() is not None


def test_dispatcher_that_never_answers_is_503(running, monkeypatch):
    """M2: the front end waits on a page for at most op_timeout + connect_timeout, then answers 503."""
    from concurrent.futures import Future
    fe, _, _, _ = running()
    fe.op_timeout, fe.connect_timeout = 0.2, 0.1
    monkeypatch.setattr(fe.dispatcher, "submit", lambda ticket, lang, body: Future())
    assert post_page(fe)[0] == 503


@pytest.mark.parametrize("sent", [b"GET /v1/health HTTP/1.1\r\n",
                                  b"POST /v1/pages?lang=ja HTTP/1.1\r\nContent-Length: 1000\r\n"])
def test_client_reset_is_one_log_line(running, caplog, capfd, sent):
    caplog.set_level(logging.INFO)
    fe, _, launcher, _ = running()
    client = socket.create_connection(fe.http_address, timeout=10)
    client.sendall(sent)
    time.sleep(0.2)
    client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")  # Close with RST.
    client.close()
    assert wait_until(lambda: any("connection reset" in r.getMessage() for r in caplog.records))
    assert "Traceback" not in capfd.readouterr().err
    assert launcher.calls == []
    assert request(fe, "GET", "/v1/health")[0] == 200
