"""Always-on front end: the LAN HTTP endpoints, the menu bar app's control socket, and the model worker's
lifecycle. Standard library plus Pillow; it never imports Torch.

    python -m vhelper.front [--root ROOT]      # ROOT defaults to $VISION_ROOT; settings from ROOT/helper.env

LAN endpoints (every one needs `Authorization: Bearer <key>`):

- `POST /v1/pages?lang=ja|zh|ko|en`, body the page image (JPEG, PNG or WebP, at most 16 MiB and 40,000,000
  pixels) -> 200 `{page_id, width, height, regions}`; 400 bad image or language; 401; 411 no length; 413 too
  large; 422 the worker ran and refused this page (retrying will not help); 429 more than 8 pages waiting for
  step 1; 503 the worker failed (crash, unreachable, timeout, a model or runtime error).
- `GET /v1/pages/{id}/patches` -> 200 `{patches: [{region_id, x, y, w, h, png}]}` (`png` base64), waiting up to
  30 s for cleanup; 404 unknown, expired, dropped or cleanup lost; 504 still not done.
- `GET /v1/health` -> `{state: started|idle, loaded_at, pages_served, version}`; never starts the worker.

Control socket `ROOT/run/control.sock` (0600 in a 0700 folder, same-user peers only), one JSON object per line:
`{"op": "status"}` -> `{state, pages_served, footprint_gb}`; `{"op": "unload"}` -> `{ok: true}` once no page is
in step 1 or 2 and the worker has ended.

Logs carry method, route, status, duration, byte size and region count: never image bytes, readings, the key or
headers.
"""
from __future__ import annotations

import os

# Importing the kit's socket guards loads its fetch module, which reads this: nothing here ever downloads.
os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
import base64
from collections.abc import Mapping
from concurrent.futures import TimeoutError as FutureTimeout
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import ipaddress
import json
import logging
from pathlib import Path
import re
import select
import signal
import socket
import socketserver
import stat
import struct
import sys
import threading
import time
from urllib.parse import parse_qs

from PIL import Image

from vbench.helper import _identity, peer_uid, prepare_socket

from . import __version__
from .config import WILDCARDS, Config, load_config, run_dir
from .lifecycle import Launch, Lifecycle, default_launch
from .pages import DRAIN_S, Dispatcher, PageStore, QueueFull, Refused, Unavailable

log = logging.getLogger("vhelper.front")

LANGS = ("ja", "zh", "ko", "en")
FORMATS = ("JPEG", "PNG", "WEBP")
MAX_BODY = 16 * 2**20
MAX_PIXELS = 40_000_000
PATCH_WAIT_S = 30.0
ENV_FILE = "helper.env"
_PAGE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_PATCHES = re.compile(r"/v1/pages/([^/]*)/patches")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CONTROL_LINE = 4096
POLL_S = 0.1  # The HTTP server's and the control loop's poll for a stop.
THREAD_JOIN_S = 1.0  # Each of those threads ends within one poll of being told to stop.
MAIN_POLL_S = 1.0  # main()'s poll for SIGTERM.


class BadImage(ValueError):
    """Not a JPEG, PNG or WebP page within the limits, or one that does not decode."""


def check_image(body: bytes) -> tuple[int, int]:
    """Refuse a bad page before any model work: format, pixel count, then a decode that finds truncation."""
    if not body:
        raise BadImage("empty")
    try:
        with Image.open(io.BytesIO(body), formats=FORMATS) as image:
            width, height, fmt = image.width, image.height, image.format
            if width * height > MAX_PIXELS:
                raise BadImage("over the pixel limit")
            image.verify()  # PNG: every chunk's CRC, through to the end.
        # A full decode too: a PNG can carry correct CRCs around data that is not valid zlib.
        with Image.open(io.BytesIO(body), formats=FORMATS) as image:
            if fmt == "JPEG":
                image.draft("RGB", (max(1, width // 8), max(1, height // 8)))  # Whole stream, an eighth the size.
            image.load()
    except BadImage:
        raise
    except Exception as error:  # Untrusted bytes: any parser failure is a bad image, never a server error.
        raise BadImage("does not decode") from error
    return width, height


def read_env_file(path: Path) -> dict[str, str]:
    """NAME=VALUE lines (optional `export`, optional matching quotes, `#` comments). The file holds the key, so it
    must be a regular file of this user's that no one else can read. Errors name the line, never its value."""
    path = Path(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
        raise ValueError(f"{path.name} must be a regular file owned by this user")
    if stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError(f"{path.name} must not be readable by others (mode 0600)")
    values = {}
    for number, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, sep, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if not sep or not _ENV_NAME.fullmatch(name):
            raise ValueError(f"{path.name} line {number} is not NAME=VALUE")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[name] = value
    return values


def config_from_root(root: Path, environ: Mapping[str, str]) -> Config:
    """The environment file's settings over the process environment; the root is always the given one."""
    root = Path(root)
    merged = {**environ, **read_env_file(root / ENV_FILE), "VISION_ROOT": str(root)}
    return load_config(merged)


def _bind_address(host: str, port: int):
    if host.strip() in WILDCARDS:
        raise ValueError("listen address must be one address, not empty or a wildcard")
    family, _, _, _, address = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0]
    ip = ipaddress.ip_address(address[0].split("%")[0])
    mapped = getattr(ip, "ipv4_mapped", None)  # ::ffff:0.0.0.0 listens on every IPv4 address.
    if ip.is_unspecified or (mapped is not None and mapped.is_unspecified):
        raise ValueError("listen address must be one address, not a wildcard")
    return family, address


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64  # The default 5 drops connections when a handful arrive together.

    def __init__(self, family, address, front):
        self.address_family = family
        self.front = front
        super().__init__(address, _Handler)

    def server_bind(self):
        # HTTPServer's own version looks the address up in reverse DNS, which can stall on a LAN without it.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        # A client that drops its connection mid-request is routine: one line, not socketserver's traceback.
        if isinstance(sys.exc_info()[1], ConnectionError):
            log.info("connection reset by the client")
            return
        super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "vision-helper"
    sys_version = ""
    timeout = 60  # A client that stalls mid-request loses its thread after this.

    def log_message(self, format, *args):
        pass  # The standard lines carry the query string; ours below carry only what is allowed.

    def do_GET(self):
        self._serve("GET")

    def do_POST(self):
        self._serve("POST")

    def _serve(self, method):
        front = self.server.front
        started = time.monotonic()
        path, _, query = self.path.partition("?")
        route, status, payload, regions, size = "(other)", 500, {"error": "internal"}, None, 0
        try:
            match = _PATCHES.fullmatch(path)
            if path in ("/v1/pages", "/v1/health"):
                route = path
            elif match:
                route = path if _PAGE_ID.fullmatch(match.group(1)) else "/v1/pages/(invalid)/patches"
            if not self._authorized(front.cfg.key):
                status, payload = 401, {"error": "unauthorized"}
            elif path == "/v1/pages" and method == "POST":
                status, payload, size = self._post_page(front, query)
                if status == 200:
                    regions = len(payload["regions"])
            elif path == "/v1/health" and method == "GET":
                status, payload = 200, front.health()
            elif match and method == "GET":
                status, payload = front.patches(match.group(1))
            elif route != "(other)":
                status, payload = 405, {"error": "method not allowed"}
            else:
                status, payload = 404, {"error": "not found"}
        except Exception:
            log.exception("%s %s failed", method, route)
            status, payload = 500, {"error": "internal"}
        finally:
            if method == "POST" and size == 0:
                self.close_connection = True  # Its body may be unread.
            self._reply(status, payload)
            log.info("%s %s %d %.3fs bytes=%d%s", method, route, status, time.monotonic() - started, size,
                     "" if regions is None else f" regions={regions}")

    def _authorized(self, key):
        scheme, _, token = self.headers.get("Authorization", "").partition(" ")
        return scheme == "Bearer" and hmac.compare_digest(token.encode("utf-8", "surrogateescape"),
                                                          key.encode("utf-8"))

    def _post_page(self, front, query):
        langs = parse_qs(query, keep_blank_values=True).get("lang", [])
        if len(langs) != 1 or langs[0] not in LANGS:
            return 400, {"error": "lang must be one of " + ", ".join(LANGS)}, 0
        if self.headers.get("Transfer-Encoding"):
            return 411, {"error": "length required"}, 0
        length = self.headers.get("Content-Length")
        if length is None:
            return 411, {"error": "length required"}, 0
        try:
            length = int(length)
        except ValueError:
            return 400, {"error": "bad length"}, 0
        if length < 0:
            return 400, {"error": "bad length"}, 0
        if length > MAX_BODY:
            return 413, {"error": "page over 16 MiB"}, 0
        try:
            with front.dispatcher.reserve() as ticket:
                body = self.rfile.read(length)
                if len(body) != length:
                    return 400, {"error": "body cut short"}, 0
                try:
                    check_image(body)
                except BadImage:
                    return 400, {"error": "not a JPEG, PNG or WebP page within 40 megapixels"}, len(body)
                future = front.dispatcher.submit(ticket, langs[0], body)
        except QueueFull:
            return 429, {"error": "too many pages waiting"}, 0
        except Unavailable:
            return 503, {"error": "helper unavailable"}, length
        try:
            # Bounded: a page never holds its request thread longer than a worker start plus one op.
            return 200, future.result(timeout=front.op_timeout + front.connect_timeout), length
        except FutureTimeout:
            return 503, {"error": "helper unavailable"}, length
        except Refused:
            return 422, {"error": "the helper could not read this page"}, length
        except Unavailable:
            return 503, {"error": "helper unavailable"}, length

    def _reply(self, status, payload):
        data = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if status == 401:
                self.send_header("WWW-Authenticate", "Bearer")
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            self.close_connection = True


class FrontEnd:
    def __init__(self, cfg: Config, launch: Launch = default_launch, *, clock=time.monotonic,
                 patch_wait_s: float = PATCH_WAIT_S, connect_timeout: float = 60.0, op_timeout: float = 600.0,
                 drain_s: float = DRAIN_S):
        self._family, self._address = _bind_address(cfg.listen_host, cfg.listen_port)  # Before anything is made.
        self.cfg = cfg
        self.patch_wait_s = patch_wait_s
        self.connect_timeout, self.op_timeout, self.drain_s = connect_timeout, op_timeout, drain_s
        self.lifecycle = Lifecycle(cfg, launch, connect_timeout=connect_timeout, op_timeout=op_timeout)
        self.store = PageStore(clock=clock)
        self.dispatcher = Dispatcher(self.lifecycle, self.store)
        self.control_path = run_dir(cfg) / "control.sock"
        self._http = None
        self._threads = []
        self._stopping = threading.Event()
        self._control_bound = None

    @property
    def http_address(self):
        return self._http.server_address[:2]

    def start(self) -> None:
        self._http = _Server(self._family, self._address, self)
        listener = self._bind_control()
        self.dispatcher.start()
        for target, args in ((self._http.serve_forever, (POLL_S,)), (self._control_loop, (listener,))):
            thread = threading.Thread(target=target, args=args, daemon=True)
            thread.start()
            self._threads.append(thread)
        log.info("front end listening on port %d", self.http_address[1])

    def close(self) -> None:
        """Stop: new pages get 503 at once; step-2 work already taken finishes and its patches stay served for up
        to `drain_s` in all (under launchd's ExitTimeOut); then everything ends."""
        deadline = time.monotonic() + self.drain_s
        self.dispatcher.close(self.drain_s)  # The LAN listener stays up meanwhile, so patches can be fetched.
        while self.store.unfetched() and time.monotonic() < deadline:
            time.sleep(0.05)
        self._stopping.set()
        if self._http is not None:
            self._http.shutdown()
            self._http.server_close()
        for thread in self._threads:
            thread.join(THREAD_JOIN_S)
        self.dispatcher.close()
        self._remove_control()

    # Endpoints.

    def health(self) -> dict:
        return dict(state=self.lifecycle.state(), loaded_at=self.lifecycle.loaded_at,
                    pages_served=self.dispatcher.pages_served, version=__version__)

    def patches(self, page_id: str) -> tuple[int, dict]:
        entry = self.store.get(page_id) if _PAGE_ID.fullmatch(page_id) else None
        if entry is None:
            return 404, {"error": "unknown page"}
        if not entry.done.wait(self.patch_wait_s):
            return 504, {"error": "cleanup not done"}
        if entry.failed:
            return 404, {"error": "unknown page"}
        entry.fetched = True
        return 200, {"patches": [dict(region_id=p["region_id"], x=p["x"], y=p["y"], w=p["w"], h=p["h"],
                                      png=base64.b64encode(p["png"]).decode()) for p in entry.patches]}

    def status(self) -> dict:
        return dict(state=self.lifecycle.state(), pages_served=self.dispatcher.pages_served,
                    footprint_gb=self.lifecycle.footprint_gb)

    # Control socket.

    def _bind_control(self):
        path = self.control_path
        prepare_socket(path, expected=path)  # 0700 run folder; refuses a live or foreign socket.
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(str(path))
            self._control_bound = _identity(path.lstat())
            os.chmod(path, 0o600, follow_symlinks=False)
            listener.listen(4)
        except BaseException:
            listener.close()
            raise
        return listener

    def _control_loop(self, listener):
        # Polls the stop flag rather than being closed from another thread, which would leave accept blocked.
        with listener:
            while not self._stopping.is_set():
                if not select.select([listener], [], [], POLL_S)[0]:
                    continue
                try:
                    connection, _ = listener.accept()
                except OSError:
                    continue
                threading.Thread(target=self._control_connection, args=(connection,), daemon=True).start()

    def _control_connection(self, connection):
        with connection:
            try:
                if peer_uid(connection) != os.getuid():
                    return
            except (OSError, ValueError, struct.error):
                return
            connection.settimeout(30)
            try:
                with connection.makefile("rb") as stream:
                    while line := stream.readline(_CONTROL_LINE + 1):
                        if len(line) > _CONTROL_LINE:
                            return
                        reply = self._control(line)
                        connection.sendall(json.dumps(reply, allow_nan=False).encode() + b"\n")
            except OSError:
                return

    def _control(self, line: bytes) -> dict:
        try:
            op = json.loads(line).get("op")
        except (ValueError, AttributeError):
            return {"error": "bad request"}
        if op == "status":
            return self.status()
        if op == "unload":
            self.dispatcher.unload()
            return {"ok": True}
        return {"error": "unknown op"}

    def _remove_control(self):
        if self._control_bound is None:
            return
        try:
            info = self.control_path.lstat()
        except FileNotFoundError:
            return
        if stat.S_ISSOCK(info.st_mode) and _identity(info) == self._control_bound:
            self.control_path.unlink()
        self._control_bound = None


def control_call(path: Path, op: str, timeout: float = 30.0) -> dict:
    """One control request, for the menu bar app."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(str(path))
        client.sendall(json.dumps({"op": op}).encode() + b"\n")
        with client.makefile("rb") as stream:
            line = stream.readline(_CONTROL_LINE + 1)
    if not line:
        raise ConnectionError("control socket closed without a reply")
    return json.loads(line)


def main(argv=None):
    parser = argparse.ArgumentParser(description="vision-helper front end")
    parser.add_argument("--root", type=Path, default=os.environ.get("VISION_ROOT"))
    args = parser.parse_args(argv)
    if args.root is None:
        parser.error("--root or VISION_ROOT is required")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    front = FrontEnd(config_from_root(args.root, os.environ))
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda signum, frame: stop.set())
    front.start()
    try:
        while not stop.wait(MAIN_POLL_S):
            pass
    finally:
        front.close()  # Ends the model worker too.


if __name__ == "__main__":
    main()
