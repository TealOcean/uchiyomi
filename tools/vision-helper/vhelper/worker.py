"""Model worker: layout, reader and LaMa behind a private Unix socket, exiting when idle.

The front end starts it on demand (`python -m vhelper.worker --socket ROOT/run/worker.sock --idle-s N`) and talks
to it with frames (`vhelper.frames`), one op per frame, many frames per connection:

- `{op: 'load'}` -> `{ok: true}` once the models are loaded (nothing to do when they already are); it never touches
  a page. The front end sends it before every `read`, so a failure here is known to be the helper's, not the page's.
- `{op: 'read', page_id, lang}` + image bytes -> `{width, height, count}` + the regions as a JSON array in the body
  (each a `regions.Region` plus `text`; a sound effect's text is ''). Masks can outgrow the 64 KiB header, so the
  regions travel in the body.
- `{op: 'clean', page_id}` -> `{patches: [{region_id, x, y, w, h, size}]}` + the patches' PNGs concatenated in that
  order, each `size` bytes: RGBA, alpha the caption's ink, cut to the ink's bounding box.
- `{op: 'drop', page_id}` -> `{}`; `{op: 'stats'}` -> `{footprint_gb, pages, held}` (pages read since start,
  pages held now).
- Any failure -> `{error: <exception type name>}`: never a message, which could carry page content. A failure that
  comes from the page itself (it won't decode, is over the pixel limit, has an unsupported language or format, or its
  reply is too big to frame) adds `page: true`: retrying that page won't help. Without `page` (a model that fails to
  load, a Torch/MPS runtime error, anything unexpected) the worker is at fault, and the front end replaces it.

Pages are held in memory only, until `drop` (or until MAX_HELD newer pages push them out); nothing is written to
disk. Torch's MPS cache is emptied after every op.
"""
from __future__ import annotations

import os

# The Hub library reads this when imported (through the kit's fetch module): weights load offline only.
os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
from collections import OrderedDict
from collections.abc import Callable
import io
import json
import math
from pathlib import Path
import re
import signal
import socket
import stat
import struct
import sys
import time
from typing import Protocol

import numpy as np
from PIL import Image

from vbench import layout, rle
from vbench.footprint import footprint as physical_footprint
from vbench.helper import _identity, peer_uid, prepare_socket
from vbench.inpaint import _window, clean_window
from vbench.readers import Reader

from .frames import FrameError, recv_frame, send_frame
from .regions import assemble

LAYOUT_ROUTE = "torch-mps-compiled"
READER = "hayai"
LANGS = ("ja", "zh", "ko", "en")
RTL_LANGS = ("ja", "zh")
FORMATS = ("JPEG", "PNG", "WEBP")
MAX_PIXELS = 40_000_000
MAX_HELD = 16
_PAGE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


class Models(Protocol):
    """Model loaders, so tests can inject fakes and never import Torch."""

    def layout_runner(self) -> Callable: ...  # tensor -> (boxes, logits, masks), as vbench.layout.get_runner

    def reader(self) -> Reader: ...  # loaded

    def lama(self) -> Callable: ...  # (image, mask) -> image, as vbench.lama.load

    def empty_cache(self) -> None: ...


class RealModels:
    """The benchmark's routes. Torch is imported only inside these methods, by the kit's loaders."""

    def layout_runner(self):
        return layout.get_runner(LAYOUT_ROUTE)

    def reader(self):
        from vbench import readers
        reader = readers.get(READER)
        reader.load()
        return reader

    def lama(self):
        from vbench import lama
        return lama.load()

    def empty_cache(self):
        # Only a runtime already loaded has a cache; never import Torch just to empty it.
        torch = sys.modules.get("torch")
        if torch is not None and torch.backends.mps.is_available():
            torch.mps.empty_cache()


class PageError(Exception):
    """The page itself can't be read; carries only the cause's type name, never a message."""

    def __init__(self, name: str):
        super().__init__(name)
        self.name = name


def _decode(body: bytes) -> Image.Image:
    """Any failure here comes from the page's bytes, so it is a PageError."""
    try:
        if not body:
            raise ValueError("empty page")
        image = Image.open(io.BytesIO(body), formats=FORMATS)
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("page over the pixel limit")
        return image.convert("RGB")
    except Exception as error:
        raise PageError(type(error).__name__) from error


class Worker:
    def __init__(self, models: Models):
        self.models = models
        self.stages = None
        self.pages: OrderedDict[str, dict] = OrderedDict()
        self.served = 0

    def handle(self, header: dict, body: bytes) -> tuple[dict, bytes]:
        try:
            op = header.get("op")
            if op == "load":
                self._load()
                return {"ok": True}, b""
            if op == "read":
                return self._read(header, body)
            if op == "clean":
                return self._clean(header)
            if op == "drop":
                self.pages.pop(self._page_id(header), None)
                return {}, b""
            if op == "stats":
                gb = physical_footprint(os.getpid()) / 2**30
                return {"footprint_gb": gb if math.isfinite(gb) else None, "pages": self.served,
                        "held": len(self.pages)}, b""
            raise ValueError("unknown op")
        except PageError as error:
            return {"error": error.name, "page": True}, b""
        except Exception as error:
            return {"error": type(error).__name__}, b""
        finally:
            self.models.empty_cache()

    @staticmethod
    def _page_id(header):
        page_id = header.get("page_id")
        if not isinstance(page_id, str) or not _PAGE_ID.fullmatch(page_id):
            raise ValueError("invalid page id")
        return page_id

    def _load(self):
        # Order as the kit's helper: layout, reader, LaMa.
        if self.stages is None:
            predict = self.models.layout_runner()
            reader = self.models.reader()
            lama_runner = self.models.lama()
            self.stages = predict, reader, lama_runner
        return self.stages

    def _read(self, header, body):
        page_id = self._page_id(header)
        lang = header.get("lang")
        if lang not in LANGS:
            raise PageError("ValueError")  # Unsupported language.
        # Refused before this op loads anything; but the front end sends `load` first, so a page it sends is checked
        # only after the models have loaded.
        image = _decode(body)
        predict, reader, _ = self._load()
        tensor, resized = layout.preprocess(image)
        rows = layout.postprocess(*predict(tensor), image.size, resized)
        page = np.asarray(image)
        regions = assemble(rows, page, rtl=lang in RTL_LANGS)

        crops = [(index, box) for index, region in enumerate(regions) if region["cls"] != "sfx"
                 for box in region["blocks"]]
        readings = [[] for _ in regions]
        for offset in range(0, len(crops), reader.batch_size):
            batch = crops[offset:offset + reader.batch_size]
            texts = reader.read([image.crop(box) for _, box in batch])
            if len(texts) != len(batch):
                raise RuntimeError("reader returned the wrong number of readings")
            for (index, _), text in zip(batch, texts):
                readings[index].append(text)
        joiner = "" if lang in RTL_LANGS else " "
        result = [dict(region, text=joiner.join(readings[index])) for index, region in enumerate(regions)]

        self.pages.pop(page_id, None)
        self.pages[page_id] = dict(page=page, rows=rows, regions=regions)
        while len(self.pages) > MAX_HELD:
            self.pages.popitem(last=False)
        self.served += 1
        data = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
        return {"width": image.width, "height": image.height, "count": len(result)}, data

    def _clean(self, header):
        held = self.pages[self._page_id(header)]
        page, row = held["page"], dict(regions=held["rows"])
        _, _, lama_runner = self._load()
        items, pngs = [], []
        for region in held["regions"]:
            if region["cls"] != "caption":
                continue
            mask = rle.decode(region["ink"])
            if not mask.any():
                continue  # Tier 'none': nothing of its own to erase.
            x0, y0, x1, y1 = _window(row, region["box"], mask)
            local = mask[y0:y1, x0:x1]
            _, cleaned = clean_window(page[y0:y1, x0:x1], local, lambda: lama_runner)
            ys, xs = np.nonzero(local)
            top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            rgba = np.dstack((cleaned[top:bottom, left:right],
                              np.where(local[top:bottom, left:right], 255, 0).astype(np.uint8)))
            buffer = io.BytesIO()
            Image.fromarray(rgba).save(buffer, format="PNG")
            pngs.append(buffer.getvalue())
            items.append(dict(region_id=region["id"], x=int(x0 + left), y=int(y0 + top), w=int(right - left),
                              h=int(bottom - top), size=len(pngs[-1])))
        return {"patches": items}, b"".join(pngs)


def _check_path(path: Path) -> Path:
    if not path.is_absolute() or path.name != "worker.sock" or path.parent.name != "run":
        raise ValueError("worker socket must be an absolute ROOT/run/worker.sock")
    return path


def _converse(connection, worker, deadline, idle_s):
    """Serve one connection's frames; returns the new deadline, or None once idle time runs out."""
    while True:
        connection.settimeout(max(0.001, deadline - time.monotonic()))
        try:
            header, body = recv_frame(connection)
        except socket.timeout:
            return None
        except EOFError:
            return deadline
        except FrameError:
            # The stream can't be resynchronised: answer with the type only, then close.
            try:
                send_frame(connection, {"error": "FrameError"})
            except OSError:
                pass
            return deadline
        except OSError:
            return deadline
        reply, data = worker.handle(header, body)
        deadline = time.monotonic() + idle_s
        try:
            try:
                send_frame(connection, reply, data)
            except FrameError:  # The reply outgrew a frame: this page's, so retrying it won't help.
                send_frame(connection, {"error": "FrameError", "page": True})
        except OSError:
            return deadline


def serve(path, worker: Worker, idle_s: float) -> None:
    """Listen at ROOT/run/worker.sock until `idle_s` passes with no op; the socket is removed on every exit."""
    if not math.isfinite(idle_s) or idle_s < 0:
        raise ValueError("idle time must be finite and nonnegative")
    path = _check_path(Path(path))
    prepare_socket(path, expected=path)
    bound = None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(path))
            bound = _identity(path.lstat())
            os.chmod(path, 0o600, follow_symlinks=False)
            listener.listen(1)
            deadline = time.monotonic() + idle_s
            while (remaining := deadline - time.monotonic()) > 0:
                listener.settimeout(remaining)
                try:
                    connection, _ = listener.accept()
                except socket.timeout:
                    break
                with connection:
                    try:
                        if peer_uid(connection) != os.getuid():
                            continue
                    except (OSError, ValueError, struct.error):
                        continue
                    deadline = _converse(connection, worker, deadline, idle_s)
                    if deadline is None:
                        break
    finally:
        if bound is not None:
            try:
                info = path.lstat()
            except FileNotFoundError:
                pass
            else:
                if stat.S_ISSOCK(info.st_mode) and _identity(info) == bound:
                    path.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description="vision-helper model worker")
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--idle-s", type=float, required=True)
    args = parser.parse_args(argv)

    def terminated(signum, frame):
        raise SystemExit(128 + signum)
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, terminated)  # So serve's cleanup runs and removes the socket.
    serve(args.socket, Worker(RealModels()), args.idle_s)


if __name__ == "__main__":
    main()
