"""One lazy model process, reached only over a private local Unix socket."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import signal
import socket
import stat
import struct
import sys
import time
import json

import numpy as np
from PIL import Image

from . import lama, layout, readers
from .fetch import bench_root
from .footprint import footprint as physical_footprint
from .inpaint import caption_mask, clean_window, _window

ROUTES = ('torch-mps-compiled', 'coreml-gpu-fp32')
LOCAL_READERS = tuple(name for name in readers.NAMES if name != 'qwen')


def socket_path():
    return bench_root() / 'run' / 'helper.sock'


def ensure_run(run):
    """Create only an absent directory; never follow or repair an existing entry."""
    run = Path(run)
    try:
        info = run.lstat()
    except FileNotFoundError:
        try:
            run.mkdir(mode=0o700)
        except FileExistsError:
            return ensure_run(run)
        os.chmod(run, 0o700, follow_symlinks=False)
        info = run.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError('refusing run: must be a directory, not a symlink or file')
    if info.st_uid != os.getuid():
        raise ValueError('refusing run: directory belongs to another uid')
    if stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError('refusing run: directory mode must be 0700')


def _identity(info):
    return info.st_dev, info.st_ino


def prepare_socket(path, expected=None):
    """Refuse unsafe/live entries. Only an owned, connection-refused socket is stale.

    `expected` is the only path accepted; by default the bench's VISION_BENCH_ROOT/run/helper.sock.
    """
    path = Path(path)
    length = len(os.fsencode(path))
    if length > 103:
        raise ValueError(f'helper socket path is {length} bytes; maximum is 103')
    if expected is None:
        if path != socket_path():
            raise ValueError('socket must be VISION_BENCH_ROOT/run/helper.sock')
    elif path != Path(expected):
        raise ValueError(f'socket must be {Path(expected).name} at its expected path')
    name = path.name
    ensure_run(path.parent)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
        raise ValueError(f'refusing {name}: must be a socket owned by this uid')
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        try:
            probe.connect(str(path))
        except ConnectionRefusedError:
            # A path swapped during the probe must never be unlinked.
            current = path.lstat()
            if (_identity(current) != _identity(info) or not stat.S_ISSOCK(current.st_mode)
                    or current.st_uid != os.getuid()):
                raise ValueError(f'refusing {name}: changed during stale check')
            path.unlink()
            return
    raise ValueError(f'refusing {name}: a live helper is listening')


def peer_uid(connection):
    """Fail closed when the OS cannot authenticate a local Unix peer."""
    if hasattr(connection, 'getpeereid'):
        return connection.getpeereid()[0]
    if hasattr(os, 'getpeereid'):
        return os.getpeereid(connection.fileno())[0]
    if sys.platform == 'darwin':
        # Darwin xucred: uint32 version, uid_t uid, short ngroups, gid_t[16]
        # (with alignment padding); LOCAL_PEERCRED returns 76 bytes.
        data = connection.getsockopt(getattr(socket, 'SOL_LOCAL', 0),
                                     getattr(socket, 'LOCAL_PEERCRED', 1), 76)
        version, uid = struct.unpack_from('=II', data)
        if version != 0:
            raise OSError('unsupported peer credentials')
        return uid
    if hasattr(socket, 'SO_PEERCRED'):
        _, uid, _ = struct.unpack('=iii', connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        return uid
    raise OSError('peer uid lookup unavailable')


def serve(path, processor, idle_s):
    """One request per connection, processed serially; no runtime loaded at listen."""
    if not math.isfinite(idle_s) or idle_s < 0:
        raise ValueError('idle time must be finite and nonnegative')
    path = Path(path)
    prepare_socket(path)
    bound = None
    previous = {}
    def terminated(signum, frame):
        raise SystemExit(128 + signum)
    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.getsignal(signum)
            signal.signal(signum, terminated)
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
                    connection.settimeout(max(0.001, deadline - time.monotonic()))
                    try:
                        with connection.makefile('rb') as stream:
                            line = stream.readline()
                        if not line:
                            continue
                        request = json.loads(line)
                        page = request.get('page') if isinstance(request, dict) else None
                        if not line.endswith(b'\n') or not isinstance(page, str) or not Path(page).is_absolute():
                            raise ValueError('page must be an absolute path')
                        result = processor(page)
                    except socket.timeout:
                        continue
                    except Exception as error:
                        result = {'error': type(error).__name__}
                    deadline = time.monotonic() + idle_s
                    try:
                        connection.sendall(json.dumps(result, allow_nan=False).encode() + b'\n')
                    except (BrokenPipeError, ConnectionResetError, socket.timeout):
                        pass
    finally:
        try:
            if bound is not None:
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    pass
                else:
                    if stat.S_ISSOCK(info.st_mode) and _identity(info) == bound:
                        path.unlink()
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)


class PageProcessor:
    def __init__(self, reader, route):
        if reader not in LOCAL_READERS or route not in ROUTES:
            raise ValueError('invalid local helper reader or route')
        self.reader_name, self.route = reader, route
        self.stages = None
        self.loads = []

    def __call__(self, page):
        if self.stages is None:
            stages, loads = [], []
            for name, factory, args in [('layout', LayoutStage, (self.route,)),
                                        ('reader', ReaderStage, (self.reader_name,)),
                                        ('lama', CleanStage, ())]:
                start = time.perf_counter()
                stages.append(factory(*args))
                seconds = time.perf_counter() - start
                gb = physical_footprint(os.getpid()) / 2**30
                if not math.isfinite(gb):
                    raise RuntimeError('helper physical footprint unavailable')
                loads.append(dict(stage=name, load_s=seconds, footprint_gb=gb))
            self.stages, self.loads = stages, loads
        layout_stage, reader_stage, clean_stage = self.stages
        row, layout_s = layout_stage(page)
        result = dict(layout_s=layout_s, **reader_stage(page, row), **clean_stage(page, row), loads=self.loads)
        gb = physical_footprint(os.getpid()) / 2**30
        peak_gb = physical_footprint(os.getpid(), peak=True) / 2**30
        result.update(footprint_gb=gb if math.isfinite(gb) else None,
                      peak_footprint_gb=peak_gb if math.isfinite(peak_gb) else None,
                      mps_allocated_gb=None, mps_driver_gb=None)
        # Observe an existing runtime only; memory reporting must never import Torch.
        torch = sys.modules.get('torch')
        if torch is not None and torch.backends.mps.is_available():
            result['mps_allocated_gb'] = torch.mps.current_allocated_memory() / 2**30
            result['mps_driver_gb'] = torch.mps.driver_allocated_memory() / 2**30
        self.loads = []
        return result


def text_regions(row):
    return [region for region in row['regions'] if region['cls'] == 'text']


def captions(row):
    bubbles = [r['box'] for r in row['regions'] if r['cls'] == 'bubble']
    result = []
    for region in text_regions(row):
        x0, y0, x1, y1 = region['box']
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if not any(left <= cx < right and top <= cy < bottom for left, top, right, bottom in bubbles):
            result.append(region)
    return result


class LayoutStage:
    def __init__(self, route):
        self.predict = layout.get_runner(route)

    def __call__(self, path):
        start = time.perf_counter()
        with Image.open(path) as image:
            tensor, resized = layout.preprocess(image)
            regions = layout.postprocess(*self.predict(tensor), image.size, resized)
            row = dict(W=image.width, H=image.height, regions=regions)
        return row, time.perf_counter() - start


class ReaderStage:
    def __init__(self, name):
        self.reader = readers.get(name)
        self.reader.load()

    def __call__(self, path, row):
        start = time.perf_counter()
        regions = text_regions(row)
        with Image.open(path) as page:
            size = self.reader.batch_size
            for offset in range(0, len(regions), size):
                crops = [page.crop(r['box']).convert('RGB') for r in regions[offset:offset + size]]
                self.reader.read(crops)  # Discard copyrighted readings.
        return dict(read_s=time.perf_counter() - start, n_text=len(regions))


class CleanStage:
    def __init__(self):
        self.runner = lama.load()

    def __call__(self, path, row):
        start = time.perf_counter()
        selected = captions(row)
        tiers = {}
        with Image.open(path) as page:
            image = np.array(page.convert('RGB'))
        for region in selected:
            mask = caption_mask(row, region['box'], row['W'], row['H'])
            if not mask.any():
                tiers['none'] = tiers.get('none', 0) + 1
                continue
            x0, y0, x1, y1 = _window(row, region['box'], mask)
            tier, _ = clean_window(image[y0:y1, x0:x1], mask[y0:y1, x0:x1], lambda: self.runner)
            tiers[tier] = tiers.get(tier, 0) + 1
        return dict(clean_s=time.perf_counter() - start, n_captions=len(selected), tiers=tiers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', type=Path, required=True)
    parser.add_argument('--reader', choices=LOCAL_READERS, required=True)
    parser.add_argument('--route', choices=ROUTES, required=True)
    parser.add_argument('--idle-s', type=float, required=True)
    args = parser.parse_args()
    serve(args.socket, PageProcessor(args.reader, args.route), args.idle_s)


if __name__ == '__main__':
    main()
