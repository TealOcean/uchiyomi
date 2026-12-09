"""Measure cold/warm/idle helper chains, optionally during serial translation load."""
import argparse
import base64
from io import BytesIO
import json
import math
import os
from pathlib import Path
import threading
import socket
import subprocess
import sys
import time
from urllib.request import Request, urlopen

from PIL import Image

from . import sets
from .procs import list_processes
from .fetch import bench_root
from .footprint import footprint as physical_footprint
from .ray_temp import ray_temp_dir
from .helper import ROUTES, LOCAL_READERS, socket_path, ensure_run

TRANSLATION_PROMPT = ('Translate the numbered Japanese lines into English. '
                      'Use the page image for context and preserve the line numbers.')


def launch_helper(args):
    """The chain's sole process start, replaceable by a fake launcher in tests."""
    return subprocess.Popen(args)


class HelperClient:
    """Reuse a listening helper; retain every child we start until it is reaped."""
    def __init__(self, reader, idle_s, route, *, launcher=None):
        self.reader, self.idle_s, self.route = reader, idle_s, route
        self.socket = socket_path()
        self.process = None
        self.launcher = launcher if launcher is not None else launch_helper

    def _connect(self):
        length = len(os.fsencode(self.socket))
        if length > 103:
            raise ValueError(f'helper socket path is {length} bytes; maximum is 103')
        ensure_run(self.socket.parent)
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            connection.settimeout(120)
            connection.connect(str(self.socket))
        except BaseException:
            connection.close()
            raise
        return connection

    def request(self, page):
        cold = False
        deadline = time.monotonic() + 120
        while True:
            try:
                connection = self._connect()
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if self.process is None or self.process.poll() is not None:
                    if cold:
                        raise RuntimeError(f'helper exited before its socket was ready (exit {self.process.poll()})') from None
                    self.process = self.launcher([
                        sys.executable, '-m', 'vbench.helper', '--socket', str(self.socket),
                        '--reader', self.reader, '--route', self.route, '--idle-s', str(self.idle_s)])
                    cold = True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('helper socket was not ready within 120 seconds') from None
                time.sleep(min(.1, remaining))
        with connection:
            connection.sendall(json.dumps({'page': str(Path(page).resolve())}).encode() + b'\n')
            with connection.makefile('rb') as stream:
                line = stream.readline()
            result = json.loads(line)
            if not line.endswith(b'\n') or not isinstance(result, dict):
                raise RuntimeError('invalid helper response')
        return result, cold

    def wait_cold(self, timeout_s, list_processes=list_processes, poll_s=1):
        if not math.isfinite(timeout_s) or timeout_s < 0 or poll_s <= 0:
            raise ValueError('invalid cold wait timeout or poll interval')
        deadline = time.monotonic() + timeout_s
        while True:
            exited = self.process is None or self.process.poll() is not None
            present = any('vbench.helper' in command for _, _, command in list_processes().values())
            if exited and not present and not os.path.lexists(self.socket):
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('helper did not exit and remove its socket before cold measurement')
            time.sleep(min(poll_s, remaining))

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.terminate()
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    self.process.kill()
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=10)


def sample_footprint(sample, list_processes=list_processes):
    root = bench_root()
    temporary = ray_temp_dir()
    rows = list_processes()
    children = {}
    for pid, (parent, _, _) in rows.items():
        children.setdefault(parent, []).append(pid)
    driver = os.getpid()
    descendants, pending = {driver}, [driver]
    while pending:
        for pid in children.get(pending.pop(), []):
            if pid not in descendants:
                descendants.add(pid)
                pending.append(pid)
    descendants.discard(driver)
    matched = {pid for pid, (_, _, command) in rows.items()
               if str(root) in command or str(temporary) in command}
    # Include descendants even when their command lines omit the kit root.
    pids = sorted(descendants | matched)
    # Physical footprint includes MPS/Metal allocations that RSS leaves out.
    total = sum(physical_footprint(pid) for pid in pids)
    if not math.isfinite(total):
        raise RuntimeError('physical footprint unavailable for a matching process')
    return dict(sample=sample, gb=total / 2**30, pids=pids)


class TranslationLoad:
    """Concurrency one; whitelist numeric results, never persist response text.

    No thinking override is sent: the server default applies. transport is
    injectable so unit tests never use the configured endpoint.
    """
    def __init__(self, pages, truths, out, transport=urlopen):
        values = {}
        for name in ('URL', 'KEY', 'MODEL'):
            value = os.environ.get('BENCH_LLM_' + name, '').strip()
            if not value:
                raise ValueError('BENCH_LLM_' + name + ' is required')
            values[name] = value
        self.url = values['URL'].rstrip('/')
        if not self.url.endswith('/chat/completions'):
            self.url += '/chat/completions'
        self.key, self.model = values['KEY'], values['MODEL']
        self.timeout = float(os.environ.get('BENCH_LLM_TIMEOUT_S', '60'))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('BENCH_LLM_TIMEOUT_S must be positive and finite')
        self.pages, self.truths, self.out = list(pages), truths, Path(out)
        self.transport = transport
        self.stop_event = threading.Event()
        self.thread = None
        self.origin = time.perf_counter()
        self.failure = None

    def request_once(self, i, page):
        start = time.perf_counter()
        row = dict(i=i, start_s=start - self.origin, latency_s=0., status='error',
                   prompt_tokens=None, completion_tokens=None, error=None)
        try:
            with Image.open(page) as image:
                image = image.convert('RGB')
                image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                data = BytesIO()
                image.save(data, format='JPEG')
            url = 'data:image/jpeg;base64,' + base64.b64encode(data.getvalue()).decode('ascii')
            lines = '\n'.join(f'{n}. {line}' for n, line in enumerate(self.truths[str(page)], 1))
            body = dict(model=self.model, temperature=0, max_tokens=1024,
                        messages=[dict(role='system', content=TRANSLATION_PROMPT),
                                  dict(role='user', content=[dict(type='text', text=lines),
                                       dict(type='image_url', image_url={'url': url})])])
            request = Request(self.url, data=json.dumps(body).encode(),
                              headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.key})
            with self.transport(request, timeout=self.timeout) as response:
                result = json.load(response)
                row['status'] = int(getattr(response, 'status', 200))
            usage = result.get('usage') or {}
            for key in ('prompt_tokens', 'completion_tokens'):
                value = usage.get(key)
                row[key] = value if type(value) is int and value >= 0 else None
        except Exception as error:
            # Exception messages may contain request headers or response content.
            row['error'] = type(error).__name__
        row['latency_s'] = time.perf_counter() - start
        with self.out.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')

    def _loop(self):
        try:
            i = 0
            while not self.stop_event.is_set():
                self.request_once(i, self.pages[i % len(self.pages)])
                i += 1
        except Exception as error:
            # A failed result-file write must reach the caller, with no raw text.
            self.failure = type(error).__name__

    def start(self):
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.out.write_text('')
        self.origin = time.perf_counter()
        self.thread = threading.Thread(target=self._loop, name='benchmark-translation', daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=self.timeout + 5)
            if self.thread.is_alive():
                raise TimeoutError('translation request did not finish within its timeout')
        if self.failure:
            raise RuntimeError('translation load failed: ' + self.failure)


def translation_truths(pages):
    value = os.environ.get('BENCH_SET_DIR', '').strip()
    if not value:
        raise ValueError('--set-dir or BENCH_SET_DIR is required for translating load')
    crops = [crop for crop in sets.load(Path(value)) if crop.set.startswith('f-')]
    truths = {}
    for page in pages:
        # crops.jsonl stores page paths relative to the original page folder.
        # Basename fallback is safe only when it identifies one manifest page.
        matches = {c.page for c in crops if c.page and Path(c.page).name == page.name}
        if len(matches) != 1:
            raise ValueError('page must identify exactly one F-set manifest page')
        name = next(iter(matches))
        lines = [c.truth for c in crops if c.page == name]
        if not lines:
            raise ValueError('page has no F-set Japanese truths')
        truths[str(page)] = lines
    return truths


def run(pages, out, reader, idle_s, load, route, cold_repeats=3):
    if load not in ('idle', 'translating') or route not in ROUTES or reader not in LOCAL_READERS:
        raise ValueError('invalid chain load, route or reader')
    if not math.isfinite(idle_s) or idle_s < 0 or cold_repeats < 0:
        raise ValueError('idle time and cold repeats must be nonnegative')
    pages = [Path(page).resolve() for page in pages]
    if not pages or len({p.name for p in pages}) != len(pages):
        raise ValueError('provide pages with unique basenames')
    out = sets.private_output(out)
    out.mkdir(parents=True, exist_ok=True)
    client = (TranslationLoad(pages, translation_truths(pages), out / f'chain-{route}-translating-llm.jsonl')
              if load == 'translating' else None)
    helper = HelperClient(reader, idle_s, route)
    try:
        with (out / f'chain-{route}-{load}.jsonl').open('w') as stream:
            def write(row):
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()

            def page_row(page):
                start = time.perf_counter()
                result, cold = helper.request(page)
                total_s = time.perf_counter() - start
                loads = result.pop('loads', [])
                write(dict(page=page.name, cold=cold, total_s=total_s, **result))
                for row in loads:
                    write(dict(sample='load:' + row['stage'], load_s=row['load_s'], gb=row['footprint_gb']))

            write(sample_footprint('start'))
            if client:
                client.start()
            for page in pages:
                page_row(page)
            write(sample_footprint('loaded'))
            time.sleep(idle_s + 10)
            write(sample_footprint('idle'))
            for _ in range(cold_repeats):
                helper.wait_cold(idle_s + 60)
                page_row(pages[0])
    finally:
        try:
            helper.stop()
        finally:
            if client:
                client.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--route', choices=ROUTES, required=True)
    parser.add_argument('--reader', choices=LOCAL_READERS, required=True)
    parser.add_argument('--idle-s', type=int, default=60)
    parser.add_argument('--load', choices=('idle', 'translating'), default='idle')
    parser.add_argument('--cold-repeats', type=int, default=3)
    parser.add_argument('--set-dir', type=Path)
    parser.add_argument('pages', type=Path, nargs='+')
    args = parser.parse_args()
    if args.set_dir is not None:
        os.environ['BENCH_SET_DIR'] = str(args.set_dir)
    run(args.pages, args.out, args.reader, args.idle_s, args.load, args.route, args.cold_repeats)


if __name__ == '__main__':
    main()
