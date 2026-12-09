"""Measure cold/warm/idle Serve chains, optionally during serial translation load."""
import argparse
import base64
from io import BytesIO
import json
import math
import os
from pathlib import Path
import threading
import time
from urllib.request import Request, urlopen

from PIL import Image

from . import readers, sets
from .cleanup import processes as list_processes
from .fetch import bench_root
from .footprint import footprint as physical_footprint
from .ray_temp import ray_temp_dir
from .serve_app import ROUTES, build, start_ray, update_ports

APP_NAME = 'vision-bench'
TRANSLATION_PROMPT = ('Translate the numbered Japanese lines into English. '
                      'Use the page image for context and preserve the line numbers.')


def wait_cold(app_name, timeout_s, list_processes=list_processes, poll_s=1):
    """Require every replica (including ingress) to disappear before cold timing."""
    if timeout_s < 0 or poll_s <= 0:
        raise ValueError('invalid cold wait timeout or poll interval')
    deadline = time.monotonic() + timeout_s
    marker = f'ServeReplica:{app_name}:'
    while any(marker in command for _, _, command in list_processes().values()):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Serve replicas did not scale to zero')
        time.sleep(min(poll_s, remaining))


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
    # Ray replaces replica command lines with titles that omit both paths.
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
    if load not in ('idle', 'translating') or route not in ROUTES or reader not in readers.NAMES:
        raise ValueError('invalid chain load, route or reader')
    if idle_s < 0 or cold_repeats < 0:
        raise ValueError('idle time and cold repeats must be nonnegative')
    pages = [Path(page).resolve() for page in pages]
    if not pages or len({p.name for p in pages}) != len(pages):
        raise ValueError('provide pages with unique basenames')
    out = sets.private_output(out)
    root = bench_root()
    out.mkdir(parents=True, exist_ok=True)
    client = (TranslationLoad(pages, translation_truths(pages), out / f'chain-{route}-translating-llm.jsonl')
              if load == 'translating' else None)
    ray = serve = None
    try:
        ray, serve = start_ray(root)
        app = build(reader, idle_s, route)
        handle = serve.run(app, name=APP_NAME, route_prefix=None)
        with (out / f'chain-{route}-{load}.jsonl').open('w') as stream:
            def write(row):
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()

            def page_row(page, cold):
                start = time.perf_counter()
                result = handle.remote(str(page)).result()
                total_s = time.perf_counter() - start
                write(dict(page=page.name, cold=cold, total_s=total_s, **result))
                update_ports(ray, root)

            write(sample_footprint('ray_up'))
            if client:
                client.start()
            for i, page in enumerate(pages):
                page_row(page, i == 0)
            write(sample_footprint('loaded'))
            time.sleep(idle_s + 10)
            write(sample_footprint('idle'))
            for _ in range(cold_repeats):
                wait_cold(APP_NAME, idle_s + 60)
                page_row(pages[0], True)
    finally:
        try:
            if client:
                client.stop()
        finally:
            # Receiving start_ray's result proves this call owns the instance.
            if ray is not None and ray.is_initialized():
                try:
                    update_ports(ray, root)
                finally:
                    try:
                        if ray.is_initialized():
                            serve.shutdown()
                    finally:
                        if ray.is_initialized():
                            ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--route', choices=ROUTES, required=True)
    parser.add_argument('--reader', choices=readers.NAMES, required=True)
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
