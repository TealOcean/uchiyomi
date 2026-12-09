"""Chain boundaries use synthetic pages, fake transports and fake child processes only."""
import base64
import builtins
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from vbench import rle, sets


@pytest.fixture(autouse=True)
def private_ray_temp(tmp_path, monkeypatch):
    temporary = tmp_path / 'sessions'
    monkeypatch.setenv('RAY_TMPDIR', str(temporary))
    return temporary


def test_footprint_sums_only_root_or_ray_temp(tmp_path, monkeypatch):
    from vbench import chain
    root = tmp_path / 'kit'
    monkeypatch.setenv('VISION_BENCH_ROOT', str(root))
    monkeypatch.setenv('RAY_TMPDIR', str(root / 'ray'))
    rows = {1: (0, 'S', f'python {root}/venv/worker'),
            2: (0, 'S', 'foreign ray'), 3: (0, 'S', f'raylet --temp={root}/ray')}
    seen = []
    monkeypatch.setattr(chain, 'physical_footprint', lambda pid: seen.append(pid) or pid * 2**30)
    assert chain.sample_footprint('loaded', list_processes=lambda: rows) == dict(sample='loaded', gb=4., pids=[1, 3])
    assert seen == [1, 3]


def test_inpaint_failure_preserves_chosen_tier(tmp_path, monkeypatch):
    from vbench import inpaint, read
    monkeypatch.setenv('VISION_BENCH_ROOT', str(tmp_path))
    monkeypatch.setattr(sets, 'REPO_ROOT', tmp_path / 'checkout')
    monkeypatch.setattr(read, 'footprint', lambda *a, **kw: 0)
    Image.new('RGB', (20, 20), 'white').save(tmp_path / 'p.png')
    Image.new('RGB', (20, 20), 'white').save(tmp_path / 'p.en.jpg')
    mask = np.zeros((20, 20), bool)
    mask[8:12, 8:12] = True
    row = dict(page='p.png', W=20, H=20, regions=[dict(cls='text', box=[8, 8, 12, 12], mask_rle=rle.encode(mask))])
    crop = sets.Crop('c1', 'f-bj1', 'caption', 'plain', '', 'p.png', (8, 8, 12, 12), tmp_path / 'unused')
    monkeypatch.setattr(inpaint, 'tier', lambda *args: 'lama')
    def fail(): raise RuntimeError('fake model loading failure')
    monkeypatch.setattr(inpaint.lama, 'load', fail)
    inpaint.run([crop], [row], tmp_path, tmp_path, tmp_path / 'out')
    result = json.loads((tmp_path / 'out/inpaint.jsonl').read_text().splitlines()[0])
    assert result['tier'] == 'lama' and result['error'] == 'RuntimeError'


def test_layout_stage_uses_shared_runner_and_times_page(scene, monkeypatch):
    from vbench import helper
    page, row = scene
    seen = []
    monkeypatch.setattr(helper.layout, 'get_runner', lambda route: seen.append(route) or (lambda tensor: (1, 2, 3)))
    monkeypatch.setattr(helper.layout, 'preprocess', lambda image: ('tensor', image.size))
    monkeypatch.setattr(helper.layout, 'postprocess', lambda *args: row['regions'])
    for route in helper.ROUTES:
        actual, seconds = helper.LayoutStage(route)(page)
        assert actual == row and seconds >= 0
    assert seen == list(helper.ROUTES)


def test_cleanup_reads_ray_ports_and_reports_without_killing(tmp_path, monkeypatch, capsys):
    from vbench import cleanup
    (tmp_path / '.vision-bench-root').touch()
    temporary = tmp_path / 'sessions'
    temporary.mkdir(mode=0o700)
    (temporary / '.vision-bench-ray').touch()
    (temporary / 'ports.txt').write_text('12345\n')
    monkeypatch.setenv('VISION_BENCH_ROOT', str(tmp_path))
    monkeypatch.setattr(cleanup, 'matching', lambda root: set())
    monkeypatch.setattr(cleanup, 'listening', lambda port: port == 12345)
    monkeypatch.setattr(sys, 'argv', ['cleanup'])
    cleanup.main()
    assert '12345' in capsys.readouterr().out
    assert tmp_path.is_dir()


@pytest.fixture
def scene(tmp_path):
    page = tmp_path / 'p.png'
    Image.new('RGB', (120, 80), 'white').save(page)
    def region(cls, box):
        mask = np.zeros((80, 120), bool)
        x0, y0, x1, y1 = box
        mask[y0:y1, x0:x1] = True
        return dict(cls=cls, box=box, mask_rle=rle.encode(mask))
    row = dict(W=120, H=80, regions=[region('bubble', [0, 0, 50, 50]),
        region('text', [10, 10, 20, 20]), region('text', [70, 10, 80, 20]),
        region('text', [80, 30, 90, 40]), region('onomatopoeia', [100, 60, 110, 70])])
    return page, row


def test_caption_selection_and_reader_batching(scene, monkeypatch):
    from vbench import helper, readers
    page, row = scene
    batches = []
    reader = SimpleNamespace(batch_size=2, load=lambda: None,
                             read=lambda images: batches.append([i.size for i in images]) or ['text'] * len(images))
    monkeypatch.setattr(readers, 'get', lambda name: reader)
    assert helper.text_regions(row) == row['regions'][1:4]
    assert helper.captions(row) == row['regions'][2:4]
    result = helper.ReaderStage('mocr-ar')(str(page), row)
    assert result['n_text'] == 3 and result['read_s'] >= 0
    assert batches == [[(10, 10), (10, 10)], [(10, 10)]]
    cleaned = []
    monkeypatch.setattr(helper.lama, 'load', lambda: object())
    monkeypatch.setattr(helper, 'clean_window', lambda source, mask, get_lama: cleaned.append(mask) or ('flat', source))
    result = helper.CleanStage()(str(page), row)
    assert result['n_captions'] == 2 and result['tiers'] == {'flat': 2}
    assert len(cleaned) == 2
    # Selection still excludes SFX; mask construction must retain the original row.
    assert all(not mask[65, 105] for mask in cleaned)


@pytest.mark.parametrize('selected', ['flat', 'gradient', 'lama'])
def test_clean_window_preserves_unmasked_pixels(selected, monkeypatch):
    from vbench import inpaint
    source = np.full((20, 20, 3), 90, np.uint8)
    mask = np.zeros((20, 20), bool)
    mask[8:12, 8:12] = True
    source[mask] = 0
    monkeypatch.setattr(inpaint, 'tier', lambda image, mask: selected)
    monkeypatch.setitem(sys.modules, 'cv2', SimpleNamespace(INPAINT_TELEA=1, inpaint=lambda *args: np.full_like(source, 42)))
    calls = []
    def get_lama():
        calls.append(True)
        return lambda *args: np.full_like(source, 42)
    actual_tier, cleaned = inpaint.clean_window(source, mask, get_lama)
    assert actual_tier == selected
    np.testing.assert_array_equal(cleaned[~mask], source[~mask])
    assert np.all(cleaned[mask] == (90 if selected == 'flat' else 42))
    assert bool(calls) == (selected == 'lama')


def test_translating_request_and_rows_redact_transport_secrets(tmp_path, monkeypatch):
    from vbench.chain import TranslationLoad
    for name, value in [('URL', 'http://llm.invalid/v1'), ('KEY', 'secret-fixture-token'), ('MODEL', 'fixture'), ('TIMEOUT_S', '2')]:
        monkeypatch.setenv('BENCH_LLM_' + name, value)
    page = tmp_path / 'p.png'
    Image.new('RGB', (1800, 2400), 'white').save(page)
    calls = []
    def transport(request, timeout):
        calls.append((request, timeout))
        return BytesIO(json.dumps({'usage': {'prompt_tokens': 3, 'completion_tokens': 4}}).encode())
    client = TranslationLoad([page], {str(page): ['日本語', '次']}, tmp_path / 'llm.jsonl', transport=transport)
    client.request_once(0, page)
    request, timeout = calls[0]
    assert timeout == 2 and request.get_header('Authorization') == 'Bearer secret-fixture-token'
    body = json.loads(request.data)
    assert body['max_tokens'] == 1024 and body['temperature'] == 0
    assert 'chat_template_kwargs' not in body and 'thinking' not in body
    assert body['messages'][0]['role'] == 'system'
    content = body['messages'][1]['content']
    assert content[0]['text'] == '1. 日本語\n2. 次'
    with Image.open(BytesIO(base64.b64decode(content[1]['image_url']['url'].split(',')[1]))) as image:
        assert image.format == 'JPEG' and max(image.size) == 1024
    def failed(*args, **kwargs):
        raise ValueError('secret-fixture-token Authorization text')
    client.transport = failed
    client.request_once(1, page)
    rows = [json.loads(line) for line in client.out.read_text().splitlines()]
    assert set(rows[0]) == {'i', 'start_s', 'latency_s', 'status', 'prompt_tokens', 'completion_tokens', 'error'}
    assert rows[0]['prompt_tokens'] == 3 and rows[0]['completion_tokens'] == 4
    assert rows[1]['error'] == 'ValueError'
    serialized = json.dumps(rows)
    assert not any(value in serialized for value in ['secret-fixture-token', 'Authorization', 'Content-type', '日本語', 'llm.invalid'])


def test_translation_truths_uses_all_page_truths_and_refuses_ambiguity(tmp_path, monkeypatch):
    from vbench.chain import translation_truths
    monkeypatch.setenv('BENCH_SET_DIR', str(tmp_path))
    crops = [SimpleNamespace(set='f-bj1', page='book/p.png', truth='日本語', kind='caption'),
             SimpleNamespace(set='f-bj1', page='book/p.png', truth='ドン', kind='sfx'),
             SimpleNamespace(set='f-bj1', page='book/q.png', truth='別', kind='speech')]
    monkeypatch.setattr(sets, 'load', lambda path: crops)
    assert translation_truths([Path('p.png')]) == {'p.png': ['日本語', 'ドン']}
    crops.append(SimpleNamespace(set='f-bj1', page='other/p.png', truth='別', kind='caption'))
    with pytest.raises(ValueError, match='exactly one'):
        translation_truths([Path('p.png')])


def test_translation_thread_sends_serial_requests_and_stops(tmp_path, monkeypatch):
    from vbench.chain import TranslationLoad
    for name, value in [('URL', 'http://llm.invalid/v1'), ('KEY', 'fixture'), ('MODEL', 'fixture')]:
        monkeypatch.setenv('BENCH_LLM_' + name, value)
    page = tmp_path / 'p.png'
    Image.new('RGB', (10, 10), 'white').save(page)
    calls = []
    def transport(request, timeout):
        calls.append(request)
        if len(calls) == 2:
            client.stop_event.set()
        return BytesIO(b'{}')
    client = TranslationLoad([page], {str(page): ['一']}, tmp_path / 'rows.jsonl', transport=transport)
    client.start()
    client.thread.join(timeout=2)
    client.stop()
    assert not client.thread.is_alive() and len(calls) == 2
    assert [json.loads(line)['i'] for line in client.out.read_text().splitlines()] == [0, 1]


def test_imports_do_not_import_ray_torch_or_cv2(monkeypatch):
    import importlib
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        assert name.split('.')[0] not in {'ray', 'torch', 'cv2'}
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    for name in ('vbench.helper', 'vbench.chain'):
        importlib.reload(importlib.import_module(name))


def test_run_order_cold_repeats_and_finally(tmp_path, monkeypatch):
    from vbench import chain
    monkeypatch.setenv('VISION_BENCH_ROOT', str(tmp_path))
    monkeypatch.setattr(sets, 'REPO_ROOT', tmp_path / 'checkout')
    events = []
    memory_rows = [dict(footprint_gb=3., peak_footprint_gb=7., mps_allocated_gb=1.25, mps_driver_gb=2.5),
                   dict(footprint_gb=None, peak_footprint_gb=None, mps_allocated_gb=None, mps_driver_gb=None)]
    class Helper:
        def __init__(self, *args): self.n = 0
        def request(self, page):
            events.append(('page', page.name))
            self.n += 1
            loads = [dict(stage='layout', load_s=.5, footprint_gb=1.)] if self.n == 1 else []
            return dict(layout_s=1., read_s=2., clean_s=3., n_text=0, n_captions=0, tiers={}, loads=loads,
                        **memory_rows[(self.n - 1) % 2]), self.n != 2
        def wait_cold(self, timeout):
            assert timeout == 120
            events.append('cold')
        def stop(self): events.append('helper.stop')
    monkeypatch.setattr(chain, 'HelperClient', Helper)
    monkeypatch.setattr(chain, 'sample_footprint', lambda name: events.append(name) or dict(sample=name, gb=0., pids=[]))
    monkeypatch.setattr(chain.time, 'sleep', lambda seconds: events.append(('sleep', seconds)))
    chain.run([Path('p1.png'), Path('p2.png')], tmp_path / 'out', 'mocr-ar', 60, 'idle', 'torch-mps-compiled', 2)
    rows = [json.loads(line) for line in (tmp_path / 'out/chain-torch-mps-compiled-idle.jsonl').read_text().splitlines()]
    assert [r['cold'] for r in rows if 'page' in r] == [True, False, True, True]
    for i, row in enumerate(r for r in rows if 'page' in r):
        assert {key: row[key] for key in memory_rows[0]} == memory_rows[i % 2]
    assert [r for r in rows if r.get('sample', '').startswith('load:')] == [dict(sample='load:layout', load_s=.5, gb=1.)]
    assert all('loads' not in r for r in rows)
    assert events == ['start', ('page', 'p1.png'), ('page', 'p2.png'), 'loaded', ('sleep', 70), 'idle',
                      'cold', ('page', 'p1.png'), 'cold', ('page', 'p1.png'), 'helper.stop']
    def fail(*args): raise RuntimeError('fake failure')
    monkeypatch.setattr(Helper, 'request', fail)
    with pytest.raises(RuntimeError):
        chain.run([Path('p1.png')], tmp_path / 'out', 'mocr-ar', 60, 'idle', 'coreml-gpu-fp32')
    assert events[-1] == 'helper.stop'


def test_run_translation_load_covers_pages_idle_and_cold(tmp_path, monkeypatch):
    from vbench import chain
    monkeypatch.setenv('VISION_BENCH_ROOT', str(tmp_path))
    monkeypatch.setattr(sets, 'REPO_ROOT', tmp_path / 'checkout')
    events = []
    class Load:
        def __init__(self, *args): pass
        def start(self): events.append('load.start')
        def stop(self): events.append('load.stop')
    class Helper:
        def __init__(self, *args): pass
        def request(self, page):
            events.append('page')
            return dict(layout_s=0., read_s=0., clean_s=0., n_text=0, n_captions=0, tiers={}, loads=[]), True
        def wait_cold(self, timeout): events.append('cold')
        def stop(self): events.append('helper.stop')
    monkeypatch.setattr(chain, 'HelperClient', Helper)
    monkeypatch.setattr(chain, 'translation_truths', lambda pages: {})
    monkeypatch.setattr(chain, 'TranslationLoad', Load)
    monkeypatch.setattr(chain, 'sample_footprint', lambda name: dict(sample=name, gb=0., pids=[]))
    monkeypatch.setattr(chain.time, 'sleep', lambda seconds: events.append('idle'))
    chain.run([Path('p.png')], tmp_path / 'out', 'mocr-ar', 0, 'translating', 'coreml-gpu-fp32', 1)
    assert events == ['load.start', 'page', 'idle', 'cold', 'page', 'helper.stop', 'load.stop']
    def fail(self):
        events.append('helper.stop')
        raise RuntimeError('teardown failure')
    monkeypatch.setattr(Helper, 'stop', fail)
    with pytest.raises(RuntimeError):
        chain.run([Path('p.png')], tmp_path / 'out', 'mocr-ar', 0, 'translating', 'coreml-gpu-fp32', 0)
    assert events[-2:] == ['helper.stop', 'load.stop']


def test_footprint_includes_all_driver_descendants_once(tmp_path, monkeypatch):
    from vbench import chain
    root = tmp_path / 'kit'
    monkeypatch.setenv('VISION_BENCH_ROOT', str(root))
    monkeypatch.setattr(chain.os, 'getpid', lambda: 10)
    rows = {13: (12, 'S', 'ray::ServeReplica:vision-bench:lama'),
            12: (11, 'S', 'ray::worker'), 11: (10, 'S', f'python {root}/worker'),
            10: (1, 'S', 'driver'), 20: (1, 'S', f'raylet {root}/ray'),
            21: (1, 'S', 'foreign ray'), 22: (21, 'S', 'foreign child'),
            30: (31, 'S', 'unrelated cycle'), 31: (30, 'S', 'unrelated cycle')}
    seen = []
    monkeypatch.setattr(chain, 'physical_footprint', lambda pid: seen.append(pid) or 2**30)
    assert chain.sample_footprint('loaded', lambda: rows) == dict(sample='loaded', gb=4., pids=[11, 12, 13, 20])
    assert seen == [11, 12, 13, 20]


def test_clean_stage_reuses_task5_row_mask_and_window(scene, monkeypatch):
    from vbench import helper, inpaint
    page, row = scene
    # Overlapping SFX extends beyond the caption; filtering it changes timed work.
    mask = np.zeros((80, 120), bool)
    mask[12:18, 75:105] = True
    row['regions'][-1] = dict(cls='onomatopoeia', box=[75, 12, 105, 18], mask_rle=rle.encode(mask))
    expected = []
    for region in helper.captions(row):
        full = inpaint.caption_mask(row, region['box'], row['W'], row['H'])
        x0, y0, x1, y1 = inpaint._window(row, region['box'], full)
        expected.append(full[y0:y1, x0:x1])
    seen_rows, cleaned = [], []
    def caption_mask(actual, *args):
        seen_rows.append(actual)
        return inpaint.caption_mask(actual, *args)
    def window(actual, *args):
        seen_rows.append(actual)
        return inpaint._window(actual, *args)
    monkeypatch.setattr(helper, 'caption_mask', caption_mask)
    monkeypatch.setattr(helper, '_window', window)
    monkeypatch.setattr(helper.lama, 'load', lambda: object())
    monkeypatch.setattr(helper, 'clean_window', lambda source, mask, get: cleaned.append(mask.copy()) or ('flat', source))
    result = helper.CleanStage()(page, row)
    assert result['n_captions'] == 2
    assert all(actual is row for actual in seen_rows)
    for actual, wanted in zip(cleaned, expected, strict=True):
        np.testing.assert_array_equal(actual, wanted)
    assert cleaned[0][15, 100]  # SFX participates in the overlapping caption mask.


@pytest.mark.skipif(sys.platform != 'darwin', reason='default inventory uses macOS libproc')
@pytest.mark.parametrize('route', ['torch-mps-compiled', 'coreml-gpu-fp32'])
def test_run_never_spawns_except_injected_helper(tmp_path, monkeypatch, no_process_starts, route):
    from vbench import chain
    monkeypatch.setenv('VISION_BENCH_ROOT', str(tmp_path))
    monkeypatch.setattr(sets, 'REPO_ROOT', tmp_path / 'checkout')
    monkeypatch.setattr(chain, 'physical_footprint', lambda pid: 0)
    monkeypatch.setattr(chain.time, 'sleep', lambda seconds: None)
    launches, clients = [], []
    child = SimpleNamespace(poll=lambda: 0)
    def launch(args):
        launches.append(args)
        child.poll = lambda: None
        return child
    class Connection:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def sendall(self, data): assert json.loads(data)['page'].endswith('p.png')
        def makefile(self, mode):
            return BytesIO(b'{"layout_s":0,"read_s":0,"clean_s":0,"loads":[]}\n')
    real_client = chain.HelperClient
    def factory(*args):
        client = real_client(*args, launcher=launch)
        # Real request, wait_cold and default inventory; only transport is fake.
        def connect():
            if client.process is None or client.process.poll() is not None:
                raise FileNotFoundError()
            child.poll = lambda: 0
            return Connection()
        monkeypatch.setattr(client, '_connect', connect)
        clients.append(client)
        return client
    monkeypatch.setattr(chain, 'HelperClient', factory)
    chain.run([tmp_path / 'p.png'], tmp_path / 'out', 'hayai', 0, 'idle', route, 1)
    rows = [json.loads(line) for line in (tmp_path / f'out/chain-{route}-idle.jsonl').read_text().splitlines()]
    assert [r['cold'] for r in rows if 'page' in r] == [True, True]
    assert [r['sample'] for r in rows if 'sample' in r] == ['start', 'loaded', 'idle']
    assert len(launches) == 2 and len(clients) == 1
    assert all(args[1:3] == ['-m', 'vbench.helper'] for args in launches)
