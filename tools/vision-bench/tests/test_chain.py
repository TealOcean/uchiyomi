"""Chain boundaries use synthetic pages, fake transports and fake Ray only."""
import asyncio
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


@pytest.fixture
def clock(monkeypatch):
    from vbench import chain
    now = [0.]
    monkeypatch.setattr(chain.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(chain.time, 'sleep', lambda seconds: now.__setitem__(0, now[0] + seconds))
    return now


def test_wait_cold_two_polls_then_empty(clock):
    from vbench.chain import wait_cold
    rows = iter([{1: (0, 'S', 'ray::ServeReplica:bench:layout')}] * 2 + [{}])
    wait_cold('bench', 5, list_processes=lambda: next(rows))
    assert clock[0] == 2


def test_wait_cold_timeout_and_app_boundary(clock):
    from vbench.chain import wait_cold
    wait_cold('bench', 0, list_processes=lambda: {2: (0, 'S', 'ServeReplica:bench-other:layout')})
    with pytest.raises(TimeoutError):
        wait_cold('bench', 2, list_processes=lambda: {1: (0, 'S', 'ServeReplica:bench:page')})
    assert clock[0] == 2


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


def test_ray_settings_guards(tmp_path):
    from vbench.serve_app import ray_settings
    config = ray_settings(tmp_path)
    assert config['env']['RAY_USAGE_STATS_ENABLED'] == '0'
    assert config['env']['RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER'] == '0'
    assert config['env']['RAY_TMPDIR'] == str(tmp_path / 'sessions')
    assert config['init']['include_dashboard'] is False
    assert config['init']['_node_ip_address'] == '127.0.0.1'
    assert config['init']['dashboard_host'] == '127.0.0.1'
    assert config['init']['address'] == 'local'
    assert config['init']['_temp_dir'] == str(Path(config['env']['RAY_TMPDIR']) / 'ray')
    assert config['serve']['proxy_location'] == 'Disabled'


def test_socket_guard_length_and_refusal_before_ray_import(tmp_path, monkeypatch):
    from vbench import serve_app
    root = tmp_path / 'kit'
    temporary = tmp_path / ('x' * 100)
    monkeypatch.setenv('RAY_TMPDIR', str(temporary))
    config = serve_app.ray_settings(root)
    expected = temporary / 'ray' / f'session_2000-01-01_00-00-00_000000_{__import__("os").getpid()}' / 'sockets/plasma_store'
    assert config['socket_bytes'] == len(str(expected).encode())
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        assert name != 'ray', 'Ray imported before socket guard'
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    with pytest.raises(ValueError, match=f"{config['socket_bytes']}.*103"):
        serve_app.start_ray(root)


def test_record_ports_includes_agents_workers_ranges_and_accumulates(tmp_path):
    from vbench.serve_app import record_ports
    info = dict(gcs_address='127.0.0.1:10001', node_manager_port=10002, object_manager_port=10003,
                metrics_export_port=10004, metrics_agent_port=10005, dashboard_agent_listen_port=10006,
                runtime_env_agent_port=10007, min_worker_port=10010, max_worker_port=10012,
                worker_ports=[10020])
    temporary = tmp_path / 'sessions'
    record_ports(temporary, info)
    record_ports(temporary, {'worker_ports': [10021]})
    assert {int(v) for v in (temporary / 'ports.txt').read_text().splitlines()} == set(range(10001, 10008)) | {10010, 10011, 10012, 10020, 10021}


def test_update_ports_uses_installed_ray_accessor_contract(tmp_path, monkeypatch):
    from vbench.serve_app import update_ports
    node = SimpleNamespace(address_info={'gcs_address': '127.0.0.1:10001'}, node_id='local',
        node_manager_port=10002, metrics_agent_port=10003, runtime_env_agent_port=10004,
        _ray_params=SimpleNamespace(min_worker_port=0, max_worker_port=0, worker_port_list=None))
    accessor = SimpleNamespace(get_worker_table=lambda: [b'worker'])
    # 2.61 exposes _connect_and_get_accessor(), not global_state_accessor.
    state = SimpleNamespace(state=SimpleNamespace(_connect_and_get_accessor=lambda: accessor))
    monkeypatch.setitem(sys.modules, 'ray._private', SimpleNamespace(state=state, worker=SimpleNamespace(_global_node=node)))
    decoder = SimpleNamespace(FromString=lambda record: SimpleNamespace(worker_address=SimpleNamespace(port=10006)))
    monkeypatch.setitem(sys.modules, 'ray.core.generated.gcs_pb2', SimpleNamespace(WorkerTableData=decoder))
    monkeypatch.setitem(sys.modules, 'ray.autoscaler._private.constants', SimpleNamespace(AUTOSCALER_METRIC_PORT=10007))
    monkeypatch.setitem(sys.modules, 'ray.dashboard.consts', SimpleNamespace(DASHBOARD_METRIC_PORT=10008))
    ray = SimpleNamespace(nodes=lambda: [dict(NodeID='foreign', ObjectManagerPort=20000),
                                         dict(NodeID='local', ObjectManagerPort=10005)])
    update_ports(ray, tmp_path)
    assert not (tmp_path / 'ray').exists()
    assert (tmp_path / 'sessions/ports.txt').read_text().splitlines() == [str(v) for v in range(10001, 10009)]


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
    from vbench import serve_app
    page, row = scene
    seen = []
    monkeypatch.setattr(serve_app.layout, 'get_runner', lambda route: seen.append(route) or (lambda tensor: (1, 2, 3)))
    monkeypatch.setattr(serve_app.layout, 'preprocess', lambda image: ('tensor', image.size))
    monkeypatch.setattr(serve_app.layout, 'postprocess', lambda *args: row['regions'])
    for route in serve_app.ROUTES:
        actual, seconds = serve_app.LayoutStage(route)(page)
        assert actual == row and seconds >= 0
    assert seen == list(serve_app.ROUTES)


def test_build_wiring_with_fake_deployments(monkeypatch):
    from vbench import serve_app
    nodes = {}
    class Deployment:
        def __init__(self, cls, options):
            self.cls, self.options = cls, options
        def bind(self, *args):
            node = SimpleNamespace(deployment=self, args=args)
            nodes[self.options['name']] = node
            return node
    fake = SimpleNamespace(deployment=lambda **options: lambda cls: Deployment(cls, options))
    monkeypatch.setitem(sys.modules, 'ray', SimpleNamespace(serve=fake))
    app = serve_app.build('mocr-ar', 27, 'coreml-gpu-fp32')
    assert app == nodes['page']
    assert app.args == (nodes['layout'], nodes['reader'], nodes['lama'])
    assert nodes['layout'].args == ('coreml-gpu-fp32',) and nodes['reader'].args == ('mocr-ar',)
    for node in nodes.values():
        options = node.deployment.options
        assert options['autoscaling_config'] == dict(min_replicas=0, max_replicas=1, initial_replicas=0,
                                                     downscale_to_zero_delay_s=27)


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
    from vbench import serve_app, readers
    page, row = scene
    batches = []
    reader = SimpleNamespace(batch_size=2, load=lambda: None,
                             read=lambda images: batches.append([i.size for i in images]) or ['text'] * len(images))
    monkeypatch.setattr(readers, 'get', lambda name: reader)
    assert serve_app.text_regions(row) == row['regions'][1:4]
    assert serve_app.captions(row) == row['regions'][2:4]
    result = serve_app.ReaderStage('mocr-ar')(str(page), row)
    assert result['n_text'] == 3 and result['read_s'] >= 0
    assert batches == [[(10, 10), (10, 10)], [(10, 10)]]
    cleaned = []
    monkeypatch.setattr(serve_app.lama, 'load', lambda: object())
    monkeypatch.setattr(serve_app, 'clean_window', lambda source, mask, get_lama: cleaned.append(mask) or ('flat', source))
    result = serve_app.CleanStage()(str(page), row)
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


def test_page_ingress_passes_only_path_and_rows(scene):
    from vbench.serve_app import PageStage
    page, row = scene
    seen = []
    class Handle:
        def __init__(self, value): self.value = value
        async def remote(self, *args):
            seen.append(args)
            return self.value
    app = PageStage(Handle((row, .1)), Handle(dict(read_s=.2, n_text=3)),
                    Handle(dict(clean_s=.3, n_captions=2, tiers={'flat': 2})))
    assert asyncio.run(app(str(page))) == dict(layout_s=.1, read_s=.2, clean_s=.3, n_text=3,
                                              n_captions=2, tiers={'flat': 2})
    assert seen == [(str(page),), (str(page), row), (str(page), row)]


def test_build_options_from_deployment_objects_no_init(monkeypatch):
    ray = pytest.importorskip('ray')
    from ray import serve
    from vbench.serve_app import build
    monkeypatch.setattr(ray, 'init', lambda **kwargs: pytest.fail('must not initialize Ray'))
    app = build('mocr-ar', 17, 'torch-mps-compiled')
    assert isinstance(app, serve.Application)
    deployments = [app._bound_deployment, *(child._bound_deployment for child in app._bound_deployment.init_args)]
    assert {d.name for d in deployments} == {'layout', 'reader', 'lama', 'page'}
    for deployment in deployments:
        config = deployment._deployment_config.autoscaling_config
        assert (config.min_replicas, config.max_replicas, config.initial_replicas) == (0, 1, 0)
        assert config.downscale_to_zero_delay_s == 17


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
    for name in ('vbench.serve_app', 'vbench.chain'):
        importlib.reload(importlib.import_module(name))


def test_run_order_cold_repeats_and_finally(tmp_path, monkeypatch):
    from vbench import chain
    monkeypatch.setenv('VISION_BENCH_ROOT', str(tmp_path))
    monkeypatch.setattr(sets, 'REPO_ROOT', tmp_path / 'checkout')
    events = []
    class Response:
        def result(self):
            return dict(layout_s=1., read_s=2., clean_s=3., n_text=0, n_captions=0, tiers={})
    handle = SimpleNamespace(remote=lambda path: events.append(('page', Path(path).name)) or Response())
    serve = SimpleNamespace(start=lambda **kw: events.append('serve.start'), run=lambda *a, **kw: handle,
                            shutdown=lambda: events.append('serve.shutdown'))
    ray = SimpleNamespace(is_initialized=lambda: True, shutdown=lambda: events.append('ray.shutdown'))
    monkeypatch.setattr(chain, 'start_ray', lambda root: (ray, serve))
    monkeypatch.setattr(chain, 'build', lambda *args: object())
    monkeypatch.setattr(chain, 'update_ports', lambda ray, root: None)
    monkeypatch.setattr(chain, 'sample_footprint', lambda name: events.append(name) or dict(sample=name, gb=0., pids=[]))
    monkeypatch.setattr(chain, 'wait_cold', lambda *args: events.append('cold'))
    monkeypatch.setattr(chain.time, 'sleep', lambda seconds: events.append(('sleep', seconds)))
    chain.run([Path('p1.png'), Path('p2.png')], tmp_path / 'out', 'mocr-ar', 60, 'idle', 'torch-mps-compiled', 2)
    rows = [json.loads(line) for line in (tmp_path / 'out/chain-torch-mps-compiled-idle.jsonl').read_text().splitlines()]
    assert [r['cold'] for r in rows if 'page' in r] == [True, False, True, True]
    assert events == ['ray_up', ('page', 'p1.png'), ('page', 'p2.png'), 'loaded', ('sleep', 70), 'idle',
                      'cold', ('page', 'p1.png'), 'cold', ('page', 'p1.png'), 'serve.shutdown', 'ray.shutdown']
    def fail(*args): raise RuntimeError('fake failure')
    monkeypatch.setattr(chain, 'build', fail)
    with pytest.raises(RuntimeError):
        chain.run([Path('p1.png')], tmp_path / 'out', 'mocr-ar', 60, 'idle', 'coreml-gpu-fp32')
    assert events[-2:] == ['serve.shutdown', 'ray.shutdown']


def test_run_translation_load_covers_pages_idle_and_cold(tmp_path, monkeypatch):
    from vbench import chain
    monkeypatch.setenv('VISION_BENCH_ROOT', str(tmp_path))
    monkeypatch.setattr(sets, 'REPO_ROOT', tmp_path / 'checkout')
    events = []
    class Client:
        def __init__(self, *args): pass
        def start(self): events.append('load.start')
        def stop(self): events.append('load.stop')
    class Response:
        def result(self): return dict(layout_s=0., read_s=0., clean_s=0., n_text=0, n_captions=0, tiers={})
    handle = SimpleNamespace(remote=lambda path: events.append('page') or Response())
    ray = SimpleNamespace(is_initialized=lambda: True, shutdown=lambda: events.append('ray.shutdown'))
    serve = SimpleNamespace(run=lambda *a, **kw: handle, shutdown=lambda: events.append('serve.shutdown'))
    monkeypatch.setattr(chain, 'start_ray', lambda root: (ray, serve))
    monkeypatch.setattr(chain, 'build', lambda *args: object())
    monkeypatch.setattr(chain, 'update_ports', lambda *args: None)
    monkeypatch.setattr(chain, 'translation_truths', lambda pages: {})
    monkeypatch.setattr(chain, 'TranslationLoad', Client)
    monkeypatch.setattr(chain, 'sample_footprint', lambda name: dict(sample=name, gb=0., pids=[]))
    monkeypatch.setattr(chain.time, 'sleep', lambda seconds: events.append('idle'))
    monkeypatch.setattr(chain, 'wait_cold', lambda *args: events.append('cold'))
    chain.run([Path('p.png')], tmp_path / 'out', 'mocr-ar', 0, 'translating', 'coreml-gpu-fp32', 1)
    assert events == ['load.start', 'page', 'idle', 'cold', 'page', 'load.stop', 'serve.shutdown', 'ray.shutdown']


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
    from vbench import serve_app, inpaint
    page, row = scene
    # Overlapping SFX extends beyond the caption; filtering it changes timed work.
    mask = np.zeros((80, 120), bool)
    mask[12:18, 75:105] = True
    row['regions'][-1] = dict(cls='onomatopoeia', box=[75, 12, 105, 18], mask_rle=rle.encode(mask))
    expected = []
    for region in serve_app.captions(row):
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
    monkeypatch.setattr(serve_app, 'caption_mask', caption_mask)
    monkeypatch.setattr(serve_app, '_window', window)
    monkeypatch.setattr(serve_app.lama, 'load', lambda: object())
    monkeypatch.setattr(serve_app, 'clean_window', lambda source, mask, get: cleaned.append(mask.copy()) or ('flat', source))
    result = serve_app.CleanStage()(page, row)
    assert result['n_captions'] == 2
    assert all(actual is row for actual in seen_rows)
    for actual, wanted in zip(cleaned, expected, strict=True):
        np.testing.assert_array_equal(actual, wanted)
    assert cleaned[0][15, 100]  # SFX participates in the overlapping caption mask.


def test_start_ray_prepares_private_folder_before_fake_init(tmp_path, monkeypatch):
    from vbench import serve_app
    temporary = tmp_path / 'sessions'
    # Use a short synthetic path for the macOS socket guard, without real /tmp.
    monkeypatch.setattr(serve_app, 'ray_settings', lambda root: dict(
        env={'RAY_TMPDIR': str(temporary)}, init={'_temp_dir': str(temporary)},
        serve={'proxy_location': 'Disabled'}, socket_bytes=90))
    events = []
    def init(**config):
        assert temporary.stat().st_mode & 0o777 == 0o700
        assert (temporary / '.vision-bench-ray').is_file()
        events.append('init')
    serve = SimpleNamespace(start=lambda **kw: events.append('serve'), shutdown=lambda: None)
    ray = SimpleNamespace(init=init, is_initialized=lambda: False, shutdown=lambda: None, serve=serve,
        _raylet=SimpleNamespace(get_authentication_mode=lambda: 0, AuthenticationMode=SimpleNamespace(DISABLED=0)))
    monkeypatch.setitem(sys.modules, 'ray', ray)
    monkeypatch.setattr(serve_app, 'update_ports', lambda *args: None)
    monkeypatch.setenv('RAY_AUTH_MODE', 'disabled')
    assert serve_app.start_ray(tmp_path) == (ray, serve)
    assert events == ['init', 'serve']
