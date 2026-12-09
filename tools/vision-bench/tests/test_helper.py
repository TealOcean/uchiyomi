"""Helper guards and lifecycle, with fake sockets and models only."""
from io import BytesIO
import builtins
import json
import os
from pathlib import Path
import signal
import socket
import stat
import struct
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def helper():
    from vbench import helper
    return helper


@pytest.mark.parametrize('kind', ['symlink', 'file', 'mode', 'owner'])
def test_run_guard_refuses_without_writes(helper, tmp_path, monkeypatch, kind):
    run = tmp_path / 'run'
    if kind == 'symlink':
        (tmp_path / 'target').mkdir()
        run.symlink_to(tmp_path / 'target')
    elif kind == 'file':
        run.write_text('keep')
    else:
        run.mkdir(mode=0o700)
        if kind == 'mode':
            run.chmod(0o755)
        else:
            uid = os.getuid()
            monkeypatch.setattr(helper.os, 'getuid', lambda: uid + 1)
    before = {p: p.lstat() for p in tmp_path.rglob('*')}
    with pytest.raises(ValueError, match='run'):
        helper.ensure_run(run)
    assert {p: p.lstat() for p in tmp_path.rglob('*')} == before


def test_run_created_0700_even_under_umask(helper, tmp_path):
    previous = os.umask(0o777)
    try:
        helper.ensure_run(tmp_path / 'run')
    finally:
        os.umask(previous)
    assert stat.S_IMODE((tmp_path / 'run').lstat().st_mode) == 0o700
    helper.ensure_run(tmp_path / 'run')


def test_long_or_nonstandard_socket_refused_before_creation(helper, tmp_path, monkeypatch):
    root = tmp_path / ('x' * 104)
    monkeypatch.setenv('VISION_BENCH_ROOT', str(root))
    with pytest.raises(ValueError, match='103'):
        helper.prepare_socket(root / 'run/helper.sock')
    assert not root.exists()
    monkeypatch.setenv('VISION_BENCH_ROOT', str(tmp_path))
    with pytest.raises(ValueError, match='helper.sock'):
        helper.prepare_socket(tmp_path / 'elsewhere.sock')
    assert not (tmp_path / 'run').exists()


def test_expected_socket_path_replaces_the_bench_default(helper, tmp_path, monkeypatch):
    monkeypatch.delenv('VISION_BENCH_ROOT', raising=False)
    monkeypatch.setattr(helper.os, 'fsencode', lambda value: b'short-fixture')
    expected = tmp_path / 'run/worker.sock'
    with pytest.raises(ValueError, match='worker.sock'):
        helper.prepare_socket(tmp_path / 'run/other.sock', expected=expected)
    with pytest.raises(ValueError, match='worker.sock'):
        helper.prepare_socket(tmp_path / 'run/helper.sock', expected=expected)
    assert not (tmp_path / 'run').exists()
    helper.prepare_socket(expected, expected=expected)  # No VISION_BENCH_ROOT needed.
    assert stat.S_IMODE((tmp_path / 'run').lstat().st_mode) == 0o700
    (tmp_path / 'run/worker.sock').write_text('keep')
    with pytest.raises(ValueError, match='refusing worker.sock'):
        helper.prepare_socket(expected, expected=str(expected))
    assert (tmp_path / 'run/worker.sock').read_text() == 'keep'


@pytest.fixture
def transport(helper, tmp_path, monkeypatch):
    """Model only AF_UNIX syscalls; filesystem guards and serve loop stay real."""
    monkeypatch.setenv('VISION_BENCH_ROOT', str(tmp_path))
    path = tmp_path / 'run/helper.sock'
    # Synthetic pytest roots can exceed macOS's actual limit. Length is tested
    # separately; this fixture isolates the transport from that independent guard.
    monkeypatch.setattr(helper, 'socket_path', lambda: path)
    monkeypatch.setattr(helper.os, 'fsencode', lambda value: b'short-fixture')
    now, events, accepts = [0.], [], []
    entry = [None]
    original_lstat, original_unlink = Path.lstat, Path.unlink
    def lstat(p, *args, **kwargs):
        if p == path and entry[0] is not None:
            return entry[0]
        return original_lstat(p, *args, **kwargs)
    def unlink(p, *args, **kwargs):
        if p == path:
            events.append('unlink')
            entry[0] = None
        else:
            original_unlink(p, *args, **kwargs)
    monkeypatch.setattr(Path, 'lstat', lstat)
    monkeypatch.setattr(Path, 'unlink', unlink)
    original_chmod = helper.os.chmod
    def chmod(p, mode, **kwargs):
        if Path(p) == path:
            events.append(('chmod', mode))
        else:
            original_chmod(p, mode, **kwargs)
    monkeypatch.setattr(helper.os, 'chmod', chmod)
    monkeypatch.setattr(helper.time, 'monotonic', lambda: now[0])
    handlers = {}
    monkeypatch.setattr(helper.signal, 'getsignal', lambda signum: signal.SIG_DFL)
    monkeypatch.setattr(helper.signal, 'signal', lambda signum, handler: handlers.__setitem__(signum, handler))
    class Socket:
        def __enter__(self): return self
        def __exit__(self, *args): self.close()
        def close(self): events.append('close')
        def connect(self, address):
            events.append('connect')
            if state.live:
                return
            if state.connect_error:
                raise state.connect_error
            raise ConnectionRefusedError()
        def bind(self, address):
            assert address == str(path)
            events.append('bind')
            entry[0] = SimpleNamespace(st_mode=stat.S_IFSOCK | 0o600, st_uid=os.getuid(), st_ino=2, st_dev=1)
        def listen(self, *args): events.append('listen')
        def settimeout(self, seconds): self.timeout = seconds
        def accept(self):
            if accepts:
                delay, action = accepts.pop(0)
                now[0] += delay
                if isinstance(action, BaseException): raise action
                if callable(action): return action()
                return action, None
            now[0] += self.timeout
            raise socket.timeout()
    def factory(family, kind):
        assert family == socket.AF_UNIX and kind == socket.SOCK_STREAM
        return Socket()
    monkeypatch.setattr(helper.socket, 'socket', factory)
    state = SimpleNamespace(path=path, now=now, events=events, accepts=accepts,
                            entry=entry, live=False, connect_error=None, handlers=handlers)
    return state


def test_stale_socket_replaced_but_live_and_unowned_paths_kept(helper, transport):
    t = transport
    helper.ensure_run(t.path.parent)
    t.entry[0] = SimpleNamespace(st_mode=stat.S_IFSOCK, st_uid=os.getuid(), st_ino=1, st_dev=1)
    helper.prepare_socket(t.path)
    assert t.events.count('unlink') == 1
    for mode, uid, live in [(stat.S_IFREG, os.getuid(), False),
                            (stat.S_IFLNK, os.getuid(), False),
                            (stat.S_IFSOCK, os.getuid()+1, False),
                            (stat.S_IFSOCK, os.getuid(), True)]:
        t.entry[0] = SimpleNamespace(st_mode=mode, st_uid=uid, st_ino=3, st_dev=1)
        t.live = live
        with pytest.raises(ValueError): helper.prepare_socket(t.path)
        assert t.entry[0].st_ino == 3
    assert t.events.count('unlink') == 1
    t.live = False
    t.connect_error = PermissionError('unreadable')
    with pytest.raises(PermissionError): helper.prepare_socket(t.path)
    assert t.events.count('unlink') == 1


class Connection:
    def __init__(self, payload=b'{"page":"/synthetic/page.png"}\n'):
        self.input = BytesIO(payload)
        self.output, self.closed = b'', False
    def __enter__(self): return self
    def __exit__(self, *args): self.closed = True
    def settimeout(self, seconds): pass
    def makefile(self, *args): return self.input
    def sendall(self, value): self.output += value


@pytest.mark.parametrize('exit_kind', ['idle', 'term', 'exception', 'chmod'])
def test_server_unlinks_on_every_exit_and_chmods_after_bind(helper, transport, monkeypatch, exit_kind):
    t = transport
    if exit_kind == 'term':
        t.accepts.append((1, lambda: t.handlers[signal.SIGTERM](signal.SIGTERM, None)))
    elif exit_kind == 'exception':
        t.accepts.append((1, RuntimeError('fake accept failure')))
    elif exit_kind == 'chmod':
        original = helper.os.chmod
        def fail(p, mode, **kwargs):
            if Path(p) == t.path: raise RuntimeError('fake chmod failure')
            original(p, mode, **kwargs)
        monkeypatch.setattr(helper.os, 'chmod', fail)
    processor = lambda page: pytest.fail('must not load models on startup')
    if exit_kind in ('exception', 'chmod'):
        with pytest.raises(RuntimeError): helper.serve(t.path, processor, 5)
    elif exit_kind == 'term':
        with pytest.raises(SystemExit): helper.serve(t.path, processor, 5)
    else:
        helper.serve(t.path, processor, 5)
        assert t.now[0] == 5
    assert t.entry[0] is None and t.events.count('unlink') == 1
    if exit_kind != 'chmod':
        i = t.events.index('bind')
        assert t.events[i+1] == ('chmod', 0o600)


def test_request_resets_idle_and_errors_are_type_only(helper, transport, monkeypatch):
    first, second, third = Connection(), Connection(b'{"page":"relative"}\n'), Connection()
    transport.accepts.extend([(4, first), (4, second), (4, third)])
    monkeypatch.setattr(helper, 'peer_uid', lambda connection: os.getuid())
    pages = []
    def process(page):
        pages.append(page)
        if len(pages) == 2: raise RuntimeError('private failure details')
        return {'loads': []}
    helper.serve(transport.path, process, 5)
    assert transport.now[0] == 17
    assert pages == ['/synthetic/page.png'] * 2
    assert json.loads(first.output) == {'loads': []}
    assert json.loads(second.output) == {'error': 'ValueError'}
    assert json.loads(third.output) == {'error': 'RuntimeError'}
    assert all(c.closed for c in (first, second, third))


@pytest.mark.parametrize('lookup_error', [False, True])
def test_other_uid_or_failed_credentials_closed_unanswered(helper, transport, monkeypatch, lookup_error):
    connection = Connection()
    transport.accepts.append((1, connection))
    def credentials(connection):
        if lookup_error: raise OSError('unknown uid')
        return os.getuid()+1
    monkeypatch.setattr(helper, 'peer_uid', credentials)
    helper.serve(transport.path, lambda page: pytest.fail('unauthorized request'), 5)
    assert connection.closed and connection.output == b''
    assert transport.now[0] == 5


def test_macos_peer_credential_lookup(helper, monkeypatch):
    monkeypatch.setattr(helper.sys, 'platform', 'darwin')
    seen = []
    def getsockopt(level, option, size):
        seen.append((level, option, size))
        return struct.pack('=II', 0, 1234) + bytes(68)
    assert helper.peer_uid(SimpleNamespace(getsockopt=getsockopt)) == 1234
    assert seen == [(getattr(socket, 'SOL_LOCAL', 0), getattr(socket, 'LOCAL_PEERCRED', 1), 76)]


def test_lazy_order_load_measurements_only_first_response(helper, tmp_path, monkeypatch):
    events = []
    def footprint(pid, *, peak=False):
        events.append(('peak' if peak else 'footprint', pid))
        return 2**30
    monkeypatch.setattr(helper, 'physical_footprint', footprint)
    monkeypatch.delitem(sys.modules, 'torch', raising=False)
    def stage(label, result):
        def load(*args):
            events.append(label)
            return lambda *args: result
        return load
    monkeypatch.setattr(helper, 'LayoutStage', stage('layout', ({'regions': []}, .1)))
    monkeypatch.setattr(helper, 'ReaderStage', stage('reader', {'read_s': .2, 'n_text': 0}))
    monkeypatch.setattr(helper, 'CleanStage', stage('lama', {'clean_s': .3, 'n_captions': 0, 'tiers': {}}))
    processor = helper.PageProcessor('hayai', 'torch-mps-compiled')
    assert events == []
    first = processor('/synthetic/page.png')
    assert events == ['layout', ('footprint', os.getpid()), 'reader', ('footprint', os.getpid()),
                      'lama', ('footprint', os.getpid()), ('footprint', os.getpid()), ('peak', os.getpid())]
    assert [r['stage'] for r in first['loads']] == ['layout', 'reader', 'lama']
    assert all(r['footprint_gb'] == 1 and r['load_s'] >= 0 for r in first['loads'])
    second = processor('/synthetic/page.png')
    assert second == dict(layout_s=.1, read_s=.2, clean_s=.3, n_text=0, n_captions=0, tiers={}, loads=[],
                          footprint_gb=1., peak_footprint_gb=1., mps_allocated_gb=None, mps_driver_gb=None)


@pytest.fixture
def page_processor(helper, monkeypatch):
    events = []
    processor = helper.PageProcessor('hayai', 'torch-mps-compiled')
    # Preloaded fake stages isolate post-page samples from after-load samples.
    def layout(page):
        events.append('layout')
        return {'regions': []}, .1
    def read(page, row):
        events.append('read')
        return dict(read_s=.2, n_text=0)
    def clean(page, row):
        events.append('clean')
        return dict(clean_s=.3, n_captions=0, tiers={})
    processor.stages = layout, read, clean
    def footprint(pid, *, peak=False):
        assert pid == os.getpid()
        assert events[-1] == ('footprint' if peak else 'clean')
        events.append('peak' if peak else 'footprint')
        return (7 if peak else 3) * 2**30
    monkeypatch.setattr(helper, 'physical_footprint', footprint)
    return processor, events


def test_page_memory_without_torch_never_imports_it(page_processor, monkeypatch, no_process_starts):
    processor, events = page_processor
    monkeypatch.delitem(sys.modules, 'torch', raising=False)
    original_import = builtins.__import__
    def guarded(name, *args, **kwargs):
        assert name.split('.')[0] != 'torch'
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    for _ in range(2):
        row = processor('/synthetic/page.png')
        assert row['footprint_gb'] == 3
        assert row['peak_footprint_gb'] == 7
        assert row['mps_allocated_gb'] is None
        assert row['mps_driver_gb'] is None
        assert 'torch' not in sys.modules
        json.dumps(row, allow_nan=False)
    assert events == ['layout', 'read', 'clean', 'footprint', 'peak'] * 2


@pytest.mark.parametrize('available', [False, True])
def test_page_memory_uses_loaded_torch_mps_only_when_available(page_processor, monkeypatch, available):
    processor, events = page_processor
    def allocated():
        assert events[-1] == 'peak'
        assert available
        return 1.25 * 2**30
    def driver():
        assert available
        return 2.5 * 2**30
    torch = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: available)),
                            mps=SimpleNamespace(current_allocated_memory=allocated, driver_allocated_memory=driver))
    monkeypatch.setitem(sys.modules, 'torch', torch)
    for _ in range(2):
        row = processor('/synthetic/page.png')
        assert row['footprint_gb'] == 3 and row['peak_footprint_gb'] == 7
        assert row['mps_allocated_gb'] == (1.25 if available else None)
        assert row['mps_driver_gb'] == (2.5 if available else None)


@pytest.mark.parametrize('peak', [False, True])
@pytest.mark.parametrize('value', [float('inf'), float('-inf'), float('nan')])
def test_nonfinite_page_footprint_still_serves_success(helper, page_processor, transport, monkeypatch,
                                                    no_process_starts, peak, value):
    processor, _ = page_processor
    monkeypatch.delitem(sys.modules, 'torch', raising=False)
    def footprint(pid, **kwargs):
        assert pid == os.getpid()
        return value if kwargs.get('peak', False) == peak else 2**30
    monkeypatch.setattr(helper, 'physical_footprint', footprint)
    connection = Connection()
    transport.accepts.append((1, connection))
    monkeypatch.setattr(helper, 'peer_uid', lambda connection: os.getuid())
    helper.serve(transport.path, processor, 5)
    row = json.loads(connection.output)
    assert 'error' not in row and row['n_text'] == 0
    assert row['peak_footprint_gb' if peak else 'footprint_gb'] is None
    assert row['footprint_gb' if peak else 'peak_footprint_gb'] == 1
    assert row['mps_allocated_gb'] is None and row['mps_driver_gb'] is None
    json.dumps(row, allow_nan=False)


def test_helper_rejects_remote_reader_without_reading_llm_environment(helper, monkeypatch):
    original = helper.os.environ.get
    def guarded(key, *args):
        assert not key.startswith('BENCH_LLM_')
        return original(key, *args)
    monkeypatch.setattr(helper.os.environ, 'get', guarded)
    with pytest.raises(ValueError, match='reader'):
        helper.PageProcessor('qwen', 'torch-mps-compiled')


def test_serve_loop_never_starts_process(helper, transport, monkeypatch, no_process_starts):
    connection = Connection()
    transport.accepts.append((1, connection))
    monkeypatch.setattr(helper, 'peer_uid', lambda connection: os.getuid())
    pages = []
    def processor(page):
        pages.append(page)
        return {'layout_s': 0, 'loads': []}
    helper.serve(transport.path, processor, 5)
    assert pages == ['/synthetic/page.png']
    assert json.loads(connection.output) == {'layout_s': 0, 'loads': []}
    assert connection.closed and transport.entry[0] is None
