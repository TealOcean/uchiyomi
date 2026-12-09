"""Client cold-start and teardown contracts with fake child/Unix transport."""
from io import BytesIO
import json
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def client(tmp_path, monkeypatch):
    from vbench import chain
    monkeypatch.setenv('VISION_BENCH_ROOT', str(tmp_path))
    now = [0.]
    monkeypatch.setattr(chain.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(chain.time, 'sleep', lambda seconds: now.__setitem__(0, now[0]+seconds))
    helper = chain.HelperClient('hayai', 5, 'torch-mps-compiled')
    events = []
    child = SimpleNamespace(poll=lambda: None, terminate=lambda: events.append('term'),
                            wait=lambda timeout: events.append(('wait', timeout)),
                            kill=lambda: events.append('kill'))
    def popen(args, **kwargs):
        events.append(('start', args, kwargs))
        return child
    monkeypatch.setattr(chain.subprocess, 'Popen', popen)
    return chain, helper, child, events, now


class Connection:
    def __init__(self, response=b'{"layout_s":0,"loads":[]}\n'):
        self.response = response
        self.sent = b''
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def sendall(self, payload): self.sent += payload
    def makefile(self, mode): return BytesIO(self.response)


def test_client_starts_only_on_refused_connect_and_marks_actual_cold(client, monkeypatch, tmp_path):
    chain, helper, child, events, now = client
    connections = [Connection(), Connection(), Connection()]
    attempts = [ConnectionRefusedError(), FileNotFoundError(), *connections]
    def connect():
        result = attempts.pop(0)
        if isinstance(result, Exception): raise result
        return result
    monkeypatch.setattr(helper, '_connect', connect)
    result, cold = helper.request(tmp_path / 'p.png')
    assert result == {'layout_s': 0, 'loads': []} and cold
    assert helper.request(tmp_path / 'p.png')[1] is False
    assert helper.request(tmp_path / 'p.png')[1] is False
    starts = [e for e in events if isinstance(e, tuple) and e[0] == 'start']
    assert len(starts) == 1
    args, kwargs = starts[0][1:]
    assert args == [sys.executable, '-m', 'vbench.helper', '--socket', str(helper.socket),
                    '--reader', 'hayai', '--route', 'torch-mps-compiled', '--idle-s', '5']
    assert 'env' not in kwargs  # Child inherits the same environment.
    assert all(json.loads(c.sent) == {'page': str(tmp_path / 'p.png')} for c in connections)


def test_client_permission_error_never_starts_helper(client, monkeypatch, tmp_path):
    chain, helper, child, events, now = client
    def denied(): raise PermissionError('fixture')
    monkeypatch.setattr(helper, '_connect', denied)
    with pytest.raises(PermissionError): helper.request(tmp_path / 'p.png')
    assert events == []


def test_client_start_timeout_and_early_exit_are_clear(client, monkeypatch, tmp_path):
    chain, helper, child, events, now = client
    def absent(): raise FileNotFoundError()
    monkeypatch.setattr(helper, '_connect', absent)
    with pytest.raises(TimeoutError, match='120'):
        helper.request(tmp_path / 'p.png')
    assert now[0] == pytest.approx(120)
    helper.process = None
    child.poll = lambda: 7
    with pytest.raises(RuntimeError, match='exited.*7'):
        helper.request(tmp_path / 'p.png')


def test_client_does_not_start_second_child_while_owned_child_alive(client, monkeypatch, tmp_path):
    chain, helper, child, events, now = client
    helper.process = child
    attempts = [FileNotFoundError(), Connection()]
    def connect():
        result = attempts.pop(0)
        if isinstance(result, Exception): raise result
        return result
    monkeypatch.setattr(helper, '_connect', connect)
    assert helper.request(tmp_path / 'p.png')[1] is False
    assert not events


def test_wait_cold_requires_child_exit_process_absence_and_socket_absence(client, monkeypatch):
    chain, helper, child, events, now = client
    helper.process = child
    child.poll = lambda: None if now[0] < 1 else 0
    helper.socket.parent.mkdir()
    helper.socket.touch()
    def rows():
        if now[0] < 2: return {123: (1, 'S', 'python -m vbench.helper')}
        if helper.socket.exists(): helper.socket.rename(helper.socket.with_suffix('.retained'))
        return {}
    helper.wait_cold(5, list_processes=rows)
    assert now[0] == 2


@pytest.mark.parametrize('blocker', ['process', 'inventory', 'socket'])
def test_wait_cold_timeout_each_condition(client, monkeypatch, blocker):
    chain, helper, child, events, now = client
    helper.process = child
    child.poll = lambda: None if blocker == 'process' else 0
    if blocker == 'socket':
        helper.socket.parent.mkdir()
        helper.socket.touch()
    rows = {123: (1, 'S', 'python -m vbench.helper')} if blocker == 'inventory' else {}
    with pytest.raises(TimeoutError): helper.wait_cold(2, list_processes=lambda: rows)
    assert now[0] == 2


def test_wait_cold_does_not_hide_inventory_failure(client):
    _, helper, _, _, _ = client
    def broken(): raise RuntimeError('no inventory')
    with pytest.raises(RuntimeError, match='inventory'):
        helper.wait_cold(5, list_processes=broken)


@pytest.mark.parametrize('kill', [False, True])
def test_stop_term_wait_then_kill_only_if_needed(client, kill):
    _, helper, child, events, _ = client
    helper.process = child
    def wait(timeout):
        events.append(('wait', timeout))
        if kill and events.count(('wait', timeout)) == 1:
            raise subprocess.TimeoutExpired('fake', timeout)
    child.wait = wait
    helper.stop()
    assert events == ['term', ('wait', 10)] + (['kill', ('wait', 10)] if kill else [])


def test_connect_uses_unix_socket_only(client, monkeypatch):
    chain, helper, _, events, _ = client
    # A synthetic pytest directory is longer than the real kit root. Exercise
    # the transport independently; production's long-path refusal is tested.
    monkeypatch.setattr(chain.os, 'fsencode', lambda value: b'short-fixture')
    class Socket:
        def settimeout(self, value): events.append(('timeout', value))
        def connect(self, path): events.append(('connect', path))
        def close(self): events.append('close')
    def factory(family, kind):
        assert (family, kind) == (socket.AF_UNIX, socket.SOCK_STREAM)
        return Socket()
    monkeypatch.setattr(chain.socket, 'socket', factory)
    helper._connect()
    assert ('connect', str(helper.socket)) in events


def test_helper_error_remains_type_only(client, monkeypatch, tmp_path):
    _, helper, _, events, _ = client
    monkeypatch.setattr(helper, '_connect', lambda: Connection(b'{"error":"ValueError"}\n'))
    result, cold = helper.request(tmp_path / 'p.png')
    assert result == {'error': 'ValueError'} and cold is False
