"""Synthetic listings only: never execute the controller's Ray probe."""
from pathlib import Path
from types import SimpleNamespace

import pytest

HEADER = 'COMMAND PID USER FD TYPE DEVICE SIZE/OFF NODE NAME\n'


def test_process_tree_includes_nested_and_reparented_recorded_children():
    from vbench.ray_probe import parse_processes, descendants
    rows = parse_processes('10 1 S python driver\n11 10 S raylet\n12 11 S ray::ServeReplica:bench\n20 1 S foreign\n')
    assert descendants(rows, 10) == {11, 12}
    with pytest.raises(ValueError):
        parse_processes('not a process row')


@pytest.mark.parametrize(('line', 'expected'), [
    ('ray 11 u 7u IPv4 1 0t0 TCP 127.0.0.1:1234 (LISTEN)', True),
    ('ray 11 u 7u IPv6 1 0t0 TCP [::1]:1234 (LISTEN)', True),
    ('ray 11 u 7u IPv4 1 0t0 TCP *:1234 (LISTEN)', False),
    ('ray 11 u 7u IPv6 1 0t0 TCP [::]:1234 (LISTEN)', False),
    ('ray 11 u 7u IPv4 1 0t0 TCP 192.0.2.1:1234 (LISTEN)', False),
    ('ray 11 u 7u IPv4 1 0t0 UDP 127.0.0.1:1234', True),
    ('ray 11 u 7u IPv4 1 0t0 UDP *:1234', False),
    ('ray 11 u 7u IPv4 1 0t0 TCP 127.0.0.1:1234->192.0.2.1:80 (ESTABLISHED)', True),
])
def test_lsof_loopback_verdict(line, expected):
    from vbench.ray_probe import parse_lsof, verdict
    sockets = parse_lsof(HEADER + line + '\n')
    assert sockets[0]['port'] == 1234
    assert (not verdict(sockets, {}, set(), False, {})) is expected


@pytest.mark.parametrize('output', ['garbled', HEADER + 'ray 11 u TCP ?? (LISTEN)',
                                        HEADER + 'ray 11 u TCP 127.0.0.1:99999 (LISTEN)'])
def test_lsof_malformed_is_not_silently_accepted(output):
    from vbench.ray_probe import parse_lsof
    with pytest.raises(ValueError):
        parse_lsof(output)


def test_verdict_reports_each_failure():
    from vbench.ray_probe import verdict
    failures = verdict([], {1234: HEADER + 'ray 11 u 7u IPv4 1 0t0 TCP 127.0.0.1:1234 (LISTEN)'},
                       {12}, True, {'~/.cache': ['new-cache']})
    assert len(failures) == 4
    assert any('1234' in failure for failure in failures)
    assert any('12' in failure for failure in failures)
    assert any('.ray' in failure for failure in failures)
    assert any('new-cache' in failure for failure in failures)


def test_home_snapshot_diff_only_names_with_fake_listings():
    from vbench.ray_probe import home_snapshot, new_names
    home = Path('/synthetic-home')
    listings = {home: {'old', '.cache'}, home / '.cache': {'old-cache'}}
    def listing(path):
        if path not in listings: raise FileNotFoundError(path)
        return listings[path]
    before = home_snapshot(home, listing)
    listings[home] = {'old', '.cache', '.config', 'new'}
    listings[home / '.cache'] = {'old-cache', 'new-cache'}
    listings[home / '.config'] = {'new-config'}
    after = home_snapshot(home, listing)
    assert new_names(before, after) == {'~': ['.config', 'new'], '~/.cache': ['new-cache'],
                                       '~/.config': ['new-config']}
    assert new_names(after, after) == {}
    assert before['~/Library/Caches'] == set()


@pytest.mark.parametrize(('remaining_port', 'survivor', 'home_write', 'wildcard', 'expected'), [
    (False, False, False, False, 0), (True, False, False, False, 1),
    (False, True, False, False, 1), (False, False, True, False, 1),
    (False, False, False, True, 1),
])
def test_probe_lifecycle_with_fake_commands(tmp_path, monkeypatch, capsys,
                                          remaining_port, survivor, home_write, wildcard, expected):
    from vbench import ray_probe as probe
    home, temporary = tmp_path / 'home', tmp_path / 'sessions'
    home.mkdir()
    temporary.mkdir()
    (temporary / 'ports.txt').write_text('1234\n')
    monkeypatch.setattr(probe, 'ray_temp_dir', lambda: temporary)
    monkeypatch.setattr(probe.os, 'getpid', lambda: 10)
    state, calls = {'up': False}, []
    def start(root):
        calls.append('start')
        state['up'] = True
        if home_write: (home / '.ray').mkdir()
        return ray, serve
    def shutdown(**kwargs):
        calls.append('ray.shutdown')
        state['up'] = False
    ray = SimpleNamespace(is_initialized=lambda: state['up'], shutdown=shutdown)
    serve = SimpleNamespace(shutdown=lambda: calls.append('serve.shutdown'))
    monkeypatch.setattr(probe, 'start_ray', start)
    monkeypatch.setattr(probe, 'update_ports', lambda *args: calls.append('ports'))
    def command(args):
        calls.append(args)
        if args[0] == 'ps':
            return '10 1 S driver\n' + ('11 10 S raylet\n' if state['up'] else ('11 1 S orphan\n' if survivor else ''))
        if '-iTCP:1234' in args:
            return HEADER + ('ray 11 u 7u IPv4 1 0t0 TCP 127.0.0.1:1234 (LISTEN)\n' if remaining_port else '')
        assert args == ['lsof', '-nP', '-a', '-p', '10,11', '-i']
        address = '*' if wildcard else '127.0.0.1'
        return HEADER + f'ray 11 u 7u IPv4 1 0t0 TCP {address}:1234 (LISTEN)\n'
    assert probe.run(tmp_path, home=home, command=command) == expected
    assert calls.index('serve.shutdown') < calls.index('ray.shutdown')
    assert ['lsof', '-nP', '-iTCP:1234', '-sTCP:LISTEN'] in calls
    output = capsys.readouterr().out
    assert 'ports.txt' in output and '~/.ray before: False' in output
    assert '~/.ray after:' in output and 'descendants' in output


def test_command_failure_is_failure_but_still_tears_down(tmp_path, monkeypatch):
    from vbench import ray_probe as probe
    state, events = {'up': True}, []
    ray = SimpleNamespace(is_initialized=lambda: state['up'], shutdown=lambda **kw: events.append('ray.shutdown'))
    serve = SimpleNamespace(shutdown=lambda: events.append('serve.shutdown'))
    monkeypatch.setattr(probe, 'start_ray', lambda root: (ray, serve))
    monkeypatch.setattr(probe, 'update_ports', lambda *args: None)
    monkeypatch.setattr(probe, 'ray_temp_dir', lambda: tmp_path / 'sessions')
    def fail(args): raise RuntimeError('inspection failed')
    assert probe.run(tmp_path, home=tmp_path, command=fail) == 1
    assert events == ['serve.shutdown', 'ray.shutdown']


@pytest.mark.parametrize(('code', 'output', 'error', 'accepted'), [
    (0, HEADER, '', True), (1, '', '', True), (1, '', 'permission denied', False),
    (2, '', '', False), (0, '', 'warning: inspection incomplete', False),
])
def test_lsof_command_distinguishes_no_matches_from_failed_inspection(monkeypatch, code, output, error, accepted):
    from vbench import ray_probe as probe
    class Process:
        pid, returncode = 99, code
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def communicate(self, timeout): return output, error
    monkeypatch.setattr(probe.subprocess, 'Popen', lambda *args, **kwargs: Process())
    if accepted:
        assert probe.run_command(['lsof', '-nP', '-iTCP:1234', '-sTCP:LISTEN']) == output
    else:
        with pytest.raises(RuntimeError, match='inspection failed'):
            probe.run_command(['lsof', '-nP', '-iTCP:1234', '-sTCP:LISTEN'])


def test_ps_command_excludes_only_its_own_inspection_child(monkeypatch):
    from vbench import ray_probe as probe
    class Process:
        pid, returncode = 99, 0
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def communicate(self, timeout):
            return '10 1 S driver\n11 10 S raylet\n99 10 R ps\n', ''
    monkeypatch.setattr(probe.subprocess, 'Popen', lambda *args, **kwargs: Process())
    assert probe.parse_processes(probe.run_command(probe.PS)) == {10: (1, 'S', 'driver'), 11: (10, 'S', 'raylet')}


def test_empty_ps_cannot_pass_as_no_surviving_descendants(tmp_path, monkeypatch):
    from vbench import ray_probe as probe
    home, temporary = tmp_path / 'home', tmp_path / 'sessions'
    home.mkdir()
    temporary.mkdir()
    (temporary / 'ports.txt').write_text('1234\n')
    state = {'up': True}
    def shutdown(**kwargs): state['up'] = False
    ray = SimpleNamespace(is_initialized=lambda: state['up'], shutdown=shutdown)
    serve = SimpleNamespace(shutdown=lambda: None)
    monkeypatch.setattr(probe, 'start_ray', lambda root: (ray, serve))
    monkeypatch.setattr(probe, 'update_ports', lambda *args: None)
    monkeypatch.setattr(probe, 'ray_temp_dir', lambda: temporary)
    assert probe.run(tmp_path, home=home, command=lambda args: '') == 1
