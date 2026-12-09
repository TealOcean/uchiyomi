"""Startup and teardown contracts; no cluster, models or network."""
import ast
import inspect
import os
from pathlib import Path
import sys
import subprocess
import textwrap
from types import SimpleNamespace

import pytest


@pytest.fixture
def fake_runtime(tmp_path, monkeypatch):
    from vbench import serve_app
    config = serve_app.ray_settings(tmp_path)
    config['socket_bytes'] = 90
    config['env']['RAY_TMPDIR'] = str(tmp_path / 'sessions')
    monkeypatch.setattr(serve_app, 'ray_settings', lambda root: config)
    state = dict(initialized=False)
    events = []
    error = RuntimeError('original init failure')
    def init(**kwargs):
        events.append('init')
        raise error
    def shutdown():
        events.append('ray.shutdown')
        state['initialized'] = False
    serve = SimpleNamespace(start=lambda **kw: events.append('serve.start'),
                            shutdown=lambda: events.append('serve.shutdown'))
    auth = SimpleNamespace(AuthenticationMode=SimpleNamespace(DISABLED=0), get_authentication_mode=lambda: 0)
    ray = SimpleNamespace(init=init, is_initialized=lambda: state['initialized'],
                          shutdown=shutdown, serve=serve, _raylet=auth)
    monkeypatch.setitem(sys.modules, 'ray', ray)
    monkeypatch.setattr(serve_app, 'update_ports', lambda *args: events.append('ports'))
    monkeypatch.delenv('RAY_AUTH_MODE', raising=False)
    return ray, serve, state, events, error


def test_init_failure_preserves_error_and_never_calls_serve(tmp_path, fake_runtime):
    from vbench.serve_app import start_ray
    _, _, _, events, error = fake_runtime
    with pytest.raises(RuntimeError) as caught:
        start_ray(tmp_path)
    assert caught.value is error
    assert events == ['init']


def test_preexisting_ray_is_not_stopped(tmp_path, fake_runtime):
    from vbench.serve_app import start_ray
    _, _, state, events, _ = fake_runtime
    state['initialized'] = True
    with pytest.raises(RuntimeError, match='own local'):
        start_ray(tmp_path)
    assert events == []


def test_cached_token_auth_refused_before_init(tmp_path, fake_runtime):
    from vbench.serve_app import start_ray
    ray, _, _, events, _ = fake_runtime
    ray._raylet.get_authentication_mode = lambda: 1
    with pytest.raises(RuntimeError, match='authentication.*import'):
        start_ray(tmp_path)
    assert events == []


@pytest.mark.parametrize('lost', [False, True])
def test_serve_start_failure_only_tears_down_owned_live_ray(tmp_path, fake_runtime, lost):
    from vbench.serve_app import start_ray
    ray, serve, state, events, _ = fake_runtime
    def init(**kwargs):
        events.append('init')
        state['initialized'] = True
    error = RuntimeError('serve failed')
    def start(**kwargs):
        events.append('serve.start')
        state['initialized'] = not lost
        raise error
    ray.init, serve.start = init, start
    with pytest.raises(RuntimeError) as caught:
        start_ray(tmp_path)
    assert caught.value is error
    assert events == ['init', 'ports', 'serve.start'] + ([] if lost else ['serve.shutdown', 'ray.shutdown'])


def test_start_error_survives_teardown_error(tmp_path, fake_runtime):
    from vbench.serve_app import start_ray
    ray, serve, state, events, error = fake_runtime
    def init(**kwargs): state['initialized'] = True
    def fail(**kwargs): raise error
    def broken(): raise ValueError('secondary shutdown error')
    ray.init, serve.start, serve.shutdown = init, fail, broken
    with pytest.raises(RuntimeError) as caught:
        start_ray(tmp_path)
    assert caught.value is error
    assert events == ['ports', 'ray.shutdown']


def test_chain_skips_final_inventory_and_shutdown_if_ray_was_lost(tmp_path, monkeypatch):
    from vbench import chain
    monkeypatch.setenv('VISION_BENCH_ROOT', str(tmp_path))
    monkeypatch.setattr(chain.sets, 'REPO_ROOT', tmp_path / 'checkout')
    state, events = {'initialized': True}, []
    ray = SimpleNamespace(is_initialized=lambda: state['initialized'],
                          shutdown=lambda: events.append('ray.shutdown'))
    serve = SimpleNamespace(shutdown=lambda: events.append('serve.shutdown'))
    monkeypatch.setattr(chain, 'start_ray', lambda root: (ray, serve))
    def build(*args):
        state['initialized'] = False
        raise RuntimeError('lost ray')
    monkeypatch.setattr(chain, 'build', build)
    monkeypatch.setattr(chain, 'update_ports', lambda *args: events.append('ports'))
    with pytest.raises(RuntimeError, match='lost ray'):
        chain.run(['p.png'], tmp_path / 'out', 'mocr-ar', 0, 'idle', 'coreml-gpu-fp32')
    assert events == []


def test_settings_pin_home_write_guards(tmp_path, monkeypatch):
    from vbench.serve_app import ray_settings
    monkeypatch.setenv('RAY_TMPDIR', str(tmp_path))
    config = ray_settings(tmp_path)
    assert config['env']['RAY_AUTH_MODE'] == 'disabled'
    assert config['env']['RAY_USAGE_STATS_ENABLED'] == '0'
    assert config['env']['RAY_USAGE_STATS_CONFIG_PATH'] == str(tmp_path / 'usage-config.json')
    assert config['init']['object_spilling_directory'] == str(tmp_path / 'ray')
    assert '_object_spilling_directory' not in config['init']


def test_all_init_keywords_accepted_by_installed_ray(tmp_path):
    ray = pytest.importorskip('ray')
    from vbench.serve_app import ray_settings
    # Signature alone permits **kwargs; 2.61 pops a whitelist then rejects leftovers.
    signature = inspect.signature(ray.init)
    tree = ast.parse(textwrap.dedent(inspect.getsource(ray.init)))
    hidden = {node.args[0].value for node in ast.walk(tree)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and isinstance(node.func.value, ast.Name) and node.func.value.id == 'kwargs'
              and node.func.attr == 'pop' and node.args and isinstance(node.args[0], ast.Constant)}
    assert {'_temp_dir', 'object_spilling_directory', '_node_ip_address'} <= hidden
    explicit = {name for name, p in signature.parameters.items()
                if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    assert set(ray_settings(tmp_path)['init']) <= explicit | hidden


@pytest.mark.parametrize(('mode', 'expected'), [(None, 'TOKEN'), ('disabled', 'DISABLED'), ('token', 'TOKEN')])
def test_installed_auth_mode_without_loading_or_creating_tokens(tmp_path, mode, expected):
    pytest.importorskip('ray')
    # Native mode is cached at import: each mode needs a fresh interpreter.
    env = dict(os.environ, HOME=str(tmp_path), PYTHONDONTWRITEBYTECODE='1')
    if mode is None:
        env.pop('RAY_AUTH_MODE', None)
    else:
        env['RAY_AUTH_MODE'] = mode
    result = subprocess.run([sys.executable, '-B', '-c',
        'from ray._raylet import AuthenticationMode, get_authentication_mode; '
        'import sys; print(get_authentication_mode() == getattr(AuthenticationMode, sys.argv[1]))', expected],
        env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'True'
    assert not (tmp_path / '.ray').exists()


def test_installed_ray_fixed_metric_ports_are_importable():
    pytest.importorskip('ray')
    from ray.autoscaler._private.constants import AUTOSCALER_METRIC_PORT
    from ray.dashboard.consts import DASHBOARD_METRIC_PORT
    assert (AUTOSCALER_METRIC_PORT, DASHBOARD_METRIC_PORT) == (44217, 44227)
