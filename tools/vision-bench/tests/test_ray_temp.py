"""Private Ray sessions use synthetic roots only, with fake process inventories."""
import os
from pathlib import Path
import stat
import sys

import pytest


def test_default_location_and_injected_base(tmp_path, monkeypatch):
    from vbench import ray_temp, serve_app
    monkeypatch.delenv('RAY_TMPDIR', raising=False)
    assert ray_temp.ray_temp_dir() == Path(f'/tmp/vbench-ray-{os.getuid()}')
    temporary = ray_temp.ray_temp_dir(tmp_path)
    assert temporary == tmp_path / f'vbench-ray-{os.getuid()}'
    assert serve_app.ray_settings(tmp_path)['env']['RAY_TMPDIR'] == str(ray_temp.ray_temp_dir())
    monkeypatch.setenv('RAY_TMPDIR', str(temporary))
    config = serve_app.ray_settings(tmp_path)
    # Every Ray directory setting sits in the 0700 parent's ray/ child.
    for key in ('_temp_dir', '_plasma_directory', 'object_spilling_directory'):
        assert config['init'][key] == str(temporary / 'ray')
    assert {k for k, v in config['init'].items() if isinstance(v, str) and v.startswith('/')} == {
        '_temp_dir', '_plasma_directory', 'object_spilling_directory'}
    assert not temporary.exists()  # Settings are pure.


def test_create_private_marked_folder_and_reuse(tmp_path):
    from vbench import ray_temp
    temporary = ray_temp.ray_temp_dir(tmp_path)
    ray_temp.ensure_ray_temp(temporary)
    assert stat.S_IMODE(temporary.lstat().st_mode) == 0o700
    assert temporary.lstat().st_uid == os.getuid()
    assert stat.S_ISREG((temporary / '.vision-bench-ray').lstat().st_mode)
    (temporary / 'session-keep').write_text('keep')
    ray_temp.ensure_ray_temp(temporary)
    assert (temporary / 'session-keep').read_text() == 'keep'


def test_create_uses_0700_even_with_restrictive_umask(tmp_path):
    from vbench import ray_temp
    temporary = ray_temp.ray_temp_dir(tmp_path)
    previous = os.umask(0o777)
    try:
        ray_temp.ensure_ray_temp(temporary)
        actual_mode = stat.S_IMODE(temporary.lstat().st_mode)
    finally:
        os.umask(previous)
        # Retain the synthetic directory with permissions pytest can traverse.
        if temporary.is_dir():
            temporary.chmod(0o700)
    assert actual_mode == 0o700
    assert (temporary / '.vision-bench-ray').is_file()


def unowned_folder(tmp_path, kind, monkeypatch):
    temporary = tmp_path / 'sessions'
    if kind == 'file':
        temporary.write_text('keep')
    elif kind == 'symlink':
        target = tmp_path / 'target'
        target.mkdir(mode=0o700)
        (target / '.vision-bench-ray').touch()
        temporary.symlink_to(target, target_is_directory=True)
    else:
        temporary.mkdir(mode=0o700)
        if kind == 'marker-directory':
            (temporary / '.vision-bench-ray').mkdir()
        elif kind == 'marker-symlink':
            external = tmp_path / 'external'
            external.touch()
            (temporary / '.vision-bench-ray').symlink_to(external)
        elif kind != 'missing-marker':
            (temporary / '.vision-bench-ray').touch()
        if kind == 'mode':
            temporary.chmod(0o755)
        if kind == 'owner':
            uid = os.getuid()
            monkeypatch.setattr(os, 'getuid', lambda: uid + 1)
    return temporary


KINDS = ['symlink', 'owner', 'mode', 'file', 'missing-marker', 'marker-directory', 'marker-symlink']


@pytest.mark.parametrize('kind', KINDS)
def test_refuse_unowned_folder_without_writes(tmp_path, monkeypatch, kind):
    from vbench import ray_temp, serve_app
    temporary = unowned_folder(tmp_path, kind, monkeypatch)
    before = {p: p.lstat() for p in tmp_path.rglob('*')}
    with pytest.raises(ValueError, match='Ray temp'):
        ray_temp.ensure_ray_temp(temporary)
    # A ports inventory cannot create or write into an unowned folder either.
    with pytest.raises(ValueError, match='Ray temp'):
        serve_app.record_ports(temporary, {'worker_ports': [12345]})
    assert {p: p.lstat() for p in tmp_path.rglob('*')} == before


@pytest.mark.parametrize('kind', KINDS)
def test_start_refuses_unowned_folder_before_ray_import(tmp_path, monkeypatch, kind):
    import builtins
    from vbench import serve_app
    temporary = unowned_folder(tmp_path, kind, monkeypatch)
    monkeypatch.setattr(serve_app, 'ray_settings', lambda root: dict(
        env={'RAY_TMPDIR': str(temporary)}, socket_bytes=90))
    monkeypatch.setenv('RAY_AUTH_MODE', 'disabled')
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        assert name != 'ray', 'Ray imported before folder ownership guard'
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    with pytest.raises(ValueError, match='Ray temp'):
        serve_app.start_ray(tmp_path)


@pytest.mark.parametrize('yes', [False, True])
@pytest.mark.parametrize('kind', KINDS)
def test_cleanup_refuses_unowned_second_root_before_actions(tmp_path, monkeypatch, yes, kind):
    from vbench import cleanup
    root = tmp_path / 'kit'
    root.mkdir()
    (root / '.vision-bench-root').touch()
    temporary = unowned_folder(tmp_path, kind, monkeypatch)
    monkeypatch.setenv('VISION_BENCH_ROOT', str(root))
    monkeypatch.setenv('RAY_TMPDIR', str(temporary))
    monkeypatch.setattr(sys, 'argv', ['cleanup'] + (['--yes'] if yes else []))
    def forbidden(*args, **kwargs):
        pytest.fail('unowned Ray folder must be refused before any action')
    monkeypatch.setattr(cleanup, 'processes', forbidden)
    monkeypatch.setattr(cleanup.shutil, 'rmtree', forbidden)
    monkeypatch.setattr(cleanup.os, 'kill', forbidden)
    with pytest.raises(ValueError, match='Ray temp'):
        cleanup.main()
    assert root.is_dir()
    assert os.path.lexists(temporary)


@pytest.mark.parametrize('yes', [False, True])
def test_cleanup_lists_ports_and_verifies_second_root(tmp_path, monkeypatch, capsys, yes):
    from vbench import cleanup, ray_temp
    root, temporary = tmp_path / 'kit', ray_temp.ray_temp_dir(tmp_path)
    root.mkdir()
    (root / '.vision-bench-root').touch()
    ray_temp.ensure_ray_temp(temporary)
    (temporary / 'ports.txt').write_text('12345\n')
    monkeypatch.setenv('VISION_BENCH_ROOT', str(root))
    monkeypatch.setenv('RAY_TMPDIR', str(temporary))
    monkeypatch.setattr(sys, 'argv', ['cleanup'] + (['--yes'] if yes else []))
    monkeypatch.setattr(cleanup, 'processes', lambda: {})
    seen, moved = [], []
    monkeypatch.setattr(cleanup, 'listening', lambda port: seen.append(port) or False)
    def move_instead_of_delete(path):
        path = Path(path)
        moved.append(path)
        path.rename(path.with_name(path.name + '-retained'))
    monkeypatch.setattr(cleanup.shutil, 'rmtree', move_instead_of_delete)
    cleanup.main()
    output = capsys.readouterr().out
    assert str(temporary) in output and '12345' in output
    assert seen == [12345]
    assert temporary.exists() is not yes
    assert set(moved) == ({root, temporary} if yes else set())


def test_cleanup_reports_second_root_that_remains(tmp_path, monkeypatch):
    from vbench import cleanup, ray_temp
    root, temporary = tmp_path / 'kit', ray_temp.ray_temp_dir(tmp_path)
    root.mkdir()
    (root / '.vision-bench-root').touch()
    ray_temp.ensure_ray_temp(temporary)
    monkeypatch.setenv('VISION_BENCH_ROOT', str(root))
    monkeypatch.setenv('RAY_TMPDIR', str(temporary))
    monkeypatch.setattr(sys, 'argv', ['cleanup', '--yes'])
    monkeypatch.setattr(cleanup, 'processes', lambda: {})
    monkeypatch.setattr(cleanup.shutil, 'rmtree', lambda path: None)
    with pytest.raises(RuntimeError, match='Ray temp.*remains'):
        cleanup.main()


def test_cleanup_matches_second_root_process_with_path_boundaries(tmp_path, monkeypatch):
    from vbench import cleanup, ray_temp
    root, temporary = tmp_path / 'kit', ray_temp.ray_temp_dir(tmp_path)
    root.mkdir()
    (root / '.vision-bench-root').touch()
    monkeypatch.setenv('VISION_BENCH_ROOT', str(root))
    monkeypatch.setenv('RAY_TMPDIR', str(temporary))
    monkeypatch.setattr(sys, 'argv', ['cleanup', '--yes'])
    rows = {123: (0, 'S', f'raylet --temp={temporary}/session'),
            124: (0, 'S', f'raylet --temp={temporary}-decoy/session')}
    monkeypatch.setattr(cleanup, 'processes', lambda: rows.copy())
    killed = []
    def kill(pid, sig):
        killed.append(pid)
        rows.pop(pid)
    monkeypatch.setattr(cleanup.os, 'kill', kill)
    monkeypatch.setattr(cleanup.shutil, 'rmtree', lambda path: Path(path).rename(tmp_path / 'retained'))
    cleanup.main()
    assert killed == [123]
    assert set(rows) == {124}
    assert not temporary.exists()  # Missing second roots are never created by cleanup.


def test_parent_check_ignores_rays_world_writable_child(tmp_path):
    from vbench import ray_temp
    temporary = ray_temp.ray_temp_dir(tmp_path)
    ray_temp.ensure_ray_temp(temporary)
    child = temporary / 'ray'
    child.mkdir()
    os.chmod(child, 0o777)  # What Ray does to its own temp dir.
    assert ray_temp.check_ray_temp(temporary) is True
