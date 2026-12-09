import json
import os
from pathlib import Path
import subprocess
import tomllib

import pytest

SCRIPT = Path(__file__).parents[1] / "bench.sh"


def test_uv_refuses_sdist_builds():
    config = tomllib.loads((SCRIPT.parent / "pyproject.toml").read_text())
    assert config.get("tool", {}).get("uv", {}).get("no-build") is True


@pytest.fixture
def wrapper(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "root"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    uv = fake_bin / "uv"
    uv.write_text("#!/usr/bin/env python3\nimport os, pathlib\n"
                  "root = pathlib.Path(os.environ['VISION_BENCH_ROOT'])\n"
                  "(root / 'observed-ray-created').write_text(str((root / '.ray-created').exists()))\n")
    uv.chmod(0o755)
    env = dict(HOME=str(home), VISION_BENCH_ROOT=str(root),
               PATH=str(fake_bin) + os.pathsep + os.environ["PATH"])
    return home, root, env


def run(env):
    return subprocess.run(["bash", str(SCRIPT), "fetch", "--help"], env=env,
                          capture_output=True, text=True, timeout=10)


@pytest.mark.parametrize("exists", [False, True])
def test_bench_writes_marker_on_create(wrapper, exists):
    _, root, env = wrapper
    if exists:
        root.mkdir()
    result = run(env)
    assert result.returncode == 0, result.stderr
    marker = root / ".vision-bench-root"
    assert marker.is_file() and not marker.is_symlink()


def test_bench_refuses_nonempty_unmarked_root(wrapper):
    home, root, env = wrapper
    root.mkdir()
    (root / "keep").write_text("untouched")
    result = run(env)
    assert result.returncode != 0
    assert "VISION_BENCH_ROOT" in result.stderr
    assert (root / "keep").read_text() == "untouched"
    assert sorted(path.name for path in root.iterdir()) == ["keep"]
    assert not (home / ".ray").exists()


def test_bench_never_claims_existing_ray(wrapper):
    home, root, env = wrapper
    (home / ".ray").mkdir()
    (home / ".ray/keep").write_text("existing")
    result = run(env)
    assert result.returncode == 0, result.stderr
    # Observe during uv, so a transient ownership claim cannot pass unnoticed.
    assert (root / "observed-ray-created").read_text() == "False"
    assert not (root / ".ray-created").exists()
    assert (home / ".ray/keep").read_text() == "existing"


@pytest.mark.parametrize("ray_existed", [False, True])
def test_wrapper_contains_artifacts_and_restores_ray(tmp_path, ray_existed):
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "root"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    # Fake only the external uv command; exercise the real shell environment/trap.
    uv = fake_bin / "uv"
    uv.write_text("#!/usr/bin/env python3\nimport os, json, pathlib, sys\n"
                  "root = pathlib.Path(os.environ['VISION_BENCH_ROOT'])\n"
                  "keys = ['UV_PROJECT_ENVIRONMENT', 'UV_CACHE_DIR', 'HF_HOME', 'TMPDIR', 'TORCH_HOME', 'RAY_TMPDIR']\n"
                  "(root / 'observed.json').write_text(json.dumps({k: os.environ[k] for k in keys}))\n"
                  "ray = pathlib.Path.home() / '.ray'\nray.mkdir(exist_ok=True)\n"
                  "(ray / 'created').touch()\nsys.exit(7)\n")
    uv.chmod(0o755)
    if ray_existed:
        (home / ".ray").mkdir()
        (home / ".ray/keep").touch()
    env = dict(HOME=str(home), VISION_BENCH_ROOT=str(root), PATH=str(fake_bin) + os.pathsep + os.environ["PATH"])
    result = subprocess.run(["bash", str(SCRIPT), "fetch", "--help"], env=env, capture_output=True, text=True)
    assert result.returncode == 7, result.stderr
    observed = json.loads((root / "observed.json").read_text())
    for key, suffix in {"UV_PROJECT_ENVIRONMENT": "venv", "UV_CACHE_DIR": "uv-cache", "HF_HOME": "hf",
                        "TMPDIR": "tmp", "TORCH_HOME": "torch"}.items():
        assert observed[key] == str(root / suffix)
    assert observed["RAY_TMPDIR"] == f"/tmp/vbench-ray-{os.getuid()}"
    assert not (root / "ray").exists()
    assert (home / ".ray").exists() is ray_existed
    if ray_existed:
        assert (home / ".ray/keep").exists()
    assert not (root / ".ray-created").exists()


@pytest.mark.parametrize("module,offline", [("layout", "1"), ("fetch", "0")])
def test_wrapper_keeps_models_offline_and_explicit_fetch_online(wrapper, module, offline):
    _, root, env = wrapper
    fake_uv = Path(env["PATH"].split(os.pathsep)[0]) / "uv"
    fake_uv.write_text("#!/usr/bin/env python3\nimport os,pathlib\n"
                       "(pathlib.Path(os.environ['VISION_BENCH_ROOT'])/'offline').write_text(os.environ['HF_HUB_OFFLINE'])\n")
    result = subprocess.run(["bash", str(SCRIPT), module, "--help"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (root / "offline").read_text() == offline


def test_wrapper_pins_ray_home_write_guards(wrapper):
    _, root, env = wrapper
    uv = Path(env['PATH'].split(os.pathsep)[0]) / 'uv'
    uv.write_text('#!/usr/bin/env python3\nimport json, os, pathlib\n'
                  'root = pathlib.Path(os.environ["VISION_BENCH_ROOT"])\n'
                  '(root / "ray-env.json").write_text(json.dumps({k: os.environ.get(k) for k in '
                  '["RAY_AUTH_MODE", "RAY_USAGE_STATS_ENABLED", "RAY_USAGE_STATS_CONFIG_PATH", "RAY_TMPDIR"]}))\n')
    result = subprocess.run(['bash', str(SCRIPT), 'ray_probe'], env=env,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    values = json.loads((root / 'ray-env.json').read_text())
    assert values['RAY_AUTH_MODE'] == 'disabled'
    assert values['RAY_USAGE_STATS_ENABLED'] == '0'
    assert values['RAY_USAGE_STATS_CONFIG_PATH'] == str(Path(values['RAY_TMPDIR']) / 'usage-config.json')
