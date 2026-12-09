import os
from contextlib import contextmanager
from pathlib import Path
import socket
import subprocess
import sys
import time

import pytest

from vbench import cleanup

SCRIPT = Path(__file__).parents[1] / "cleanup.sh"


@pytest.fixture
def sandbox(tmp_path):
    home = tmp_path / "home"
    root = tmp_path / "kit-root"
    home.mkdir()
    root.mkdir()
    (root / ".vision-bench-root").touch()
    return home, root, dict(PATH=os.environ["PATH"], HOME=str(home), VISION_BENCH_ROOT=str(root),
                            RAY_TMPDIR=str(tmp_path / "sessions"))


def run(env, *args):
    return subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=25)


@contextmanager
def child(argument):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", str(argument)])
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=3)


@pytest.fixture
def decoy(sandbox):
    _, root, _ = sandbox
    with child(str(root) + "-decoy/worker.py") as proc:
        yield proc


def test_dry_run_deletes_nothing(sandbox, decoy):
    home, root, env = sandbox
    (root / "file").write_text("keep")
    (home / ".ray").mkdir()
    (root / ".ray-created").touch()
    result = run(env)
    assert result.returncode == 0, result.stderr
    assert root.exists() and (home / ".ray").exists()
    assert "dry run" in result.stdout.lower()
    assert decoy.poll() is None


@pytest.mark.parametrize("created", [False, True])
def test_cleanup_removes_only_owned_ray(sandbox, decoy, created):
    home, root, env = sandbox
    (home / ".ray").mkdir()
    if created:
        (root / ".ray-created").touch()
    result = run(env, "--yes")
    assert result.returncode == 0, result.stderr
    assert not root.exists()
    assert (home / ".ray").exists() is not created
    assert decoy.poll() is None


@pytest.mark.parametrize("args", [(), ("--yes",)])
@pytest.mark.parametrize("marker_kind", ["missing", "directory"])
def test_cleanup_refuses_root_without_marker(sandbox, args, marker_kind):
    home, root, env = sandbox
    marker = root / ".vision-bench-root"
    marker.unlink()
    if marker_kind == "directory":
        marker.mkdir()
    (root / "file").write_text("keep")
    (root / ".ray-created").touch()
    (home / ".ray").mkdir()
    (home / ".ray/keep").write_text("keep ray")
    with child(root / "worker.py") as proc:
        result = run(env, *args)
        assert result.returncode != 0
        assert "VISION_BENCH_ROOT" in result.stderr
        assert ".vision-bench-root" in result.stderr
        assert (root / "file").read_text() == "keep"
        assert (home / ".ray/keep").read_text() == "keep ray"
        assert proc.poll() is None


@pytest.mark.parametrize("args", [(), ("--yes",)])
def test_cleanup_refuses_symlinked_marker(sandbox, tmp_path, args):
    _, root, env = sandbox
    marker = root / ".vision-bench-root"
    marker.unlink()
    external = tmp_path / "external-marker"
    external.write_text("keep marker")
    marker.symlink_to(external)
    (root / "file").write_text("keep")
    with child(root / "worker.py") as proc:
        result = run(env, *args)
        assert result.returncode != 0
        assert "VISION_BENCH_ROOT" in result.stderr
        assert ".vision-bench-root" in result.stderr
        assert (root / "file").read_text() == "keep"
        assert marker.is_symlink()
        assert external.read_text() == "keep marker"
        assert proc.poll() is None


@pytest.mark.parametrize("value", [None, "", "/", "HOME"])
def test_cleanup_refuses_unsafe_root(sandbox, value):
    home, root, env = sandbox
    if value is None:
        env.pop("VISION_BENCH_ROOT")
    else:
        env["VISION_BENCH_ROOT"] = str(home) if value == "HOME" else value
    result = run(env, "--yes")
    assert result.returncode != 0
    assert ("VISION_BENCH_ROOT is required" if value in (None, "") else "refusing unsafe") in result.stderr
    assert home.exists() and root.exists()


def test_cleanup_matches_full_physical_path_leaves_decoy(sandbox, tmp_path):
    home, root, env = sandbox
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    env["VISION_BENCH_ROOT"] = str(alias)
    with child(root.resolve()) as target, child(root.name) as decoy:
        time.sleep(0.1)
        result = run(env, "--yes")
        assert result.returncode == 0, result.stderr
        target.wait(timeout=3)
        assert decoy.poll() is None
        assert not root.exists()


def test_cleanup_reports_port_still_listening(sandbox, decoy):
    _, root, env = sandbox
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        (root / "ports.txt").write_text(str(listener.getsockname()[1]))
        result = run(env, "--yes")
        assert result.returncode != 0
        assert "listening" in result.stderr
        assert decoy.poll() is None


def test_cleanup_ignores_sibling_root_with_same_prefix(sandbox):
    _, root, env = sandbox
    with child(str(root.resolve()) + "2/worker.py") as decoy:
        time.sleep(0.1)
        dry_run = run(env)
        assert dry_run.returncode == 0, dry_run.stderr
        assert "processes=[]" in dry_run.stdout
        assert root.exists() and decoy.poll() is None
        cleanup = run(env, "--yes")
        assert cleanup.returncode == 0, cleanup.stderr
        assert "processes=[]" in cleanup.stdout
        assert decoy.poll() is None
        assert not root.exists()


@pytest.mark.parametrize("suffix, expected", [
    ("", True),
    ("/worker.py", True),
    (" --flag", True),
    ("\t--flag", True),
    ("' --flag", True),
    ('" --flag', True),
    ("2/worker.py", False),
    ("-old/worker.py", False),
])
def test_matching_root_command_boundary(tmp_path, monkeypatch, suffix, expected):
    root = (tmp_path / "kit.root[1]").resolve()
    with child(f"--root='{root}{suffix}") as proc:
        monkeypatch.setattr(cleanup, "processes", lambda: {
            proc.pid: (os.getpid(), "S", f"python worker.py --root='{root}{suffix}"),
        })
        assert cleanup.matching(root) == ({proc.pid} if expected else set())
        assert proc.poll() is None
