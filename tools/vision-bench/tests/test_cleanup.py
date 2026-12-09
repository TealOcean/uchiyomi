import os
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
    return home, root, dict(PATH=os.environ["PATH"], HOME=str(home), VISION_BENCH_ROOT=str(root))


def run(env, *args):
    return subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=25)


def test_dry_run_deletes_nothing(sandbox):
    home, root, env = sandbox
    (root / "file").write_text("keep")
    (home / ".ray").mkdir()
    (root / ".ray-created").touch()
    result = run(env)
    assert result.returncode == 0, result.stderr
    assert root.exists() and (home / ".ray").exists()
    assert "dry run" in result.stdout.lower()


@pytest.mark.parametrize("created", [False, True])
def test_cleanup_removes_only_owned_ray(sandbox, created):
    home, root, env = sandbox
    (home / ".ray").mkdir()
    if created:
        (root / ".ray-created").touch()
    result = run(env, "--yes")
    assert result.returncode == 0, result.stderr
    assert not root.exists()
    assert (home / ".ray").exists() is not created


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
    target = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", str(root.resolve())])
    decoy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", root.name])
    try:
        time.sleep(0.1)
        result = run(env, "--yes")
        assert result.returncode == 0, result.stderr
        target.wait(timeout=3)
        assert decoy.poll() is None
        assert not root.exists()
    finally:
        for proc in (target, decoy):
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=3)


def test_cleanup_reports_port_still_listening(sandbox):
    _, root, env = sandbox
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        (root / "ports.txt").write_text(str(listener.getsockname()[1]))
        result = run(env, "--yes")
        assert result.returncode != 0
        assert "listening" in result.stderr


def test_cleanup_ignores_sibling_root_with_same_prefix(sandbox):
    _, root, env = sandbox
    decoy = subprocess.Popen([
        sys.executable, "-c", "import time; time.sleep(60)", str(root.resolve()) + "2/worker.py",
    ])
    try:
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
    finally:
        if decoy.poll() is None:
            decoy.terminate()
        decoy.wait(timeout=3)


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
    pid = os.getpid() + 1_000_000
    monkeypatch.setattr(cleanup, "processes", lambda: {
        pid: (1, "S", f"python worker.py --root='{root}{suffix}"),
    })
    assert cleanup.matching(root) == ({pid} if expected else set())
