import subprocess
import sys
from pathlib import Path

WATCHDOG = Path(__file__).resolve().parents[1] / "watchdog.py"
HOG = ("import time\nb = []\nfor _ in range(30):\n    b.append(bytearray(100 * 2**20))\n"
       "    b[-1][::4096] = b'\\x01' * (len(b[-1]) // 4096)\n    time.sleep(0.2)\nprint('hog finished')\n")


def watch(cap, *cmd):
    return subprocess.run([sys.executable, str(WATCHDOG), str(cap), *cmd], capture_output=True, text=True, timeout=60)


def test_kills_a_child_over_the_cap():
    result = watch(1, sys.executable, "-c", HOG)
    assert result.returncode == 137 and "KILLED" in result.stderr and "hog finished" not in result.stdout


def test_kills_a_grandchild_over_the_cap():
    result = watch(1, "sh", "-c", f'"{sys.executable}" -c "$0"', HOG)
    assert result.returncode == 137 and "hog finished" not in result.stdout


def test_leaves_a_child_under_the_cap():
    result = watch(2, sys.executable, "-c", "b = bytearray(100 * 2**20); print('ok')")
    assert result.returncode == 0 and result.stdout.strip() == "ok"


import os
import signal
import time

SLEEPER = "import os, sys, time\nopen(sys.argv[1], 'w').write(str(os.getpid()))\ntime.sleep(60)\n"


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_for(path):
    for _ in range(100):
        if path.exists() and path.read_text():
            return int(path.read_text())
        time.sleep(0.05)
    raise AssertionError("child never started")


def test_failed_ps_kills_the_child(tmp_path):
    fake = tmp_path / "ps"
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(0o755)
    pidfile = tmp_path / "pid"
    result = subprocess.run([sys.executable, str(WATCHDOG), "1", sys.executable, "-c", SLEEPER, str(pidfile)],
                            capture_output=True, text=True, timeout=30, env={**os.environ, "WATCHDOG_PS": str(fake)})
    assert result.returncode == 1 and "sampling failed" in result.stderr
    assert not alive(wait_for(pidfile))


def test_interrupted_watchdog_kills_the_child(tmp_path):
    pidfile = tmp_path / "pid"
    watchdog = subprocess.Popen([sys.executable, str(WATCHDOG), "1", sys.executable, "-c", SLEEPER, str(pidfile)],
                                stderr=subprocess.PIPE, text=True)
    child = wait_for(pidfile)
    watchdog.send_signal(signal.SIGTERM)
    assert watchdog.wait(timeout=15) == 128 + signal.SIGTERM
    assert not alive(child)


def test_leftover_in_the_group_is_killed_after_the_child_exits(tmp_path):
    pidfile = tmp_path / "pid"
    script = f'"{sys.executable}" -c "$0" "$1" & sleep 1; exit 0'
    result = subprocess.run([sys.executable, str(WATCHDOG), "1", "sh", "-c", script, SLEEPER, str(pidfile)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 1 and "leftovers" in result.stderr
    assert not alive(wait_for(pidfile))


def test_footprint_cap_trips_on_touched_memory():
    # Footprint counts every touched page; 30 x 100 MB passes a 1 GB cap well before the hog finishes.
    result = watch(1, sys.executable, "-c", HOG)
    assert result.returncode == 137 and "footprint" in result.stderr and "over cap" in result.stderr


def test_unreadable_footprint_of_a_live_child_counts_as_over_the_cap(tmp_path):
    pidfile = tmp_path / "pid"
    result = subprocess.run([sys.executable, str(WATCHDOG), "100", sys.executable, "-c", SLEEPER, str(pidfile)],
                            capture_output=True, text=True, timeout=30,
                            env={**os.environ, "WATCHDOG_FAIL_FOOTPRINT": "1"})
    assert result.returncode == 137 and "inf GB over cap" in result.stderr
    assert not alive(wait_for(pidfile))


def test_footprint_reads_this_process():
    sys.path.insert(0, str(WATCHDOG.parent))
    import watchdog
    assert 10 * 2**20 < watchdog.footprint(os.getpid()) < 4 * 2**30
