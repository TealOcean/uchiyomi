"""Standard-library-only cleanup, callable even after the uv environment is gone."""

import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

if __package__:
    from .ray_temp import check_ray_temp, ray_temp_dir
else:  # cleanup.sh runs this file directly after the uv environment is gone.
    from ray_temp import check_ray_temp, ray_temp_dir


def processes():
    result = subprocess.run(["ps", "-ww", "-axo", "pid=,ppid=,stat=,command="], capture_output=True, text=True, check=True)
    rows = {}
    for line in result.stdout.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) == 4:
            pid, parent, state, command = parts
            rows[int(pid)] = (int(parent), state, command)
    return rows


def matching(root):
    rows = processes()
    root_pattern = re.compile(re.escape(str(root)) + r"(?=[/\s'\"]|$)")
    protected = {os.getpid()}
    current = os.getpid()
    while current in rows and rows[current][0] not in protected:
        current = rows[current][0]
        protected.add(current)
    return {pid for pid, (_, state, command) in rows.items()
            if pid not in protected and not state.startswith("Z") and root_pattern.search(command)}


def listening(port):
    for host in ("127.0.0.1", "::1"):
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return True
        except (ConnectionRefusedError, TimeoutError):
            pass
        except OSError as error:
            # IPv6 may be unavailable; other unexpected failures must be reported.
            import errno
            if error.errno not in (errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL, errno.ENETUNREACH):
                raise
    return False


def main():
    value = os.environ.get("VISION_BENCH_ROOT", "").strip()
    if not value:
        raise ValueError("VISION_BENCH_ROOT is required")
    root = Path(value).expanduser().resolve()
    home = Path.home().resolve()
    if root == Path(root.anchor) or root == home or root in home.parents:
        raise ValueError("refusing unsafe VISION_BENCH_ROOT")
    marker = root / ".vision-bench-root"
    if marker.is_symlink() or not marker.is_file():
        raise ValueError("refusing VISION_BENCH_ROOT without a regular .vision-bench-root marker in the root itself")
    temporary = ray_temp_dir()
    check_ray_temp(temporary)  # Refuse an unowned second root before any actions.
    ports = sorted({int(line) for ports_file in (root / "ports.txt", temporary / "ports.txt")
                    if ports_file.exists() for line in ports_file.read_text().splitlines() if line.strip()})
    if any(not 1 <= port <= 65535 for port in ports):
        raise ValueError("invalid port in ports.txt")
    owns_ray = (root / ".ray-created").is_file()
    def matching_roots():
        # A failed process inventory is fatal, never an empty list.
        return matching(root) | matching(temporary)

    targets = matching_roots()
    print(f"{'cleanup' if '--yes' in sys.argv else 'dry run'}: root={root}; Ray temp={temporary}; processes={sorted(targets)}; ports={ports}; remove .ray={owns_ray}")
    if "--yes" not in sys.argv:
        for port in ports:
            if listening(port):
                print(f"port {port} is still listening (verification only)")
        return
    for pid in targets:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 10
    while matching_roots() and time.monotonic() < deadline:
        time.sleep(0.1)
    # Re-inventory: don't kill a reused PID unless its command still matches.
    for pid in matching_roots():
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 2
    while matching_roots() and time.monotonic() < deadline:
        time.sleep(0.1)
    if matching_roots():
        raise RuntimeError("matching processes remain")
    if owns_ray and (home / ".ray").exists():
        shutil.rmtree(home / ".ray")
    # Recheck immediately before removal; never create or claim this folder.
    if check_ray_temp(temporary):
        shutil.rmtree(temporary)
    if root.exists():
        shutil.rmtree(root)
    failures = []
    if matching_roots():
        failures.append("matching processes remain")
    for port in ports:
        if listening(port):
            failures.append(f"port {port} is still listening")
    if os.path.lexists(temporary):
        failures.append("Ray temp folder remains")
    if root.exists():
        failures.append("root still exists")
    if owns_ray and (home / ".ray").exists():
        failures.append("kit-created .ray remains")
    if failures:
        raise RuntimeError("; ".join(failures))
    print("verified: no matching processes, no recorded listeners, root and Ray temp removed")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"cleanup failed: {error}", file=sys.stderr)
        sys.exit(1)
