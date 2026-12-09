"""Undo install.sh: dry run by default; `--yes` stops both agents, stops the helper's processes, removes every path
in the manifest and checks that nothing remains.

Run by uninstall.sh from the checkout as a plain script (standard library only, no package imports, Python 3.9
syntax), never from the root's environment it is about to remove.

Safety: the manifest is the only list of what to remove, and every path in it must be the root or under it, the
manifest's own two labels' plists in ~/Library/LaunchAgents (`<label>.plist`, `<menu_label>.plist`), or its own log
folder `~/Library/Logs/<label>`, with no symlink on the way. Any other path refuses the whole uninstall before anything changes (it errs toward deleting nothing).
Processes are stopped only when their executable is under the root (a process running the root's own Python),
never this process or its parents.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

MANIFEST = "install-manifest.txt"
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
WAIT_S = 10.0


class Refused(Exception):
    """The manifest or the root is not safe to act on; nothing was changed."""


class Manifest:
    def __init__(self, root, label, menu_label, host, port, paths):
        self.root, self.label, self.menu_label = root, label, menu_label
        self.host, self.port, self.paths = host, port, paths

    @property
    def labels(self):
        return [self.label, self.menu_label]


def _real_dir(path: Path, what: str) -> Path:
    if not path.is_absolute():
        raise Refused(f"{what} must be an absolute path")
    resolved = Path(os.path.realpath(path))
    if resolved == Path(resolved.anchor):
        raise Refused(f"{what} must not be the filesystem root")
    return resolved


def _allowed(path: Path, root: Path, home: Path, label: str, menu_label: str) -> bool:
    """Only this install's own paths: never another agent's plist or another app's logs."""
    agents = home / "Library" / "LaunchAgents"
    if path == root or root in path.parents:
        return True
    return path in (agents / f"{label}.plist", agents / f"{menu_label}.plist", home / "Library" / "Logs" / label)


def _check_path(raw: str, root: Path, home: Path, label: str, menu_label: str) -> Path:
    if not raw.startswith("/") or os.path.normpath(raw) != raw:
        raise Refused(f"manifest path is not a plain absolute path: {raw!r}")
    path = Path(raw)
    if not _allowed(path, root, home, label, menu_label):
        raise Refused(f"manifest path is not the root, under it, or this install's own plists and log folder: {raw}")
    # No symlink between the allowed folder and the path's parent: a link could point anywhere.
    if os.path.realpath(path.parent) != str(path.parent):
        raise Refused(f"manifest path goes through a symlink: {raw}")
    return path


def read_manifest(root: Path, home: Path) -> Manifest:
    if root.is_symlink():
        raise Refused("the root must not be a symlink")
    root = _real_dir(root, "the root")
    home = _real_dir(home, "HOME")
    if root == home or root in home.parents:
        raise Refused("the root must not be HOME or above it")
    path = root / MANIFEST
    if path.is_symlink() or not path.is_file():
        raise Refused(f"no manifest at {path}; nothing to do")
    if path.stat().st_uid != os.getuid():
        raise Refused("the manifest belongs to another user")
    values, raw_paths = {}, []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        name, sep, value = line.partition("=")
        if not sep:
            raise Refused(f"manifest line {number} is not NAME=VALUE")
        if name == "path":
            raw_paths.append(value)  # Checked once the labels are known.
        elif name in ("label", "menu_label", "host", "port"):
            if name in values and values[name] != value:
                raise Refused(f"manifest gives {name} twice")
            values[name] = value
        else:
            raise Refused(f"manifest line {number} has an unknown name")
    for name in ("label", "menu_label"):
        if not _LABEL.fullmatch(values.get(name, "")):
            raise Refused(f"manifest {name} must be letters, digits, dot, dash or underscore")
    paths = [_check_path(raw, root, home, values["label"], values["menu_label"]) for raw in raw_paths]
    port = values.get("port", "")
    if not port.isdigit() or not 1 <= int(port) <= 65535:
        raise Refused("manifest port must be 1 to 65535")
    host = values.get("host", "")
    if not host:
        raise Refused("manifest host is missing")
    return Manifest(root, values["label"], values["menu_label"], host, int(port), paths)


# Real system access, each replaceable in tests.

def launchctl_run(args):
    """launchctl from LAUNCHCTL or PATH, so tests can put a fake first."""
    command = os.environ.get("LAUNCHCTL", "launchctl")
    return subprocess.run([command, *args], capture_output=True, text=True, check=False)


def ps_processes():
    """(pid, command line) for every process this user can see."""
    result = subprocess.run(["/bin/ps", "-axww", "-o", "pid=,command="], capture_output=True, text=True,
                            check=True)
    rows = []
    for line in result.stdout.splitlines():
        pid, _, command = line.strip().partition(" ")
        if pid.isdigit():
            rows.append((int(pid), command.strip()))
    return rows


def is_listening(host, port):
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def _ancestors():
    """This process and its parents, which are never stopped (the shell running uninstall.sh names the root)."""
    pids, pid = {os.getpid()}, os.getppid()
    for _ in range(64):
        if pid <= 1 or pid in pids:
            break
        pids.add(pid)
        try:
            out = subprocess.run(["/bin/ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True,
                                 check=False).stdout.strip()
        except OSError:
            break
        if not out.isdigit():
            break
        pid = int(out)
    return pids


def ours(processes, root: Path, exclude):
    prefix = str(root) + "/"
    return [(pid, command) for pid, command in processes() if command.startswith(prefix) and pid not in exclude]


def stop_processes(processes, kill, root, exclude, sleep):
    """SIGTERM each, wait, then SIGKILL what is left. Returns the processes still running."""
    for signal_number in (signal.SIGTERM, signal.SIGKILL):
        found = ours(processes, root, exclude)
        if not found:
            return []
        for pid, _ in found:
            try:
                kill(pid, signal_number)
            except ProcessLookupError:
                pass
        waited = 0.0
        while waited < WAIT_S and ours(processes, root, exclude):
            sleep(0.2)
            waited += 0.2
    return ours(processes, root, exclude)


def _remove(path: Path):
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _disabled(text, label):
    return re.search(r'"' + re.escape(label) + r'"\s*=>\s*(disabled|true)\b', text) is not None


def main(argv=None, *, home=None, launchctl=launchctl_run, processes=ps_processes, kill=os.kill,
         listening=is_listening, sleep=time.sleep, out=None):
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="uninstall.sh", description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path,
                        default=Path.home() / "Library" / "Application Support" / "uchiyomi-vision")
    parser.add_argument("--yes", action="store_true", help="act; without it, only show what would be done")
    args = parser.parse_args(argv)
    home = Path(home if home is not None else Path.home())
    try:
        manifest = read_manifest(args.root, home)
    except (Refused, OSError) as error:
        print(f"uninstall: refused, nothing changed: {error}", file=sys.stderr)
        return 2
    uid = os.getuid()
    exclude = _ancestors() if processes is ps_processes else {os.getpid()}
    paths = sorted(manifest.paths, key=lambda p: len(p.parts), reverse=True)
    if not args.yes:
        print(f"Would stop and clear agents: {', '.join(manifest.labels)}", file=out)
        for pid, _ in ours(processes, manifest.root, exclude):
            print(f"Would stop process {pid} (runs from the root)", file=out)
        for path in paths:
            if os.path.lexists(path):
                print(f"Would remove {path}", file=out)
        print("Dry run: nothing changed. Run again with --yes to uninstall.", file=out)
        return 0

    listed = launchctl(["print-disabled", f"gui/{uid}"])
    for label in manifest.labels:
        launchctl(["bootout", f"gui/{uid}/{label}"])  # Not loaded is fine: the checks below decide.
        # Clears a disabled entry left by Stop, and only then: `enable` leaves an `enabled` override entry instead,
        # which launchctl can't delete (harmless). If the list can't be read, enable anyway (errs toward clearing).
        if listed.returncode != 0 or _disabled(listed.stdout, label):
            launchctl(["enable", f"gui/{uid}/{label}"])
    failures = []
    left = stop_processes(processes, kill, manifest.root, exclude, sleep)
    failures += [f"process {pid} still runs from the root" for pid, _ in left]
    for path in paths:
        try:
            _remove(path)
            print(f"Removed {path}", file=out)
        except OSError as error:
            failures.append(f"could not remove {path}: {error.strerror}")

    # Checks.
    if not left:
        failures += [f"process {pid} still runs from the root"
                     for pid, _ in ours(processes, manifest.root, exclude)]
    if listening(manifest.host, manifest.port):
        failures.append(f"something still listens on port {manifest.port}")
    for label in manifest.labels:
        if launchctl(["print", f"gui/{uid}/{label}"]).returncode == 0:
            failures.append(f"launchd still has {label} loaded")
    disabled = launchctl(["print-disabled", f"gui/{uid}"])
    for label in manifest.labels:
        if disabled.returncode != 0 or _disabled(disabled.stdout, label):
            failures.append(f"launchd still lists {label} as disabled")
    failures += [f"{path} still exists" for path in paths if os.path.lexists(path)]
    for failure in failures:
        print(f"uninstall: check failed: {failure}", file=sys.stderr)
    if failures:
        return 1
    print("Uninstalled; nothing remains.", file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
