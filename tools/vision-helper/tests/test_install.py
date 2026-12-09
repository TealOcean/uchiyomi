"""install.sh, uninstall.sh and the modules behind them. Everything lives under tmp_path: HOME, the root, the
LaunchAgents and Logs folders. `launchctl` and `uv` are fakes on PATH that record their argv; no real launchd
domain, no network, no uv."""

import hashlib
import inspect
import os
from pathlib import Path
import plistlib
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile

import pytest

from vhelper import front, installer, lifecycle, plists, uninstall
from vhelper.config import Config
from vhelper.front import config_from_root, read_env_file
from vhelper.lifecycle import Lifecycle
from vhelper.pages import DRAIN_S

HELPER = Path(__file__).resolve().parents[1]
INSTALL = HELPER / "install.sh"
UNINSTALL = HELPER / "uninstall.sh"
KEY = "test-key-" + "k" * 40
LABEL, MENU = "test-vision", "test-vision-menu"


def cfg(root, label=LABEL, menu_label=MENU):
    return Config(root=Path(root), listen_host="127.0.0.1", listen_port=8123, key=KEY, idle_s=300.0,
                  restart_after_pages=100, max_gb=10.0, label=label, menu_label=menu_label)


# plists.render


def environment(root):
    # The copied code first: uv installs the kit as a plain copy without its pins.toml, so the worker (which
    # inherits the front end's environment) must import the copied kit.
    code = root / "code/tools"
    return {"HF_HUB_OFFLINE": "1", "PYTHONPATH": f"{code / 'vision-helper'}:{code / 'vision-bench'}"}


def test_render_front(tmp_path):
    root, home = tmp_path / "root", tmp_path / "home"
    data = plists.render(cfg(root), "front", home=home)
    plist = plistlib.loads(data)
    assert plist["Label"] == LABEL
    assert plist["ProgramArguments"] == [str(root / "venv/bin/python"), "-m", "vhelper.front", "--root", str(root)]
    assert plist["KeepAlive"] is True and plist["RunAtLoad"] is True
    assert plist["ExitTimeOut"] == 30  # Above the front end's drain of step-2 work on stop; see the next test.
    assert "LimitLoadToSessionType" not in plist
    assert plist["WorkingDirectory"] == str(root / "code/tools/vision-helper")
    logs = home / "Library/Logs" / LABEL
    assert Path(plist["StandardOutPath"]).parent == logs and Path(plist["StandardErrorPath"]).parent == logs
    assert plist["StandardOutPath"] != plist["StandardErrorPath"]
    assert plist["EnvironmentVariables"] == environment(root)
    assert KEY.encode() not in data


def test_stop_fits_exit_timeout(tmp_path):
    """Stop's worst case, every wait at its coded bound, must end at least 2 s inside launchd's ExitTimeOut (after
    which launchd kills the front end): main's poll for the signal; the drain; an op in flight waiting for the
    worker's exit status; the worker's stop (SIGTERM, wait, SIGKILL, wait); the HTTP server's poll; and the joins of
    the HTTP and control threads."""
    exit_timeout = plistlib.loads(plists.render(cfg(tmp_path / "root"), "front", home=tmp_path / "home"))["ExitTimeOut"]
    stop_timeout = inspect.signature(Lifecycle).parameters["stop_timeout"].default
    worst = (front.MAIN_POLL_S + DRAIN_S + lifecycle.EXIT_STATUS_WAIT_S + 2 * stop_timeout + front.POLL_S
             + 2 * front.THREAD_JOIN_S)
    assert worst + 2 <= exit_timeout


def test_render_menu(tmp_path):
    root, home = tmp_path / "root", tmp_path / "home"
    data = plists.render(cfg(root), "menu", home=home)
    plist = plistlib.loads(data)
    assert plist["Label"] == MENU
    assert plist["ProgramArguments"] == [str(root / "venv/bin/python"), "-m", "vhelper.menu", "--root", str(root)]
    assert plist["LimitLoadToSessionType"] == "Aqua"
    assert plist["RunAtLoad"] is True and "KeepAlive" not in plist
    assert plist["WorkingDirectory"] == str(root / "code/tools/vision-helper")
    logs = home / "Library/Logs" / LABEL
    assert Path(plist["StandardOutPath"]).parent == logs and Path(plist["StandardErrorPath"]).parent == logs
    front = plistlib.loads(plists.render(cfg(root), "front", home=home))
    assert {plist["StandardOutPath"], plist["StandardErrorPath"]}.isdisjoint(
        {front["StandardOutPath"], front["StandardErrorPath"]})
    assert plist["EnvironmentVariables"] == environment(root)
    assert KEY.encode() not in data


def test_render_refuses_unknown_kind(tmp_path):
    with pytest.raises(ValueError):
        plists.render(cfg(tmp_path), "worker", home=tmp_path)


# installer: helper.env and weights


def test_write_env_is_private_and_readable_by_front(tmp_path, capsys):
    root = tmp_path / "root"
    root.mkdir()
    installer.write_env(root, host="127.0.0.1", port=8123, label=LABEL, menu_label=MENU, key=KEY)
    path = root / "helper.env"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert read_env_file(path) == {"VISION_LISTEN_HOST": "127.0.0.1", "VISION_LISTEN_PORT": "8123",
                                   "VISION_KEY": KEY, "VISION_LABEL": LABEL, "VISION_MENU_LABEL": MENU}
    assert config_from_root(root, {}).key == KEY
    with pytest.raises(FileExistsError):
        installer.write_env(root, host="127.0.0.1", port=8123, label=LABEL, menu_label=MENU, key=KEY)
    assert KEY not in capsys.readouterr().out


def test_new_key_is_long_and_random():
    first, second = installer.new_key({}), installer.new_key({})
    assert first != second and len(first) >= 32
    assert installer.new_key({"VISION_KEY": KEY}) == KEY
    with pytest.raises(ValueError):
        installer.new_key({"VISION_KEY": "short"})


def write_pins(path, pins):
    lines = []
    for name, files in pins.items():
        lines += [f'[pins."{name}"]', 'repo = "test/repo"', f'revision = "{"a" * 40}"', f'[pins."{name}".files]']
        lines += [f'"{file}" = "{digest}"' for file, digest in files.items()]
    path.write_text("\n".join(lines) + "\n")


def fake_weights(folder, names=installer.NEEDED):
    """A kit models folder with one small file per needed pin, and the pins that match it."""
    pins = {}
    for name in names:
        data = f"weights of {name}".encode()
        (folder / name / "sub").mkdir(parents=True)
        (folder / name / "sub" / "model.safetensors").write_bytes(data)
        pins[name] = {"sub/model.safetensors": hashlib.sha256(data).hexdigest()}
    (folder / "baberu").mkdir()
    (folder / "baberu" / "other.onnx").write_bytes(b"not needed")
    return pins


def test_copy_weights_copies_needed_pins_and_checks_hashes(tmp_path):
    source, models, pins_path = tmp_path / "kept", tmp_path / "root" / "models", tmp_path / "pins.toml"
    write_pins(pins_path, fake_weights(source))
    installer.copy_weights(source, models, pins_path)
    assert sorted(p.name for p in models.iterdir()) == sorted(installer.NEEDED)
    for name in installer.NEEDED:
        assert (models / name / "sub/model.safetensors").read_bytes() == f"weights of {name}".encode()


def test_copy_weights_refuses_a_wrong_hash(tmp_path):
    source, models, pins_path = tmp_path / "kept", tmp_path / "root" / "models", tmp_path / "pins.toml"
    write_pins(pins_path, fake_weights(source))
    (source / "lama" / "sub" / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        installer.copy_weights(source, models, pins_path)


def test_copy_weights_refuses_a_missing_file_or_symlink(tmp_path):
    source, pins_path = tmp_path / "kept", tmp_path / "pins.toml"
    write_pins(pins_path, fake_weights(source))
    (source / "hayai" / "sub" / "model.safetensors").unlink()
    with pytest.raises(ValueError):
        installer.copy_weights(source, tmp_path / "a" / "models", pins_path)
    target = tmp_path / "elsewhere"
    target.write_bytes(b"weights of hayai")
    (source / "hayai" / "sub" / "model.safetensors").symlink_to(target)
    with pytest.raises(ValueError):
        installer.copy_weights(source, tmp_path / "b" / "models", pins_path)


def test_copy_weights_with_the_kit_pins_refuses_fakes(tmp_path):
    source = tmp_path / "kept"
    fake_weights(source)
    # The kit's real pins name real weights: these fakes fail its hash check.
    with pytest.raises(ValueError):
        installer.copy_weights(source, tmp_path / "models", HELPER.parent / "vision-bench/vbench/pins.toml")


# uninstall: refusals, processes and checks, with fakes


class FakeLaunchctl:
    def __init__(self, loaded=(), disabled=""):
        self.calls, self.loaded, self.disabled = [], set(loaded), disabled

    def enabled(self, label):
        """What launchctl enable does: the label's disabled entry becomes an enabled one."""
        self.disabled = re.sub(r'"' + re.escape(label) + r'"\s*=>\s*(disabled|true)\b', f'"{label}" => enabled',
                               self.disabled)

    def __call__(self, args):
        self.calls.append(list(args))
        if args[0] == "print":
            code = 0 if args[1].rsplit("/", 1)[-1] in self.loaded else 113
            return subprocess.CompletedProcess(args, code, "", "")
        if args[0] == "print-disabled":
            return subprocess.CompletedProcess(args, 0, self.disabled, "")
        if args[0] == "bootout":
            self.loaded.discard(args[1].rsplit("/", 1)[-1])
        if args[0] == "enable":
            self.enabled(args[1].rsplit("/", 1)[-1])
        return subprocess.CompletedProcess(args, 0, "", "")


class FakeProcesses:
    def __init__(self, table):
        self.table = dict(table)
        self.killed = []

    def list(self):
        return sorted(self.table.items())

    def kill(self, pid, sig):
        self.killed.append((pid, sig))
        self.table.pop(pid, None)


def make_install(tmp_path, extra=()):
    """A minimal installed layout and its manifest, as install.sh writes them."""
    home = tmp_path / "home"
    root = tmp_path / "root"
    agents, logs = home / "Library/LaunchAgents", home / "Library/Logs"
    for folder in (root / "code", agents, logs / LABEL):
        folder.mkdir(parents=True)
    paths = [root, root / "code", agents / f"{LABEL}.plist", agents / f"{MENU}.plist", logs / LABEL]
    for plist in paths[2:4]:
        plist.write_bytes(b"<plist/>")
    lines = [f"label={LABEL}", f"menu_label={MENU}", "host=127.0.0.1", "port=8123"]
    lines += [f"path={p}" for p in [*paths, *extra]]
    (root / uninstall.MANIFEST).write_text("\n".join(lines) + "\n")
    return home, root, paths


def run_uninstall(tmp_path, home, root, *, yes=True, launchctl=None, procs=None, listening=lambda h, p: False):
    launchctl = launchctl or FakeLaunchctl(loaded={LABEL, MENU})
    procs = procs or FakeProcesses({})
    argv = ["--root", str(root)] + (["--yes"] if yes else [])
    code = uninstall.main(argv, home=home, launchctl=launchctl, processes=procs.list, kill=procs.kill,
                          listening=listening, sleep=lambda s: None)
    return code, launchctl, procs


def test_uninstall_removes_listed_paths(tmp_path):
    home, root, paths = make_install(tmp_path)
    code, launchctl, _ = run_uninstall(tmp_path, home, root)
    assert code == 0
    assert not any(os.path.lexists(p) for p in paths)
    uid = os.getuid()
    for label in (LABEL, MENU):
        assert ["bootout", f"gui/{uid}/{label}"] in launchctl.calls
    assert (home / "Library/LaunchAgents").is_dir() and (home / "Library/Logs").is_dir()


def test_uninstall_dry_run_changes_nothing(tmp_path):
    home, root, paths = make_install(tmp_path)
    procs = FakeProcesses({4242: f"{root}/venv/bin/python -m vhelper.front --root {root}"})
    code, launchctl, procs = run_uninstall(tmp_path, home, root, yes=False, procs=procs)
    assert code == 0
    assert all(p.exists() for p in paths)
    assert launchctl.calls == [] and procs.killed == []


@pytest.mark.parametrize("foreign", ["/etc/hosts", "{home}/Documents", "{home}/Library/LaunchAgents",
                                     "{home}/Library/LaunchAgents/../decoy", "{tmp}/decoy", "relative/path",
                                     "{home}/Library/Logs"])
def test_uninstall_refuses_a_foreign_path(tmp_path, foreign):
    decoy = tmp_path / "decoy"
    decoy.write_text("keep me")
    (tmp_path / "home" / "Documents").mkdir(parents=True)
    foreign = foreign.format(home=tmp_path / "home", tmp=tmp_path)
    home, root, paths = make_install(tmp_path, extra=[foreign])
    code, launchctl, procs = run_uninstall(tmp_path, home, root)
    assert code != 0
    assert decoy.read_text() == "keep me" and (home / "Documents").is_dir()
    assert all(p.exists() for p in paths)
    assert launchctl.calls == [] and procs.killed == []


@pytest.mark.parametrize("other", ["Library/LaunchAgents/com.other.agent.plist", "Library/Logs/OtherApp"])
def test_uninstall_refuses_another_agents_plist_or_logs(tmp_path, other):
    """Only the manifest's own labels' plists and log folder may go, never another agent's (M3)."""
    target = tmp_path / "home" / other
    home, root, paths = make_install(tmp_path, extra=[target])
    if target.suffix == ".plist":
        target.write_text("keep me")
    else:
        target.mkdir()
        (target / "log.txt").write_text("keep me")
    code, launchctl, procs = run_uninstall(tmp_path, home, root)
    assert code != 0
    assert target.exists() and all(p.exists() for p in paths)
    assert launchctl.calls == [] and procs.killed == []


def test_uninstall_refuses_a_path_through_a_symlink(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious").write_text("keep me")
    home, root, paths = make_install(tmp_path, extra=[tmp_path / "root/link/precious"])
    (root / "link").symlink_to(outside)
    code, _, _ = run_uninstall(tmp_path, home, root)
    assert code != 0
    assert (outside / "precious").read_text() == "keep me"


@pytest.mark.parametrize("line", ["label=bad label", "menu_label=a/b", "port=http", "label="])
def test_uninstall_refuses_bad_manifest_values(tmp_path, line):
    home, root, paths = make_install(tmp_path)
    manifest = root / uninstall.MANIFEST
    manifest.write_text(manifest.read_text() + line + "\n")
    code, launchctl, _ = run_uninstall(tmp_path, home, root)
    assert code != 0 and launchctl.calls == []
    assert all(p.exists() for p in paths)


def test_uninstall_without_manifest_does_nothing(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    code, launchctl, _ = run_uninstall(tmp_path, tmp_path / "home", root)
    assert code != 0 and root.is_dir() and launchctl.calls == []


def test_uninstall_stops_only_processes_under_the_root(tmp_path):
    home, root, _ = make_install(tmp_path)
    ours = {101: f"{root}/venv/bin/python -m vhelper.front --root {root}",
            102: f"{root}/venv/bin/python -m vhelper.worker --socket {root}/run/worker.sock"}
    theirs = {201: f"vim {root}/helper.env", 202: "/usr/bin/python3 -m http.server",
              os.getpid(): f"{root}/venv/bin/python uninstall --root {root}"}
    procs = FakeProcesses({**ours, **theirs})
    code, _, procs = run_uninstall(tmp_path, home, root, procs=procs)
    assert code == 0
    assert {pid for pid, _ in procs.killed} == set(ours)
    assert all(sig == signal.SIGTERM for _, sig in procs.killed)


def test_uninstall_kills_a_process_that_ignores_term(tmp_path):
    home, root, _ = make_install(tmp_path)

    class Stubborn(FakeProcesses):
        def kill(self, pid, sig):
            self.killed.append((pid, sig))
            if sig == signal.SIGKILL:
                self.table.pop(pid, None)

    procs = Stubborn({101: f"{root}/venv/bin/python -m vhelper.front --root {root}"})
    code, _, procs = run_uninstall(tmp_path, home, root, procs=procs)
    assert code == 0
    assert procs.killed == [(101, signal.SIGTERM), (101, signal.SIGKILL)]


def test_uninstall_fails_when_a_process_survives(tmp_path):
    home, root, _ = make_install(tmp_path)

    class Immortal(FakeProcesses):
        def kill(self, pid, sig):
            self.killed.append((pid, sig))

    procs = Immortal({101: f"{root}/venv/bin/python -m vhelper.front --root {root}"})
    code, _, _ = run_uninstall(tmp_path, home, root, procs=procs)
    assert code != 0


def test_uninstall_fails_when_the_port_still_listens(tmp_path):
    home, root, _ = make_install(tmp_path)
    seen = []
    code, _, _ = run_uninstall(tmp_path, home, root, listening=lambda h, p: seen.append((h, p)) or True)
    assert code != 0 and seen == [("127.0.0.1", 8123)]


def test_uninstall_fails_when_an_agent_stays_loaded(tmp_path):
    home, root, _ = make_install(tmp_path)

    class Sticky(FakeLaunchctl):
        def __call__(self, args):
            if args[0] == "bootout":
                self.calls.append(list(args))
                return subprocess.CompletedProcess(args, 5, "", "")
            return super().__call__(args)

    code, _, _ = run_uninstall(tmp_path, home, root, launchctl=Sticky(loaded={MENU}))
    assert code != 0


@pytest.mark.parametrize("entry", [f'"{LABEL}" => disabled', f'"{MENU}" => true'])
def test_uninstall_fails_when_the_disabled_entry_stays(tmp_path, entry):
    home, root, _ = make_install(tmp_path)
    disabled = f'disabled services = {{\n\t"other" => disabled\n\t{entry}\n}}\n'

    class Stuck(FakeLaunchctl):
        def enabled(self, label):
            pass  # The enable doesn't take.

    code, _, _ = run_uninstall(tmp_path, home, root, launchctl=Stuck(disabled=disabled))
    assert code != 0


@pytest.mark.parametrize("entry", [f'"{LABEL}" => disabled', f'"{MENU}" => true'])
def test_uninstall_enables_only_a_disabled_label(tmp_path, entry):
    """A Stop leaves its label disabled: only that label gets `enable`, which leaves a permanent `enabled` override
    entry, and the final check passes."""
    home, root, _ = make_install(tmp_path)
    disabled = f'disabled services = {{\n\t"other" => disabled\n\t{entry}\n}}\n'
    code, launchctl, _ = run_uninstall(tmp_path, home, root, launchctl=FakeLaunchctl(disabled=disabled))
    assert code == 0
    label = entry.split('"')[1]
    enables = [call for call in launchctl.calls if call[0] == "enable"]
    assert enables == [["enable", f"gui/{os.getuid()}/{label}"]]


@pytest.mark.parametrize("listed", ["", f'disabled services = {{\n\t"{LABEL}" => enabled\n\t"{MENU}" => false\n'
                                        f'\t"{LABEL}x" => disabled\n}}\n'])
def test_uninstall_does_not_enable_an_enabled_or_absent_label(tmp_path, listed):
    """No Stop happened: no `enable`, so no override entry is left behind."""
    home, root, _ = make_install(tmp_path)
    code, launchctl, _ = run_uninstall(tmp_path, home, root, launchctl=FakeLaunchctl(disabled=listed))
    assert code == 0
    assert not [call for call in launchctl.calls if call[0] == "enable"]


def test_uninstall_passes_with_an_enabled_entry(tmp_path):
    home, root, _ = make_install(tmp_path)
    enabled = f'disabled services = {{\n\t"{LABEL}" => enabled\n\t"{MENU}" => false\n}}\n'
    code, _, _ = run_uninstall(tmp_path, home, root, launchctl=FakeLaunchctl(disabled=enabled))
    assert code == 0


# install.sh and uninstall.sh end to end, with fakes on PATH


@pytest.fixture
def shell(tmp_path):
    """HOME, fakes and the weights folder under tmp_path; returns a runner for the scripts."""
    home, bin_dir, calls = tmp_path / "home", tmp_path / "bin", tmp_path / "calls"
    for folder in (home, bin_dir, calls):
        folder.mkdir()
    weights = tmp_path / "kept-models"
    pins_path = tmp_path / "test-pins.toml"
    write_pins(pins_path, fake_weights(weights))
    (bin_dir / "launchctl").write_text(f"""#!/bin/sh
printf '%s\\n' "$*" >> {shlex.quote(str(calls / "launchctl"))}
case "$1" in
  print) exit 113 ;;
  print-disabled) if [ -f {shlex.quote(str(calls / "disabled"))} ]; then cat {shlex.quote(str(calls / "disabled"))}; fi; exit 0 ;;
esac
exit 0
""")
    # Stands in for `uv sync`: records its argv and environment, makes the venv's python run this interpreter, and
    # swaps the copied kit's pins for the test pins that match the fake weights (the real pins name real weights).
    (bin_dir / "uv").write_text(f"""#!/bin/sh
printf '%s\\n' "$*" >> {shlex.quote(str(calls / "uv"))}
printf 'UV_PROJECT_ENVIRONMENT=%s\\nUV_CACHE_DIR=%s\\n' "$UV_PROJECT_ENVIRONMENT" "$UV_CACHE_DIR" \
  >> {shlex.quote(str(calls / "uv-env"))}
project=""
while [ $# -gt 0 ]; do
  if [ "$1" = --project ]; then project=$2; fi
  shift
done
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
printf '#!/bin/sh\nexec %s "$@"\n' {shlex.quote(shlex.quote(sys.executable))} > "$UV_PROJECT_ENVIRONMENT/bin/python"
chmod 755 "$UV_PROJECT_ENVIRONMENT/bin/python"
cp {shlex.quote(str(pins_path))} "$project/../vision-bench/vbench/pins.toml"
""")
    for fake in bin_dir.iterdir():
        fake.chmod(0o755)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = {"HOME": str(home), "PATH": f"{bin_dir}:/usr/bin:/bin", "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
            "LANG": "C"}
    # The root's sockets must fit macOS's 103-byte limit, and pytest's tmp_path on macOS is too long for that, so the
    # root goes in a short folder of its own, removed afterwards.
    short = Path(os.path.realpath(tempfile.mkdtemp(prefix="vh-", dir="/tmp")))

    class Shell:
        def __init__(self):
            self.home, self.calls, self.weights, self.port = home, calls, weights, port
            self.short = short
            self.root = short / "root"

        def install(self, *args, env=None, weights=True):
            argv = ["--root", str(self.root), "--label", LABEL, "--menu-label", MENU, "--host", "127.0.0.1",
                    "--port", str(port), "--python", sys.executable, *args]
            if weights:
                argv += ["--weights-from", str(weights_dir())]
            return subprocess.run(["/bin/bash", str(INSTALL), *argv], env={**base, **(env or {})},
                                  capture_output=True, text=True, timeout=120)

        def uninstall(self, *args):
            return subprocess.run(["/bin/bash", str(UNINSTALL), "--root", str(self.root), "--python",
                                   sys.executable, *args], env=base, capture_output=True, text=True, timeout=120)

        def launchctl(self):
            path = calls / "launchctl"
            return path.read_text().splitlines() if path.exists() else []

        def manifest_paths(self):
            text = (self.root / "install-manifest.txt").read_text()
            return [Path(line[len("path="):]) for line in text.splitlines() if line.startswith("path=")]

    def weights_dir():
        return weights

    yield Shell()
    shutil.rmtree(short)


def snapshot(folder):
    return sorted((str(p), p.is_dir() or p.read_bytes()) for p in Path(folder).rglob("*"))


def test_install_creates_and_lists_everything(shell):
    result = shell.install(env={"VISION_KEY": KEY})
    assert result.returncode == 0, result.stderr
    root = shell.root
    listed = shell.manifest_paths()
    agents, logs = shell.home / "Library/LaunchAgents", shell.home / "Library/Logs" / LABEL
    expected = {root, root / "code", root / "venv", root / "uv-cache", root / "models", root / "helper.env",
                root / "install-manifest.txt", agents / f"{LABEL}.plist", agents / f"{MENU}.plist", logs}
    assert expected <= set(listed)
    assert all(p.exists() for p in listed)
    # Code copy: the helper and the kit side by side, sources only.
    code = root / "code/tools"
    assert (code / "vision-helper/vhelper/front.py").is_file() and (code / "vision-bench/vbench/pins.py").is_file()
    for junk in ("__pycache__", ".venv", "build", "results"):
        assert not list(code.rglob(junk))
    assert not list(code.rglob("*.egg-info"))
    # uv: locked sync of the copied helper, environment and cache in the root.
    assert (shell.calls / "uv").read_text().split() [:2] == ["sync", "--locked"]
    assert f"--project {code / 'vision-helper'}" in (shell.calls / "uv").read_text()
    assert (shell.calls / "uv-env").read_text() == f"UV_PROJECT_ENVIRONMENT={root / 'venv'}\nUV_CACHE_DIR={root / 'uv-cache'}\n"
    # Weights: the needed pins, copied.
    assert sorted(p.name for p in (root / "models").iterdir()) == sorted(installer.NEEDED)
    # helper.env: private, in front.py's format.
    assert stat.S_IMODE((root / "helper.env").stat().st_mode) == 0o600
    loaded = config_from_root(root, {})
    assert (loaded.listen_host, loaded.listen_port, loaded.key) == ("127.0.0.1", shell.port, KEY)
    assert (loaded.label, loaded.menu_label) == (LABEL, MENU)
    # Plists: parse, and the key is only in helper.env and printed once.
    assert plistlib.loads((agents / f"{LABEL}.plist").read_bytes())["KeepAlive"] is True
    assert plistlib.loads((agents / f"{MENU}.plist").read_bytes())["LimitLoadToSessionType"] == "Aqua"
    assert result.stdout.count(KEY) == 1 and KEY not in result.stderr
    for path in [agents / f"{LABEL}.plist", agents / f"{MENU}.plist", root / "install-manifest.txt"]:
        assert KEY not in path.read_text()
    # Both agents loaded through the fake launchctl: a fresh label needs only bootstrap, and an `enable` would
    # leave an override entry behind that uninstall can't delete.
    uid = os.getuid()
    assert shell.launchctl() == [f"print-disabled gui/{uid}",
                                 *(f"bootstrap gui/{uid} {agents / (label + '.plist')}" for label in (LABEL, MENU))]


@pytest.mark.parametrize("entry", [f'"{LABEL}" => disabled', f'"{MENU}" => true'])
def test_install_refuses_a_disabled_label(shell, entry):
    """A label still disabled (a Stop never undone, an uninstall that didn't finish) would make bootstrap fail
    after everything is made: refused before anything is created, naming the way out."""
    (shell.calls / "disabled").write_text(f'disabled services = {{\n\t"other" => disabled\n\t{entry}\n}}\n')
    result = shell.install()
    assert result.returncode != 0
    label = entry.split('"')[1]
    assert f"launchctl enable gui/{os.getuid()}/{label}" in result.stderr and "uninstall.sh" in result.stderr
    assert not shell.root.exists() and not (shell.home / "Library").exists()
    assert shell.launchctl() == [f"print-disabled gui/{os.getuid()}"]


def test_install_passes_with_enabled_labels(shell):
    (shell.calls / "disabled").write_text(
        f'disabled services = {{\n\t"{LABEL}" => enabled\n\t"{MENU}" => false\n\t"{LABEL}x" => disabled\n}}\n')
    result = shell.install()
    assert result.returncode == 0, result.stderr


def test_install_generates_a_key_and_prints_it_once(shell):
    result = shell.install()
    assert result.returncode == 0, result.stderr
    key = read_env_file(shell.root / "helper.env")["VISION_KEY"]
    assert len(key) >= 32 and result.stdout.count(key) == 1


def test_install_refuses_an_existing_root(shell):
    shell.root.mkdir()
    (shell.root / "keep").write_text("mine")
    result = shell.install()
    assert result.returncode != 0
    assert [p.name for p in shell.root.iterdir()] == ["keep"]
    assert shell.launchctl() == [] and not (shell.home / "Library").exists()


@pytest.mark.parametrize("extra", [0, 1])
def test_install_refuses_a_root_too_long_for_its_sockets(shell, extra):
    """macOS socket paths hold at most 103 bytes. A root whose run/control.sock (the longer of the two sockets),
    resolved as the front end builds it, is over that is refused before anything is created; one at 103 installs."""
    resolved = os.path.realpath(shell.short)
    name = "r" * (103 - len(f"{resolved}//run/control.sock".encode()) + extra)
    shell.root = shell.short / name
    assert len(f"{resolved}/{name}/run/control.sock".encode()) == 103 + extra
    result = shell.install()
    if extra:
        assert result.returncode != 0
        assert "--root" in result.stderr and "103" in result.stderr
        assert not shell.root.exists() and shell.launchctl() == [] and not (shell.home / "Library").exists()
    else:
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("args", [["--host", "0.0.0.0"], ["--host", "::"], ["--host", ""],
                                  ["--host", "::ffff:0.0.0.0"], ["--host", "::FFFF:0:0"], ["--host", "0::0"],
                                  ["--label", "bad label"], ["--label", "a/b"], ["--menu-label", "x;y"],
                                  ["--menu-label", LABEL], ["--port", "0"], ["--port", "http"],
                                  ["--root", "relative"]])
def test_install_refuses_bad_arguments(shell, args):
    result = shell.install(*args)
    assert result.returncode != 0
    assert not shell.root.exists() and shell.launchctl() == [] and not (shell.home / "Library").exists()


def test_failed_install_is_listed_and_uninstalls(shell):
    (shell.weights / "lama" / "sub" / "model.safetensors").write_bytes(b"tampered")
    result = shell.install()
    assert result.returncode != 0
    assert not (shell.root / "helper.env").exists()
    assert shell.launchctl() == [f"print-disabled gui/{os.getuid()}"]  # The up-front check only: nothing loaded.
    listed = shell.manifest_paths()
    assert shell.root in listed and all(p == shell.root or shell.root in p.parents for p in listed)
    removed = shell.uninstall("--yes")
    assert removed.returncode == 0, removed.stdout + removed.stderr
    assert not shell.root.exists()


def test_uninstall_dry_run_then_yes(shell, tmp_path):
    assert shell.install().returncode == 0
    listed = shell.manifest_paths()
    calls_before = shell.launchctl()
    before = snapshot(tmp_path), snapshot(shell.short)
    dry = shell.uninstall()
    assert dry.returncode == 0, dry.stderr
    assert (snapshot(tmp_path), snapshot(shell.short)) == before and shell.launchctl() == calls_before
    removed = shell.uninstall("--yes")
    assert removed.returncode == 0, removed.stdout + removed.stderr
    assert not any(os.path.lexists(p) for p in listed)
    assert list((shell.home / "Library/LaunchAgents").iterdir()) == []
    uid = os.getuid()
    calls = shell.launchctl()[len(calls_before):]
    for label in (LABEL, MENU):
        assert f"bootout gui/{uid}/{label}" in calls and f"enable gui/{uid}/{label}" not in calls
        assert f"print gui/{uid}/{label}" in calls
    assert f"print-disabled gui/{uid}" in calls


def test_uninstall_script_refuses_a_foreign_path(shell, tmp_path):
    assert shell.install().returncode == 0
    decoy = tmp_path / "decoy"
    decoy.write_text("keep me")
    manifest = shell.root / "install-manifest.txt"
    manifest.write_text(manifest.read_text() + f"path={decoy}\n")
    result = shell.uninstall("--yes")
    assert result.returncode != 0
    assert decoy.read_text() == "keep me" and shell.root.is_dir()
