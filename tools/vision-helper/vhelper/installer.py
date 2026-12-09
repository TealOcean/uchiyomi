"""install.sh's steps that need Python: helper.env, the weights check and the plists.

Run by install.sh with the new environment's interpreter, from the copied code (both copied packages on
PYTHONPATH), so the weights are checked against the copied kit's pins.toml with the kit's own code.

    python -m vhelper.installer env --root R --host H --port P --label L --menu-label M
    python -m vhelper.installer weights --root R --from DIR
    python -m vhelper.installer fetch --root R      # the kit's pinned fetch (network); VISION_BENCH_ROOT=R
    python -m vhelper.installer plists --root R
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import os
from pathlib import Path
import secrets
import shutil
import sys

from . import plists
from .config import MIN_KEY_LENGTH

ENV_FILE = "helper.env"
# The worker's routes: layout torch-mps-compiled, reader hayai (with its local vision config), LaMa.
NEEDED = ("layout-torch", "hayai", "siglip2-config", "lama")


def new_key(environ: Mapping[str, str]) -> str:
    """VISION_KEY from the environment when set (never from argv, which other users can see), else a new one."""
    key = environ.get("VISION_KEY")
    if key is None:
        return secrets.token_urlsafe(32)
    if len(key) < MIN_KEY_LENGTH or any(c.isspace() or c in "#'\"" for c in key):
        raise ValueError(f"VISION_KEY must be at least {MIN_KEY_LENGTH} characters, without spaces, quotes or #")
    return key


def write_env(root: Path, *, host: str, port: int, label: str, menu_label: str, key: str) -> Path:
    """helper.env in the format front.read_env_file reads, created 0600 and never overwritten."""
    path = Path(root) / ENV_FILE
    lines = [f"VISION_LISTEN_HOST={host}", f"VISION_LISTEN_PORT={int(port)}", f"VISION_KEY={key}",
             f"VISION_LABEL={label}", f"VISION_MENU_LABEL={menu_label}"]
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write("\n".join(lines) + "\n")
    return path


def _needed_pins(pins_path):
    from vbench.pins import PINS_PATH, load_pins, validate

    pins = load_pins(pins_path if pins_path is not None else PINS_PATH)
    missing = [name for name in NEEDED if name not in pins]
    if missing:
        raise ValueError(f"pins.toml has no pin for {', '.join(missing)}")
    for name in NEEDED:
        validate(pins[name])
    return [pins[name] for name in NEEDED]


def _plain_file(base: Path, name: str) -> Path:
    """base/name, refusing a symlink anywhere below base and anything but a regular file."""
    path = base
    for part in Path(name).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"weights must not be symlinks: {path}")
    if not path.is_file():
        raise ValueError(f"missing weights file: {path}")
    return path


def copy_weights(source: Path, models: Path, pins_path: Path | None = None) -> None:
    """Copy each needed pin's listed files from a kept kit models folder (source/<pin>/<file>), then check every
    copied file against the pinned SHA-256 with the kit's own verify. Nothing else is copied."""
    from vbench.pins import verify

    pins = _needed_pins(pins_path)
    source, models = Path(source), Path(models)
    models.mkdir(parents=True, exist_ok=False)
    for pin in pins:
        if (source / pin.name).is_symlink():
            raise ValueError(f"weights must not be symlinks: {source / pin.name}")
        for name in pin.files:
            src = _plain_file(source / pin.name, name)
            destination = models / pin.name / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, destination, follow_symlinks=False)
        verify(pin, models / pin.name)


def fetch_weights(root: Path) -> None:
    """The kit's pinned fetch of the needed pins into root/models (needs the network and VISION_BENCH_ROOT=root),
    then the same check as copied weights."""
    from vbench import fetch

    if fetch.bench_root() != Path(root).resolve():
        raise ValueError("VISION_BENCH_ROOT must be the install root")
    for pin in _needed_pins(None):
        fetch.fetch_pin(pin)
    verify_weights(Path(root) / "models")


def verify_weights(models: Path, pins_path: Path | None = None) -> None:
    """Check fetched weights: every needed pin's files at their pinned SHA-256."""
    from vbench.pins import verify

    for pin in _needed_pins(pins_path):
        for name in pin.files:
            _plain_file(Path(models) / pin.name, name)
        verify(pin, Path(models) / pin.name)


def write_plists(root: Path, home: Path | None = None) -> list[Path]:
    """Both agents' plists, from helper.env's settings; never overwrites one."""
    from .front import config_from_root

    cfg = config_from_root(Path(root), {})
    written = []
    for kind, label in (("front", cfg.label), ("menu", cfg.menu_label)):
        path = plists.agent_path(label, home)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(plists.render(cfg, kind, home))
        written.append(path)
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="vhelper.installer")
    commands = parser.add_subparsers(dest="command", required=True)
    env = commands.add_parser("env")
    env.add_argument("--root", type=Path, required=True)
    env.add_argument("--host", required=True)
    env.add_argument("--port", type=int, required=True)
    env.add_argument("--label", required=True)
    env.add_argument("--menu-label", required=True)
    weights = commands.add_parser("weights")
    weights.add_argument("--root", type=Path, required=True)
    weights.add_argument("--from", dest="source", type=Path, required=True)
    for name in ("fetch", "plists"):
        commands.add_parser(name).add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "env":
            key = new_key(os.environ)
            write_env(args.root, host=args.host, port=args.port, label=args.label, menu_label=args.menu_label,
                      key=key)
            # The one place the key is shown: this terminal. Not in a log, the manifest or a plist.
            print(f"Helper key (shown once; put it in uchiyomi's helper settings): {key}")
        elif args.command == "weights":
            copy_weights(args.source, args.root / "models")
        elif args.command == "fetch":
            fetch_weights(args.root)
        else:
            write_plists(args.root)
    except (ValueError, OSError) as error:
        print(f"install: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
