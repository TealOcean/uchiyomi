"""The two login agents' plists. Standard library only; the key is never in a plist (it stays in helper.env)."""

from __future__ import annotations

from pathlib import Path
import plistlib

from .config import Config

KINDS = ("front", "menu")


def code_dir(root: Path) -> Path:
    """Where install.sh copies the helper; the kit sits beside it so the path dependency resolves."""
    return Path(root) / "code" / "tools" / "vision-helper"


def logs_dir(cfg: Config, home: Path | None = None) -> Path:
    """One log folder for both agents, named after the front end: ~/Library/Logs/<label>/."""
    return Path(home if home is not None else Path.home()) / "Library" / "Logs" / cfg.label


def agent_path(label: str, home: Path | None = None) -> Path:
    return Path(home if home is not None else Path.home()) / "Library" / "LaunchAgents" / f"{label}.plist"


def render(cfg: Config, kind: str, home: Path | None = None) -> bytes:
    """`front`: kept alive, started at load. `menu`: desktop (Aqua) sessions only, started at load, not restarted
    after Quit menu."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    root = Path(cfg.root)
    label = cfg.label if kind == "front" else cfg.menu_label
    logs = logs_dir(cfg, home)
    plist = {
        "Label": label,
        "ProgramArguments": [str(root / "venv" / "bin" / "python"), "-m", f"vhelper.{kind}", "--root", str(root)],
        "WorkingDirectory": str(code_dir(root)),
        "RunAtLoad": True,
        "StandardOutPath": str(logs / f"{kind}.log"),
        "StandardErrorPath": str(logs / f"{kind}.err.log"),
        # The copied code first: uv installs the kit as a plain copy without its pins.toml, and the model worker
        # inherits this environment from the front end.
        "EnvironmentVariables": {"HF_HUB_OFFLINE": "1",
                                 "PYTHONPATH": f"{code_dir(root)}:{code_dir(root).parent / 'vision-bench'}"},
    }
    if kind == "front":
        plist["KeepAlive"] = True
        plist["ExitTimeOut"] = 30  # Stop: up to 15 s of drain (pages.DRAIN_S), 10 s of worker stop, HTTP shutdown.
    else:
        plist["LimitLoadToSessionType"] = "Aqua"
    return plistlib.dumps(plist, sort_keys=True)
