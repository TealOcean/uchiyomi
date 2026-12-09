"""Turn the front end's login agent on and off through launchctl, in this user's GUI domain.

Stop is `disable` plus `bootout`, so it lasts across logins and reboots until Start (`enable` plus `bootstrap`).
Every call takes `run` (subprocess.run's signature) so tests never touch the real launchd domain.
"""
from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import re
import subprocess

LAUNCHCTL = "/bin/launchctl"  # Absolute: the menu agent's PATH is not trusted to pick it.
# Same rule as config.py's labels: a label can't be empty, start with a dash or carry spaces or slashes.
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

Run = Callable[..., subprocess.CompletedProcess]


class AgentError(RuntimeError):
    """launchctl failed and the agent is not in the state asked for."""


def plist_path(label: str, home: Path | None = None) -> Path:
    """Where install.sh puts a login agent's plist: ~/Library/LaunchAgents/<label>.plist."""
    _check_label(label)
    return Path(home if home is not None else Path.home()) / "Library" / "LaunchAgents" / f"{label}.plist"


def _check_label(label) -> str:
    if not isinstance(label, str) or not _LABEL.fullmatch(label):
        raise ValueError("a launchd label is required: letters, digits, dot, dash or underscore")
    return label


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _launchctl(run: Run, *args: str) -> subprocess.CompletedProcess:
    return run([LAUNCHCTL, *args], check=False, capture_output=True, text=True)


def loaded(label: str, run: Run = subprocess.run) -> bool:
    """True when launchd has the agent loaded in this user's GUI domain."""
    _check_label(label)
    return _launchctl(run, "print", f"{_domain()}/{label}").returncode == 0


def start(label: str, plist, run: Run = subprocess.run) -> None:
    """Clear the disabled entry, then load the agent. Already loaded counts as started."""
    _check_label(label)
    if plist is None or not str(plist):
        raise ValueError("the agent's plist path is required")
    enable = _launchctl(run, "enable", f"{_domain()}/{label}")
    if enable.returncode != 0:
        raise AgentError(f"launchctl enable {label} failed ({enable.returncode})")
    bootstrap = _launchctl(run, "bootstrap", _domain(), str(plist))
    if bootstrap.returncode != 0 and not loaded(label, run):
        raise AgentError(f"launchctl bootstrap {label} failed ({bootstrap.returncode})")


def stop(label: str, run: Run = subprocess.run) -> None:
    """Disable the agent (so login and reboot don't bring it back), then unload it. Not loaded counts as stopped."""
    _check_label(label)
    disable = _launchctl(run, "disable", f"{_domain()}/{label}")
    if disable.returncode != 0:
        raise AgentError(f"launchctl disable {label} failed ({disable.returncode})")
    bootout = _launchctl(run, "bootout", f"{_domain()}/{label}")
    if bootout.returncode != 0 and loaded(label, run):
        raise AgentError(f"launchctl bootout {label} failed ({bootout.returncode})")
