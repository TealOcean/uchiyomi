"""Helper configuration from its environment file. Standard library only: the front end imports this."""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import re

WILDCARDS = {"", "0.0.0.0", "::"}
MIN_KEY_LENGTH = 32
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class Config:
    root: Path
    listen_host: str
    listen_port: int
    key: str
    idle_s: float
    restart_after_pages: int
    max_gb: float
    label: str
    menu_label: str


def _positive_float(env, name, default):
    raw = env.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _int(env, name, default=None):
    raw = env.get(name)
    if raw is None:
        if default is None:
            raise ValueError(f"{name} is required")
        return default
    try:
        return int(raw.strip())
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None


def _label(env, name, default):
    value = env.get(name, default)
    if not _LABEL.fullmatch(value):
        raise ValueError(f"{name} must be letters, digits, dot, dash or underscore")
    return value


def load_config(env: Mapping[str, str]) -> Config:
    """Read the VISION_* variables. Values are never logged: the key is secret."""
    root = env.get("VISION_ROOT", "")
    if not root or not Path(root).is_absolute():
        raise ValueError("VISION_ROOT must be an absolute path")
    host = env.get("VISION_LISTEN_HOST", "").strip()
    if host in WILDCARDS:
        raise ValueError("VISION_LISTEN_HOST must be one address, not empty or a wildcard")
    port = _int(env, "VISION_LISTEN_PORT")
    if not 1 <= port <= 65535:
        raise ValueError("VISION_LISTEN_PORT must be 1 to 65535")
    key = env.get("VISION_KEY", "")
    if len(key) < MIN_KEY_LENGTH:
        raise ValueError(f"VISION_KEY must be at least {MIN_KEY_LENGTH} characters")
    restart = _int(env, "VISION_RESTART_AFTER_PAGES", 100)
    if restart < 1:
        raise ValueError("VISION_RESTART_AFTER_PAGES must be at least 1")
    return Config(
        root=Path(root),
        listen_host=host,
        listen_port=port,
        key=key,
        idle_s=_positive_float(env, "VISION_IDLE_S", 300.0),
        restart_after_pages=restart,
        max_gb=_positive_float(env, "VISION_MAX_GB", 10.0),
        label=_label(env, "VISION_LABEL", "uchiyomi-vision"),
        menu_label=_label(env, "VISION_MENU_LABEL", "uchiyomi-vision-menu"),
    )


def run_dir(cfg: Config) -> Path:
    return cfg.root / "run"
