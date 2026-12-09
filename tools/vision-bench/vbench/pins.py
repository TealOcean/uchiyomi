"""Frozen file manifests and fail-closed verification."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import tomllib

PINS_PATH = Path(__file__).with_name("pins.toml")


@dataclass(frozen=True)
class Pin:
    name: str
    repo: str
    revision: str
    files: dict[str, str]
    source_revision: str = "main"
    repo_type: str = "model"
    selection: str | None = None


class PinMismatch(ValueError):
    def __init__(self, file: str, expected: str, actual: str):
        self.file, self.expected, self.actual = file, expected, actual
        super().__init__(f"{file}: expected SHA-256 {expected}, actual {actual}")


def load_pins(path: Path = PINS_PATH) -> dict[str, Pin]:
    with Path(path).open("rb") as stream:
        entries = tomllib.load(stream)["pins"]
    return {name: Pin(name=name, **entry) for name, entry in entries.items()}


def validate(pin: Pin) -> None:
    if pin.repo_type not in {"model", "dataset"} or pin.selection not in {None, "jmb"}:
        raise ValueError("unsupported pin repository type or selection")
    if pin.selection == "jmb" and pin.repo_type != "dataset":
        raise ValueError("JMB selection requires a dataset pin")
    if (not pin.revision or pin.revision == "UNRESOLVED" or not pin.files
            or any(not re.fullmatch(r"[a-f0-9]{64}", value) for value in pin.files.values())):
        raise ValueError(f"unresolved pin: {pin.name}; resolve revisions and SHA-256 before use")
    if pin.name != "paddle-pack" and not re.fullmatch(r"[a-f0-9]{40}", pin.revision):
        raise ValueError(f"unresolved commit revision: {pin.name}")
    for name in pin.files:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or name in ("", "."):
            raise ValueError(f"unsafe pin file: {name}")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(pin: Pin, root: Path) -> None:
    validate(pin)
    root = Path(root).resolve()
    for name, expected in pin.files.items():
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"pin file escapes root: {name}")
        actual = sha256(path) if path.is_file() else "MISSING"
        if actual != expected:
            raise PinMismatch(name, expected, actual)
