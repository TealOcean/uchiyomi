"""Resolve metadata separately from fetching verified, allowlisted model files.

This module never imports a model runtime or executes model repository code.
"""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import tomllib
from urllib.request import urlopen
from urllib.parse import urlparse

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from .pins import PINS_PATH, Pin, PinMismatch, load_pins, sha256, validate, verify

PACK_PIN = Path(__file__).resolve().parents[3] / "bff/src/lib/translate/pin.ts"


def bench_root() -> Path:
    value = os.environ.get("VISION_BENCH_ROOT", "").strip()
    if not value:
        raise ValueError("VISION_BENCH_ROOT is required")
    root = Path(value).expanduser().resolve()
    if root == Path(root.anchor) or root == Path.home().resolve():
        raise ValueError("VISION_BENCH_ROOT must be a dedicated directory")
    return root


def model_dir(name: str) -> Path:
    root = bench_root()
    pin = load_pins()[name]
    path = root / ("datasets" if pin.repo_type == "dataset" else "models") / name
    verify(pin, path)
    if pin.selection == "jmb":
        verify_jmb(pin, path)
    return path


def download_url(url: str, dest: Path) -> None:
    with urlopen(url, timeout=60) as response, dest.open("wb") as stream:
        shutil.copyfileobj(response, stream)


def pack_source() -> tuple[str, str, str, int]:
    text = PACK_PIN.read_text()
    tag = re.search(r"export const PACK_TAG\s*=\s*'([^']+)'", text)
    entry = re.search(r"'linux-arm64'\s*:\s*\{(.*?)\n\s*\}", text, re.S)
    if not tag or not entry:
        raise ValueError("cannot read linux-arm64 pack pin")
    url = re.search(r"url:\s*`([^`]+)`", entry[1])
    digest = re.search(r"sha256:\s*'([a-f0-9]{64})'", entry[1])
    size = re.search(r"bytes:\s*(\d+)", entry[1])
    if not url or not digest or not size:
        raise ValueError("incomplete linux-arm64 pack pin")
    resolved_url = url[1].replace("${PACK_TAG}", tag[1])
    if urlparse(resolved_url).scheme != "https" or urlparse(resolved_url).hostname != "github.com":
        raise ValueError("pack URL must be an HTTPS GitHub release")
    return tag[1], resolved_url, digest[1], int(size[1])


def pack_files(pin: Pin, destination: Path) -> str:
    tag, url, expected, size = pack_source()
    if pin.revision != "UNRESOLVED" and pin.revision != tag:
        raise ValueError("pack revision differs from app pin; resolve again")
    archive = bench_root() / "downloads" / "paddle-pack.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    download_url(url, archive)
    actual = sha256(archive)
    if actual != expected:
        raise PinMismatch(archive.name, expected, actual)
    if archive.stat().st_size != size:
        raise ValueError("pack archive size mismatch")
    with tarfile.open(archive, "r:gz") as tar:
        selected = {}
        for member in tar:
            name = member.name.removeprefix("./")
            if name not in pin.files:
                continue
            if not member.isfile() or name in selected:
                raise ValueError(f"unsafe or duplicate pack member: {name}")
            selected[name] = member
        if selected.keys() != pin.files.keys():
            raise ValueError("pack is missing a reader file")
        for name, member in selected.items():
            path = destination / name
            if not path.resolve().is_relative_to(destination.resolve()):
                raise ValueError("pack destination escapes model directory")
            path.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return tag


def resolve_pin(pin: Pin) -> Pin:
    root = bench_root()
    if pin.repo_type == "dataset":
        from .sets import private_output
        private_output(root / "hf")
        if pin.selection == "jmb":
            # Already frozen by the coordinator; never replace the known digest.
            validate(pin)
            return pin
    if pin.name == "paddle-pack":
        stage = root / "resolve" / "paddle-pack"
        tag = pack_files(pin, stage)
        return replace(pin, revision=tag, files={name: sha256(stage / name) for name in pin.files})
    info_method = HfApi().dataset_info if pin.repo_type == "dataset" else HfApi().model_info
    info = info_method(pin.repo, revision=pin.revision if pin.repo_type == "dataset" else pin.source_revision,
                       files_metadata=True)
    if not re.fullmatch(r"[a-f0-9]{40}", info.sha):
        raise ValueError("Hub did not return a frozen commit")
    siblings = {file.rfilename: file for file in info.siblings}
    files = {}
    for name in pin.files:
        file = siblings.get(name)
        if file is None:
            raise ValueError(f"missing Hub file: {pin.name}/{name}")
        lfs = file.lfs
        digest = (lfs.get("sha256") if isinstance(lfs, dict) else lfs.sha256) if lfs else None
        if pin.name == "layout-onnx" and (file.size != 174648069 or not digest
                or not digest.startswith("b2f8807d") or not digest.endswith("52ea")):
            raise ValueError("layout-onnx does not match the known size and SHA-256 fingerprint")
        if digest is None:
            # Git blobs expose SHA-1 only. Hash small text/config/source at the frozen commit.
            if not name.endswith((".json", ".jsonl", ".txt", ".py")) or file.size is None or file.size > 8 * 1024 * 1024:
                raise ValueError(f"no LFS SHA-256 for model file: {name}")
            extra = {"repo_type": "dataset"} if pin.repo_type == "dataset" else {}
            path = hf_hub_download(repo_id=pin.repo, filename=name, revision=info.sha,
                                   cache_dir=str(root / "hf" / "hub"), **extra)
            digest = sha256(Path(path))
        files[name] = digest
    resolved = replace(pin, revision=info.sha, files=files)
    validate(resolved)
    return resolved


def fetch_pin(pin: Pin) -> Path:
    validate(pin)  # Refuse before any network call or filesystem change.
    root = bench_root()
    destination = root / ("datasets" if pin.repo_type == "dataset" else "models") / pin.name
    if pin.repo_type == "dataset":
        from .sets import private_output
        private_output(destination)
        private_output(root / "hf")
    if pin.selection == "jmb":
        return fetch_jmb(pin, destination)
    if pin.name == "paddle-pack":
        pack_files(pin, destination)
    else:
        extra = {"repo_type": "dataset"} if pin.repo_type == "dataset" else {}
        snapshot_download(repo_id=pin.repo, revision=pin.revision, allow_patterns=list(pin.files),
                          cache_dir=str(root / "hf" / "hub"), local_dir=str(destination), **extra)
    verify(pin, destination)
    return destination


def _check_selected(destination: Path, files: dict) -> None:
    for name, entry in files.items():
        validate(Pin("selected", "", "a" * 40, {name: entry["sha256"]}))
        verify(Pin("selected", "", "a" * 40, {name: entry["sha256"]}), destination)
        if type(entry["size"]) is not int or (destination / name).stat().st_size != entry["size"]:
            raise ValueError(f"JMB crop size mismatch: {name}")


def verify_jmb(pin: Pin, destination: Path) -> None:
    from .sets import jmb_rows
    manifest = tomllib.loads((bench_root() / "jmb-selected.toml").read_text())
    names = {"crops/" + r["file_name"] for r in jmb_rows(destination)}
    if (manifest["repo"] != pin.repo or manifest["revision"] != pin.revision
            or set(manifest["files"]) != names):
        raise ValueError("JMB selected manifest differs from dataset pin/filter")
    _check_selected(destination, manifest["files"])


def fetch_jmb(pin: Pin, destination: Path) -> Path:
    from .sets import jmb_rows, private_output
    root = bench_root()
    manifest = private_output(root / "jmb-selected.toml")
    # Invalidate old verification before a partial or failed refresh.
    manifest.unlink(missing_ok=True)
    common = dict(repo_id=pin.repo, repo_type="dataset", revision=pin.revision,
                  cache_dir=str(root / "hf" / "hub"), local_dir=str(destination))
    snapshot_download(**common, allow_patterns=list(pin.files))
    verify(pin, destination)
    names = ["crops/" + row["file_name"] for row in jmb_rows(destination)]
    info = HfApi().dataset_info(pin.repo, revision=pin.revision, files_metadata=True)
    if info.sha != pin.revision:
        raise ValueError("dataset revision differs from pin")
    siblings = {f.rfilename: f for f in info.siblings}
    files = {}
    for name in names:
        file = siblings.get(name)
        lfs = file.lfs if file else None
        digest = (lfs.get("sha256") if isinstance(lfs, dict) else lfs.sha256) if lfs else None
        if not digest or type(file.size) is not int:
            raise ValueError(f"missing Hub size/SHA-256 for selected crop: {name}")
        validate(Pin("selected", "", pin.revision, {name: digest}))
        files[name] = dict(sha256=digest, size=file.size)
    if names:
        snapshot_download(**common, allow_patterns=names)
    _check_selected(destination, files)
    lines = [f"repo = {json.dumps(pin.repo)}", f"revision = {json.dumps(pin.revision)}", "[files]"]
    for name, entry in files.items():
        lines += [f"[files.{json.dumps(name)}]", f"sha256 = {json.dumps(entry['sha256'])}", f"size = {entry['size']}"]
    temporary = private_output(manifest.with_suffix(".toml.tmp"))
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(manifest)
    verify_jmb(pin, destination)
    return destination


def write_pins(pins: dict[str, Pin], path: Path) -> None:
    lines = ["# Frozen by vbench.fetch --resolve. Review changes before fetching."]
    for name, pin in pins.items():
        lines += [f"\n[pins.{json.dumps(name)}]", f"repo = {json.dumps(pin.repo)}",
                  f"revision = {json.dumps(pin.revision)}", f"source_revision = {json.dumps(pin.source_revision)}",
                  f"repo_type = {json.dumps(pin.repo_type)}"]
        if pin.selection:
            lines += [f"selection = {json.dumps(pin.selection)}"]
        lines += [f"[pins.{json.dumps(name)}.files]"]
        lines += [f"{json.dumps(name)} = {json.dumps(digest)}" for name, digest in pin.files.items()]
    temporary = path.with_suffix(".toml.tmp")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolve", action="store_true", help="freeze metadata; does not fetch Hub weights")
    parser.add_argument("--pins", type=Path, default=PINS_PATH)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    pins = load_pins(args.pins)
    names = args.names or list(pins)
    for name in names:
        if args.resolve:
            pins[name] = resolve_pin(pins[name])
        else:
            fetch_pin(pins[name])
    if args.resolve:
        write_pins(pins, args.pins)


if __name__ == "__main__":
    main()
