import hashlib
import io
from pathlib import Path
from types import SimpleNamespace
import tarfile

import pytest

from vbench import fetch
from vbench.pins import Pin, PinMismatch, load_pins


def test_fetch_passes_frozen_revision_and_checks_download(tmp_path, monkeypatch):
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    pin = Pin("test", "example/model", "b" * 40, {"model.onnx": hashlib.sha256(b"good").hexdigest()})
    def download(**kwargs):
        assert kwargs["revision"] == "b" * 40
        assert kwargs["allow_patterns"] == ["model.onnx"]
        assert Path(kwargs["cache_dir"]).is_relative_to(tmp_path)
        dest = Path(kwargs["local_dir"])
        dest.mkdir(parents=True)
        (dest / "model.onnx").write_bytes(b"bad")
    monkeypatch.setattr(fetch, "snapshot_download", download)
    with pytest.raises(PinMismatch):
        fetch.fetch_pin(pin)


def test_fetch_refuses_unresolved_before_network(tmp_path, monkeypatch):
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    def forbidden(**kwargs):
        pytest.fail("unresolved pin reached network")
    monkeypatch.setattr(fetch, "snapshot_download", forbidden)
    with pytest.raises(ValueError, match="unresolved"):
        fetch.fetch_pin(Pin("test", "example/model", "UNRESOLVED", {"model.onnx": ""}))


def test_resolve_lfs_and_git_files_uses_commit(tmp_path, monkeypatch):
    data = tmp_path / "config.json"
    data.write_bytes(b"{}")
    class API:
        def model_info(self, repo, **kwargs):
            assert kwargs == {"revision": "68077eb", "files_metadata": True}
            return SimpleNamespace(sha="b" * 40, siblings=[
                SimpleNamespace(rfilename="model.safetensors", size=10, lfs=SimpleNamespace(sha256="c" * 64)),
                SimpleNamespace(rfilename="config.json", size=2, lfs=None),
            ])
    monkeypatch.setattr(fetch, "HfApi", API)
    def small_file(**kwargs):
        assert kwargs["revision"] == "b" * 40
        assert kwargs["filename"] == "config.json"
        return str(data)
    monkeypatch.setattr(fetch, "hf_hub_download", small_file)
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    pin = fetch.resolve_pin(Pin("test", "example/model", "UNRESOLVED", {"model.safetensors": "", "config.json": ""}, "68077eb"))
    assert pin.revision == "b" * 40
    assert pin.files == {"model.safetensors": "c" * 64, "config.json": hashlib.sha256(b"{}").hexdigest()}


def test_resolve_refuses_different_layout_file(tmp_path, monkeypatch):
    class API:
        def model_info(self, *args, **kwargs):
            return SimpleNamespace(sha="b" * 40, siblings=[
                SimpleNamespace(rfilename="model.onnx", size=174648069, lfs=SimpleNamespace(sha256="c" * 64))])
    monkeypatch.setattr(fetch, "HfApi", API)
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="layout"):
        fetch.resolve_pin(Pin("layout-onnx", "example/model", "UNRESOLVED", {"model.onnx": ""}))


def test_paddle_reads_current_pin_and_extracts_only_reader(tmp_path, monkeypatch):
    archive = tmp_path / "archive.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, content in [("./ocr/rec.onnx", b"reader"), ("./ocr/rec.txt", b"vocab"), ("../escape", b"bad")]:
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    pin_ts = tmp_path / "pin.ts"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    pin_ts.write_text("export const PACK_TAG = 'translate-v1';\n'linux-arm64': {\n"
                      "url: `https://github.com/example/model/releases/download/${PACK_TAG}/pack.tar.gz`,\n"
                      f"sha256: '{digest}',\nbytes: {archive.stat().st_size},\n}}")
    monkeypatch.setattr(fetch, "PACK_PIN", pin_ts)
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path / "root"))
    def retrieve(url, dest):
        assert url == "https://github.com/example/model/releases/download/translate-v1/pack.tar.gz"
        dest.write_bytes(archive.read_bytes())
    monkeypatch.setattr(fetch, "download_url", retrieve)
    pin = Pin("paddle-pack", "https://github.com/example/model", "UNRESOLVED", {"ocr/rec.onnx": "", "ocr/rec.txt": ""})
    resolved = fetch.resolve_pin(pin)
    path = fetch.fetch_pin(resolved)
    assert (path / "ocr/rec.onnx").read_bytes() == b"reader"
    assert (path / "ocr/rec.txt").read_bytes() == b"vocab"
    assert not (tmp_path / "escape").exists()
    pin_ts.write_text(pin_ts.read_text().replace(digest, "0" * 64))
    with pytest.raises(PinMismatch):
        fetch.fetch_pin(resolved)


def test_resolved_pin_manifest_round_trip(tmp_path):
    path = tmp_path / "pins.toml"
    pin = Pin("test", "example/model", "b" * 40, {"nested/model.onnx": "c" * 64}, "main")
    fetch.write_pins({"test": pin}, path)
    assert load_pins(path) == {"test": pin}


@pytest.mark.parametrize("damage", [None, "hash", "size", "missing-sha"])
def test_dataset_fetch_selects_and_verifies_crops(tmp_path, monkeypatch, damage):
    import json
    import tomllib
    from PIL import Image
    from vbench import sets
    from vbench.pins import sha256
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(sets, "REPO_ROOT", tmp_path / "worktree", raising=False)
    buffer = io.BytesIO()
    Image.new("RGB", (3, 2)).save(buffer, format="PNG")
    good = buffer.getvalue()
    rows = [dict(file_name="keep.png", key="keep", text="made up", sol_role="dialogue",
                 visual_style="handwritten", rating="g", crop_wh=[3, 2]),
            dict(file_name="skip.png", key="skip", text="fake", sol_role="sfx",
                 visual_style="handwritten", rating="g", crop_wh=[3, 2])]
    metadata = "".join(json.dumps(r) + "\n" for r in rows).encode()
    pin = Pin("jmangabench", "example/dataset", "b" * 40,
              {"crops/metadata.jsonl": hashlib.sha256(metadata).hexdigest()}, repo_type="dataset", selection="jmb")
    class API:
        def dataset_info(self, repo, **kwargs):
            assert repo == "example/dataset"
            assert kwargs == dict(revision="b" * 40, files_metadata=True)
            return SimpleNamespace(sha="b" * 40, siblings=[SimpleNamespace(
                rfilename="crops/keep.png", size=len(good) + (1 if damage == "size" else 0),
                lfs=None if damage == "missing-sha" else SimpleNamespace(sha256=hashlib.sha256(good).hexdigest()))])
    def download(**kwargs):
        assert kwargs["repo_type"] == "dataset"
        assert kwargs["revision"] == "b" * 40
        dest = Path(kwargs["local_dir"])
        for name in kwargs["allow_patterns"]:
            assert name in {"crops/metadata.jsonl", "crops/keep.png"}
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(metadata if name.endswith("jsonl") else (good[:-1] + b"x" if damage == "hash" else good))
    monkeypatch.setattr(fetch, "HfApi", API)
    monkeypatch.setattr(fetch, "snapshot_download", download)
    if damage:
        with pytest.raises(ValueError, match="SHA-256|size"):
            fetch.fetch_pin(pin)
        assert not (tmp_path / "jmb-selected.toml").exists()
    else:
        root = fetch.fetch_pin(pin)
        assert (root / "crops/keep.png").is_file()
        assert not (root / "crops/skip.png").exists()
        manifest = tomllib.loads((tmp_path / "jmb-selected.toml").read_text())
        assert manifest["revision"] == pin.revision
        assert manifest["files"]["crops/keep.png"] == dict(sha256=sha256(root / "crops/keep.png"), size=len(good))
        assert [c.id for c in sets.add_jmb(root, tmp_path / "out")] == ["jmb-keep"]


def test_dataset_pin_roundtrip(tmp_path):
    pin = Pin("jmangabench", "example/dataset", "b" * 40, {"crops/metadata.jsonl": "a" * 64},
              repo_type="dataset", selection="jmb")
    path = tmp_path / "pins.toml"
    fetch.write_pins({pin.name: pin}, path)
    assert load_pins(path)[pin.name] == pin


def test_dataset_resolve_refuses_repository_cache_before_network(tmp_path, monkeypatch):
    from vbench import sets
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(sets, "REPO_ROOT", tmp_path)
    def forbidden():
        pytest.fail("privacy refusal must precede network")
    monkeypatch.setattr(fetch, "HfApi", forbidden)
    pin = Pin("jmangabench", "example/dataset", "b" * 40, {"crops/metadata.jsonl": "a" * 64},
              repo_type="dataset", selection="jmb")
    with pytest.raises(ValueError, match="worktree"):
        fetch.resolve_pin(pin)
