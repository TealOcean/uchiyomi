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
