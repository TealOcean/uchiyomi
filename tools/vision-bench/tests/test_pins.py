import hashlib
from pathlib import Path
from urllib.parse import urlparse

import pytest

from vbench.pins import Pin, PinMismatch, load_pins, verify
from vbench.fetch import model_dir


def test_verify_accepts_matching_hash(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"fixture")
    verify(Pin("test", "example/model", "a" * 40,
               {"model.onnx": hashlib.sha256(b"fixture").hexdigest()}), tmp_path)


def test_verify_rejects_changed_file(tmp_path):
    expected = hashlib.sha256(b"original").hexdigest()
    actual = hashlib.sha256(b"changed").hexdigest()
    (tmp_path / "model.onnx").write_bytes(b"changed")
    with pytest.raises(PinMismatch) as caught:
        verify(Pin("test", "example/model", "a" * 40, {"model.onnx": expected}), tmp_path)
    assert caught.value.file == "model.onnx"
    assert caught.value.expected == expected
    assert caught.value.actual == actual
    assert all(s in str(caught.value) for s in ("model.onnx", expected, actual))


@pytest.mark.parametrize("revision,hash_value", [("UNRESOLVED", "a" * 64), ("a" * 40, "")])
def test_verify_refuses_unresolved_pin(tmp_path, revision, hash_value):
    with pytest.raises(ValueError, match="unresolved"):
        verify(Pin("test", "example/model", revision, {"model.onnx": hash_value}), tmp_path)


def test_model_dir_requires_root(monkeypatch):
    monkeypatch.delenv("VISION_BENCH_ROOT", raising=False)
    with pytest.raises(ValueError, match="VISION_BENCH_ROOT"):
        model_dir("layout-onnx")


def test_pins_file_names_no_private_host():
    path = Path(__file__).parents[1] / "vbench/pins.toml"
    pins = load_pins(path)
    assert set(pins) == {"layout-onnx", "layout-torch", "mocr-ar", "baberu", "hayai", "lama", "paddle-pack", "jmangabench", "siglip2-config"}
    import re
    for url in re.findall(r"https?://[^\s\"']+", path.read_text()):
        assert urlparse(url).hostname in {"huggingface.co", "github.com"}


def test_verify_refuses_path_escape(tmp_path):
    with pytest.raises(ValueError):
        verify(Pin("test", "example/model", "a" * 40, {"../escape": "a" * 64}), tmp_path)
