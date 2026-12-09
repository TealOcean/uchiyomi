import builtins
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest


def test_import_does_not_import_model_runtimes(monkeypatch):
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split('.')[0] in {"torch", "onnxruntime", "rfdetr", "safetensors"}:
            pytest.fail(f"base import attempted {name}")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    sys.modules.pop("vbench.layout", None)
    from vbench import layout
    assert callable(layout.run)


def test_preprocessing_white_pad_and_page_coordinates():
    from vbench import layout, rle
    tensor, size = layout.preprocess(Image.new("RGB", (4, 2), "black"))
    assert tensor.shape == (1, 3, 1920, 1920) and tensor.dtype == np.float32
    np.testing.assert_allclose(tensor[0, :, 0, 0], [-.485/.229, -.456/.224, -.406/.225], rtol=1e-6)
    np.testing.assert_allclose(tensor[0, :, -1, -1], [(1-.485)/.229, (1-.456)/.224, (1-.406)/.225], rtol=1e-6)
    assert size == (1920, 960)
    boxes = np.array([[[.5, .25, 1, .5], [.5, .5, 1, 1]]])
    logits = np.array([[[-20, -20, 20, -20, -20], [-20, -20, -20, -20, 20]]])
    masks = np.full((1, 2, 4, 4), -10, dtype=np.float32)
    masks[0, 0, :2, :] = 10  # page; padded half is deliberately negative
    regions = layout.postprocess(boxes, logits, masks, (4, 2), size)
    assert len(regions) == 1 and regions[0]["cls"] == "bubble"
    assert regions[0]["box"] == [0, 0, 4, 2]
    np.testing.assert_array_equal(rle.decode(regions[0]["mask_rle"]), np.ones((2, 4), dtype=bool))


@pytest.mark.parametrize("backend,provider", [("onnx-cpu", "CPUExecutionProvider"), ("onnx-coreml", "CoreMLExecutionProvider")])
def test_run_verified_onnx_preserves_empty_pages(tmp_path, monkeypatch, backend, provider):
    from vbench import layout, sets
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(sets, "REPO_ROOT", tmp_path / "worktree")
    verified = []
    def model_dir(name):
        verified.append(name)
        return tmp_path / "verified"
    monkeypatch.setattr(layout.fetch, "model_dir", model_dir)
    class Session:
        def __init__(self, path, **kwargs):
            assert verified == ["layout-onnx"]
            assert Path(path) == tmp_path / "verified/model.onnx"
            assert kwargs["providers"][0] == provider
            if backend == "onnx-coreml":
                options = kwargs["provider_options"][0]
                assert Path(options.pop("ModelCacheDirectory")).is_relative_to(tmp_path)
                # The assessment's 4.7 GB peak depended on these; the default format peaked at 48.7 GB.
                assert options == {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}
        def get_inputs(self):
            return [SimpleNamespace(name="input")]
        def run(self, outputs, inputs):
            assert outputs == ["dets", "labels", "masks"]
            return [np.zeros((1, 1, 4)), np.full((1, 1, 5), -20), np.zeros((1, 1, 2, 2))]
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        InferenceSession=Session, get_available_providers=lambda: [provider]))
    pages = [tmp_path / "p1.png", tmp_path / "p2.png"]
    for p in pages:
        Image.new("RGB", (3, 2)).save(p)
    layout.run(backend, pages, tmp_path / "results")
    rows = [json.loads(s) for s in (tmp_path / f"results/layout-{backend}.jsonl").read_text().splitlines()]
    assert [r["page"] for r in rows] == ["p1.png", "p2.png"]
    assert all(r["regions"] == [] and (r["W"], r["H"]) == (3, 2) for r in rows)
    assert all(r["load_s"] >= 0 and r["infer_s"] >= 0 for r in rows)


def test_torch_loader_uses_offline_class_and_strict_safetensors(tmp_path, monkeypatch):
    from vbench import layout
    config = dict(architecture="RFDETRSeg2XLarge", rfdetr_version="1.7.0", resolution=1920,
                  num_select=160, classes={str(i): c for i, c in enumerate(["text", "onomatopoeia", "bubble", "panel"])})
    (tmp_path / "config.json").write_text(json.dumps(config))
    loaded = []
    class Network:
        def load_state_dict(self, state, strict):
            assert state["backbone.0.encoder.encoder.embeddings.position_embeddings"].shape == (1, 4097, 384)
            assert strict is True
            loaded.append(True)
        def to(self, device):
            assert device == "mps" and loaded
            return self
        def eval(self):
            return self
    def detector(**kwargs):
        assert kwargs == dict(pretrain_weights=None, device="mps", num_classes=4,
                             resolution=1920, positional_encoding_size=64, num_select=160)
        return SimpleNamespace(model=SimpleNamespace(model=Network()))
    def load_file(path, device):
        assert path == str(tmp_path / "model.safetensors") and device == "cpu"
        return {"backbone.0.encoder.encoder.embeddings.position_embeddings": SimpleNamespace(shape=(1, 4097, 384))}
    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRSeg2XLarge=detector))
    monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(load_file=load_file))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        mps=SimpleNamespace(synchronize=lambda: None)))
    assert callable(layout._torch_runner(tmp_path))
    assert loaded == [True]
