import builtins
from contextlib import nullcontext
from importlib import metadata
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
        if name.split('.')[0] in {"torch", "onnxruntime", "rfdetr", "safetensors", "coremltools"}:
            pytest.fail(f"base import attempted {name}")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    sys.modules.pop("vbench.layout", None)
    from vbench import layout
    from vbench import coreml_export
    assert callable(layout.run)
    assert callable(coreml_export.export)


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
    monkeypatch.setattr(metadata, "version", lambda name: "1.13.1")
    class Network:
        def load_state_dict(self, state, strict):
            assert state["backbone.0.encoder.encoder.embeddings.position_embeddings"].shape == (1, 4097, 384)
            assert state["_kp_active_mask"].shape == (0, 0)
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
        zeros=lambda shape, dtype: SimpleNamespace(shape=shape), bool="bool",
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        mps=SimpleNamespace(synchronize=lambda: None)))
    assert callable(layout._torch_runner(tmp_path))
    assert loaded == [True]


@pytest.fixture
def torch_runtime(tmp_path, monkeypatch):
    """Only the external model/runtime boundary is doubled; no model packages are imported."""
    from vbench import layout
    config = dict(architecture="RFDETRSeg2XLarge", rfdetr_version="1.7.0", resolution=1920,
                  num_select=160, classes={"0": "text", "1": "onomatopoeia", "2": "bubble", "3": "panel"})
    (tmp_path / "config.json").write_text(json.dumps(config))
    position = "backbone.0.encoder.encoder.embeddings.position_embeddings"
    state = {position: SimpleNamespace(shape=(1, 4097, 384)), "class_embed.weight": object()}
    observed = SimpleNamespace(state=state, loads=0, compiled=[], inputs=[], eager_calls=0,
                               now=0., output_dtype=np.float32, loaded=False, exports=[])

    class Tensor:
        def __init__(self, array):
            self.array = array
        def to(self, device, dtype=None):
            assert device == "mps"
            return Tensor(self.array.astype(dtype) if dtype else self.array)
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return self.array

    def outputs(tensor):
        observed.inputs.append(tensor.array)
        observed.now += 2
        dtype = observed.output_dtype
        return dict(pred_boxes=Tensor(np.array([[[.5, .25, 1, .5]]], dtype=dtype)),
                    pred_logits=Tensor(np.array([[[1, 2, 3, 4, 5]]], dtype=dtype)),
                    pred_masks=Tensor(np.full((1, 1, 2, 2), -3, dtype=dtype)))

    class Network:
        def load_state_dict(self, weights, strict):
            assert strict is True
            # The double enforces the learned-key contract as a real strict loader would.
            if set(weights) != {position, "class_embed.weight", "_kp_active_mask"}:
                raise RuntimeError("strict state mismatch")
            mask = weights["_kp_active_mask"]
            assert mask.shape == (0, 0) and mask.dtype == np.bool_
            assert weights[position] is state[position]
            assert weights["class_embed.weight"] is state["class_embed.weight"]
            observed.loaded = True
        def to(self, device):
            assert device == "mps" and observed.loaded
            return self
        def eval(self):
            return self
        def __call__(self, tensor):
            observed.eager_calls += 1
            return outputs(tensor)

    class Detector:
        def __init__(self, **kwargs):
            assert kwargs == dict(pretrain_weights=None, device="mps", num_classes=4,
                                 resolution=1920, positional_encoding_size=64, num_select=160)
            self.model = SimpleNamespace(model=Network())
        def inference(self, **kwargs):
            assert observed.loaded, "compile must use the strictly loaded network"
            observed.compiled.append(kwargs)
            observed.output_dtype = kwargs["dtype"]
            observed.now += 7
            return SimpleNamespace(_prediction_context=lambda: SimpleNamespace(run=outputs))
        def export(self, **kwargs):
            assert observed.loaded, "export must use strictly loaded weights"
            observed.exports.append(kwargs)
            package = Path(kwargs["output_dir"]) / (kwargs["output_name"] + ".mlpackage")
            package.mkdir(parents=True)
            return package

    def load_file(path, device):
        assert Path(path) == tmp_path / "model.safetensors" and device == "cpu"
        observed.loads += 1
        return state.copy()

    def synchronize():
        observed.now += 1

    monkeypatch.setattr(metadata, "version", lambda name: "1.13.1")
    monkeypatch.setattr(layout.time, "perf_counter", lambda: observed.now)
    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRSeg2XLarge=Detector))
    monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(load_file=load_file))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        mps=SimpleNamespace(synchronize=synchronize), inference_mode=nullcontext,
        from_numpy=Tensor, float32=np.float32, float16=np.float16, bool=np.bool_,
        zeros=lambda shape, dtype: np.zeros(shape, dtype=dtype)))
    return observed


@pytest.mark.parametrize("installed", ["1.7.0", "1.13.0", "1.13.2"])
def test_torch_refuses_unpinned_runtime_before_loading(tmp_path, monkeypatch, torch_runtime, installed):
    from vbench import layout
    monkeypatch.setattr(metadata, "version", lambda name: installed)
    with pytest.raises(RuntimeError, match="1.13.1"):
        layout._torch_runner(tmp_path)
    assert torch_runtime.loads == 0 and not torch_runtime.compiled


def test_training_version_is_distinct_from_runtime_version(tmp_path, torch_runtime):
    from vbench import layout
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    config["rfdetr_version"] = "1.13.1"
    config_path.write_text(json.dumps(config))
    with pytest.raises(NotImplementedError, match="configuration"):
        layout._torch_runner(tmp_path)
    assert torch_runtime.loads == 0


@pytest.mark.parametrize("broken_key", ["missing", "unexpected"])
def test_strict_loader_still_refuses_learned_key_mismatches(tmp_path, torch_runtime, broken_key):
    from vbench import layout
    if broken_key == "missing":
        del torch_runtime.state["class_embed.weight"]
    else:
        torch_runtime.state["renamed.weight"] = object()
    with pytest.raises(RuntimeError, match="strict state mismatch"):
        layout._torch_runner(tmp_path)
    assert not torch_runtime.compiled


@pytest.mark.parametrize("stored_buffer", [False, True])
def test_legacy_schema_buffer_and_eager_outputs(tmp_path, torch_runtime, stored_buffer):
    from vbench import layout
    if stored_buffer:
        torch_runtime.state["_kp_active_mask"] = np.empty((0, 0), dtype=np.bool_)
    runner = layout._torch_runner(tmp_path)
    assert torch_runtime.inputs == []  # eager has no added warm-up
    tensor = np.ones((1, 3, 1920, 1920), dtype=np.float32)
    boxes, logits, masks = runner(tensor)
    np.testing.assert_array_equal(boxes, [[[.5, .25, 1, .5]]])
    np.testing.assert_array_equal(logits, [[[1, 2, 3, 4, 5]]])
    np.testing.assert_array_equal(masks, np.full((1, 1, 2, 2), -3))
    assert all(x.dtype == np.float32 for x in (boxes, logits, masks))
    assert torch_runtime.eager_calls == 1 and torch_runtime.compiled == []


@pytest.mark.parametrize("fp16,dtype", [(False, np.float32), (True, np.float16)])
def test_compiled_runner_warms_loaded_snapshot_and_returns_raw_float32(tmp_path, torch_runtime, fp16, dtype):
    from vbench import layout
    runner = layout._torch_runner(tmp_path, compiled=True, fp16=fp16)
    assert torch_runtime.loads == 1 and torch_runtime.eager_calls == 0
    assert torch_runtime.compiled == [dict(compile=True, batch_size=1, dtype=dtype, compile_backend="inductor")]
    assert len(torch_runtime.inputs) == 1
    assert torch_runtime.inputs[0].shape == (1, 3, 1920, 1920)
    assert torch_runtime.inputs[0].dtype == dtype
    assert runner.compile_s == 10.  # snapshot/compile 7, adapter warm-up 2, synchronization 1
    tensor = np.full((1, 3, 1920, 1920), .25, dtype=np.float32)
    boxes, logits, masks = runner(tensor)
    np.testing.assert_array_equal(boxes, [[[.5, .25, 1, .5]]])
    np.testing.assert_array_equal(logits, [[[1, 2, 3, 4, 5]]])
    np.testing.assert_array_equal(masks, np.full((1, 1, 2, 2), -3))
    assert all(x.dtype == np.float32 for x in (boxes, logits, masks))
    assert len(torch_runtime.inputs) == 2 and torch_runtime.inputs[-1].dtype == dtype
    assert torch_runtime.eager_calls == 0


@pytest.mark.parametrize("backend,compile_s,infer_s", [
    ("torch-mps", 0., 3.), ("torch-mps-compiled", 10., 3.), ("torch-mps-compiled-fp16", 10., 3.)])
def test_run_torch_backends_include_compile_in_load_only(tmp_path, monkeypatch, torch_runtime,
                                                       backend, compile_s, infer_s):
    from vbench import layout, sets
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(sets, "REPO_ROOT", tmp_path / "repo")
    def model_dir(name):
        assert name == "layout-torch"
        return tmp_path
    monkeypatch.setattr(layout.fetch, "model_dir", model_dir)
    monkeypatch.setattr(layout, "postprocess", lambda *args: [])
    page = tmp_path / "page.png"
    Image.new("RGB", (3, 2)).save(page)
    layout.run(backend, [page], tmp_path / "results")
    row = json.loads((tmp_path / f"results/layout-{backend}.jsonl").read_text())
    assert row["compile_s"] == compile_s
    assert row["load_s"] == compile_s + 1  # initial eager-device synchronization
    assert row["infer_s"] == infer_s
    assert row["regions"] == [] and row["page"] == "page.png"
    assert bool(torch_runtime.compiled) == (compile_s > 0)


def test_coreml_export_shares_strict_offline_loader_and_records_both_precisions(tmp_path, monkeypatch, torch_runtime):
    from vbench import coreml_export, layout, sets
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(sets, "REPO_ROOT", tmp_path / "repo")
    def model_dir(name):
        assert name == "layout-torch"
        return tmp_path
    monkeypatch.setattr(layout.fetch, "model_dir", model_dir)
    monkeypatch.setattr(metadata, "version", lambda name: {
        "rfdetr": "1.13.1", "torch": "2.15.0", "coremltools": "9.1.dev1"}[name])
    packages = coreml_export.export()
    assert [p.name for p in packages] == ["layout-fp32.mlpackage", "layout-fp16.mlpackage"]
    assert torch_runtime.loads == 1 and torch_runtime.eager_calls == 0 and not torch_runtime.compiled
    assert len(torch_runtime.exports) == 2
    for package, precision, settings in zip(packages, ["float32", "float16"], torch_runtime.exports):
        assert settings == dict(format="coreml", output_dir=str(tmp_path / "models/coreml"),
                                output_name=package.stem, shape=(1920, 1920), batch_size=1,
                                dynamic_batch=False, coreml_precision=precision, coreml_neural_engine=False)
        record = json.loads(package.with_suffix(".json").read_text())
        assert record["versions"] == dict(rfdetr="1.13.1", torch="2.15.0", coremltools="9.1.dev1")
        assert record["settings"] == {**settings, "shape": [1920, 1920]}
    assert __import__("os").environ["HF_HUB_OFFLINE"] == "1"


@pytest.mark.parametrize("broken_key", ["missing", "unexpected"])
def test_coreml_export_refuses_strict_key_mismatch(tmp_path, monkeypatch, torch_runtime, broken_key):
    from vbench import coreml_export, layout, sets
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(sets, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr(layout.fetch, "model_dir", lambda name: tmp_path)
    if broken_key == "missing":
        del torch_runtime.state["class_embed.weight"]
    else:
        torch_runtime.state["renamed.weight"] = object()
    with pytest.raises(RuntimeError, match="strict state mismatch"):
        coreml_export.export()
    assert not torch_runtime.exports


def test_coreml_export_refuses_existing_package_before_model_load(tmp_path, monkeypatch, torch_runtime):
    from vbench import coreml_export, sets
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(sets, "REPO_ROOT", tmp_path / "repo")
    (tmp_path / "models/coreml/layout-fp16.mlpackage").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        coreml_export.export()
    assert torch_runtime.loads == 0 and not torch_runtime.exports
