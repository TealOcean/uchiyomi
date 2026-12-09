"""Adapter boundary tests use synthetic tensors and inert fake model modules only."""
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest


def test_guard_refuses_unregistered_real_source(tmp_path):
    with pytest.raises(AssertionError, match="real reader"):
        importlib.util.spec_from_file_location("must_not_load", tmp_path / "models/mocr-ar/infer.py")


def test_factory_is_lazy_and_offline_precedes_first_hub_import():
    code = '''
import builtins, os, sys
os.environ['HF_HUB_OFFLINE'] = '0'
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'huggingface_hub':
        assert os.environ['HF_HUB_OFFLINE'] == '1', 'HF imported before offline guard'
    if name.split('.')[0] in {'torch', 'onnxruntime', 'transformers', 'safetensors'}:
        raise AssertionError('factory imported model runtime')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from vbench.readers import get, NAMES
assert [get(name).name for name in NAMES] == list(NAMES)
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.fixture
def torch_double(monkeypatch):
    state = SimpleNamespace(inference=False, syncs=0)
    @contextmanager
    def inference_mode():
        state.inference = True
        try:
            yield
        finally:
            state.inference = False
    def sync():
        state.syncs += 1
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=inference_mode,
                                                           mps=SimpleNamespace(synchronize=sync)))
    return state


def test_mocr_loads_verified_file_offline_and_uses_own_preprocessing(tmp_path, monkeypatch,
                                                               fake_model_source, torch_double):
    from vbench import fetch
    from vbench.readers import get
    source = fake_model_source("infer.py", '''
import os
assert os.environ['HF_HUB_OFFLINE'] == '1'
class MangaOCR:
    def __init__(self, path, device):
        assert device == 'mps'
        self.path = path
        self.calls = []
    def __call__(self, images, batch_size):
        self.calls.append((len(images), batch_size))
        return ['fixture'] * len(images)
''')
    monkeypatch.setattr(fetch, "model_dir", lambda name: source.parent if name == "mocr-ar" else pytest.fail(name))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    reader = get("mocr-ar")
    reader.load()
    images = [Image.new("RGB", (8, 9))] * 2
    assert reader.read(images) == ["fixture", "fixture"]
    assert reader.model.path == source.parent
    assert reader.model.calls == [(2, 32)]
    assert reader.warmup_size == 8
    assert torch_double.syncs > 0
    from vbench import read, sets
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(sets, "REPO_ROOT", tmp_path / "repo")
    image_path = tmp_path / "crop.png"
    images[0].save(image_path)
    crop = sets.Crop("c1", "f-bj1", "speech", "plain", "fixture", None, None, image_path)
    read.run(reader, [crop, crop], tmp_path / "out")
    assert reader.model.calls == [(8, 32), (2, 32), (1, 32), (1, 32)]


def test_hayai_builds_local_vision_config_and_disables_remote_code(tmp_path, monkeypatch,
                                                               fake_model_source, torch_double):
    from vbench import fetch
    from vbench.readers import get
    conf = fake_model_source("configuration_hayai.py", '''
import os
assert os.environ['HF_HUB_OFFLINE'] == '1'
assert os.environ['HAYAI_DISABLE_COMPILE'] == '1'
class HayaiConfig:
    @classmethod
    def from_pretrained(cls, path, **kw):
        assert kw == {'local_files_only': True}
        return cls()
''')
    fake_model_source("modeling_hayai.py", '''
from .configuration_hayai import HayaiConfig
class HayaiModel:
    @classmethod
    def from_pretrained(cls, path, **kw):
        assert kw['local_files_only'] is True
        assert kw['use_safetensors'] is True
        assert isinstance(kw['config'], HayaiConfig)
        assert kw['config'].vision_config == {'fixture_vision': 1}
        assert kw['output_loading_info'] is True
        return cls(), {'missing_keys': [], 'unexpected_keys': [], 'mismatched_keys': []}
    @staticmethod
    def _sanitize_special_modules(model):
        model.sanitized = True
    def to(self, device):
        assert device == 'mps'
        return self
    def eval(self):
        return self
    def ocr(self, images, processor, **kw):
        import torch
        assert processor.safe
        return ['あ'] * len(images)
''')
    fake_model_source("processing_hayai.py", '''
class HayaiProcessor:
    @classmethod
    def from_pretrained(cls, path, **kw):
        assert kw == {'local_files_only': True, 'trust_remote_code': False}
        result = cls(); result.safe = True
        return result
''')
    class VisionConfig:
        @classmethod
        def from_pretrained(cls, path, **kw):
            assert path == tmp_path / "siglip2-config"
            assert kw == dict(local_files_only=True)
            return cls()
        def to_dict(self):
            return {"fixture_vision": 1}
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(Siglip2VisionConfig=VisionConfig))
    monkeypatch.setattr(fetch, "model_dir", lambda name: conf.parent if name == "hayai" else tmp_path / name)
    reader = get("hayai")
    reader.load()
    # The real boundary must enter inference mode around the model call.
    original = reader.model.ocr
    def ocr(*args, **kwargs):
        assert torch_double.inference
        return original(*args, **kwargs)
    reader.model.ocr = ocr
    assert reader.read([Image.new("RGB", (10, 10))]) == ["あ"]
    assert reader.model.sanitized


@pytest.mark.parametrize("key", ["missing_keys", "mismatched_keys"])
def test_hayai_refuses_incomplete_checkpoint(key):
    from vbench.readers.hayai import check_loading_info
    info = {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": []}
    info[key] = ["decoder.depth_fusion.norms.0.weight"]
    with pytest.raises(RuntimeError, match="does not match"):
        check_loading_info(info)


def test_hayai_reports_unexpected_keys(capsys):
    from vbench.readers.hayai import check_loading_info
    check_loading_info({"missing_keys": [], "unexpected_keys": ["extra.weight"], "mismatched_keys": []})
    assert "extra.weight" in capsys.readouterr().err


@pytest.fixture
def ort_double(monkeypatch):
    sessions = []
    class Session:
        def __init__(self, path, **kwargs):
            self.path, self.options, self.feeds = Path(path), kwargs, []
            sessions.append(self)
        def get_inputs(self):
            if self.path.name == "rec.onnx":
                return [SimpleNamespace(name="x")]
            if "vision" in self.path.name:
                return [SimpleNamespace(name="pixel_values", type="tensor(float)", shape=[1, 3, 224, 224])]
            return [SimpleNamespace(name="input_ids", type="tensor(int64)", shape=[1, 1]),
                    SimpleNamespace(name="image_embeds", type="tensor(float)", shape=[1, 2, 4])] if "prefill" in self.path.name else [
                    SimpleNamespace(name="input_ids", type="tensor(int64)", shape=[1, 1]),
                    SimpleNamespace(name="past_key_values.0.key", type="tensor(float)", shape=[1, 1, "past", 4]),
                    SimpleNamespace(name="past_key_values.0.value", type="tensor(float)", shape=[1, 1, "past", 4])]
        def get_outputs(self):
            names = ["image_embeds"] if "vision" in self.path.name else ["logits", "present.0.key", "present.0.value"]
            return [SimpleNamespace(name=n) for n in names]
        def run(self, names, feed):
            self.feeds.append(feed)
            if self.path.name == "rec.onnx":
                # blank, あ, repeat, blank, あ, い -> ああい
                ids = [0, 1, 1, 0, 1, 2]
                logits = np.zeros((len(feed['x']), 6, 4))
                for t, c in enumerate(ids): logits[:, t, c] = 1
                return [logits]
            if "vision" in self.path.name:
                return [np.ones((1, 2, 4), np.float32)]
            logits = np.zeros((1, 1, 5), np.float32)
            logits[..., 3 if 'prefill' in self.path.name else 2] = 5
            return [logits, np.ones((1, 1, 3, 4), np.float32), np.ones((1, 1, 3, 4), np.float32)]
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=Session,
                        get_available_providers=lambda: ["CPUExecutionProvider", "CoreMLExecutionProvider"]))
    return sessions


def test_paddle_matches_app_bgr_padding_rotation_and_ctc(tmp_path, monkeypatch, ort_double):
    from vbench import fetch
    from vbench.readers import get
    (tmp_path / "ocr").mkdir()
    (tmp_path / "ocr/rec.txt").write_text("あ\nい\n")
    monkeypatch.setattr(fetch, "model_dir", lambda name: tmp_path if name == "paddle-pack" else pytest.fail(name))
    reader = get("paddle"); reader.load()
    assert reader.batch_size == 6
    assert reader.read([Image.new("RGB", (10, 20), (255, 0, 0)), Image.new("RGB", (1, 1))]) == ["ああい", ""]
    session = ort_double[0]
    assert session.options["providers"] == ["CPUExecutionProvider"]
    tensor = session.feeds[0]["x"]
    assert tensor.shape == (1, 3, 48, 320)
    np.testing.assert_array_equal(tensor[0, :, 0, 0], [-1, -1, 1])
    assert np.all(tensor[:, :, :, 96:] == 0)  # rotated width = 48 * 20/10 = 96


def test_baberu_coreml_settings_and_greedy_cache_loop(tmp_path, monkeypatch, ort_double):
    from vbench import fetch
    from vbench.readers import get
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer/vocab.json").write_text(json.dumps({"<pad>": 0, "<bos>": 1, "<eos>": 2, "あ": 3, "い": 4}))
    (tmp_path / "tokenizer/tokenizer_config.json").write_text(json.dumps({"bos_token": "<bos>", "eos_token": "<eos>"}))
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    monkeypatch.setenv("BENCH_COREML_UNITS", "CPU_AND_GPU")
    monkeypatch.setattr(fetch, "model_dir", lambda name: tmp_path if name == "baberu" else pytest.fail(name))
    reader = get("baberu"); reader.load()
    assert reader.read([Image.new("RGB", (40, 20), "white")]) == ["あ"]
    assert [s.path.name for s in ort_double] == ["vision_fp16.onnx", "decoder_prefill_int8.onnx", "decoder_step_int8.onnx"]
    for session in ort_double:
        assert session.options == dict(providers=["CoreMLExecutionProvider"], provider_options=[dict(
            ModelFormat="MLProgram", MLComputeUnits="CPU_AND_GPU", ModelCacheDirectory=str(tmp_path / "coreml-cache"))])
    assert ort_double[0].feeds[0]["pixel_values"].shape == (1, 3, 224, 224)
    assert ort_double[2].feeds[0]["input_ids"].tolist() == [[3]]
    assert ort_double[2].feeds[0]["past_key_values.0.key"].shape == (1, 1, 3, 4)
