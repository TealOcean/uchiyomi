import json
from pathlib import Path
import sys
import tomllib
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest


@pytest.mark.parametrize("backend,filename,units", [
    ("coreml-gpu-fp32", "layout-fp32.mlpackage", "gpu"),
    ("coreml-gpu-fp16", "layout-fp16.mlpackage", "gpu"),
    ("coreml-all-fp16", "layout-fp16.mlpackage", "all"),
])
def test_native_backend_uses_package_units_raw_outputs_and_load_timing(tmp_path, monkeypatch,
                                                                    backend, filename, units):
    # Catches wrong package/unit routing, dict-order mapping, dtype loss and compile charged per page.
    from vbench import layout, sets
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(sets, "REPO_ROOT", tmp_path / "repo")
    package = tmp_path / "models/coreml" / filename
    package.mkdir(parents=True)
    clock = [0.]
    monkeypatch.setattr(layout.time, "perf_counter", lambda: clock[0])
    boxes = np.array([[[.5, .5, 1, 1]]], dtype=np.float16)
    logits = np.full((1, 1, 5), -20, dtype=np.float16)
    masks = np.full((1, 1, 2, 2), -3, dtype=np.float16)
    inputs = []
    class Model:
        def __init__(self, path, *, compute_units):
            assert Path(path) == package and compute_units == units
            clock[0] += 7
        def get_spec(self):
            return SimpleNamespace(description=SimpleNamespace(
                input=[SimpleNamespace(name="images_generated")],
                output=[SimpleNamespace(name=name) for name in ["var_boxes", "var_logits", "var_masks"]]))
        def predict(self, values):
            assert set(values) == {"images_generated"}
            inputs.append(values["images_generated"])
            clock[0] += 2
            # Deliberately different from the model spec's order.
            return {"var_masks": masks, "var_boxes": boxes, "var_logits": logits}
    monkeypatch.setitem(sys.modules, "coremltools", SimpleNamespace(
        ComputeUnit=SimpleNamespace(CPU_AND_GPU="gpu", ALL="all"), models=SimpleNamespace(MLModel=Model)))
    def wrong_fetch(name):
        pytest.fail(f"native backend must load its exported package, attempted fetch {name}")
    monkeypatch.setattr(layout.fetch, "model_dir", wrong_fetch)
    original = layout.postprocess
    def postprocess(b, l, m, page_size, resized):
        for actual, expected in zip((b, l, m), (boxes, logits, masks)):
            assert actual.dtype == np.float32
            np.testing.assert_array_equal(actual, expected)
        return original(b, l, m, page_size, resized)
    monkeypatch.setattr(layout, "postprocess", postprocess)
    pages = [tmp_path / "one.png", tmp_path / "two.png"]
    for page in pages:
        Image.new("RGB", (3, 2), "black").save(page)
    layout.run(backend, pages, tmp_path / "results")
    rows = [json.loads(line) for line in (tmp_path / f"results/layout-{backend}.jsonl").read_text().splitlines()]
    assert [row["page"] for row in rows] == ["one.png", "two.png"]
    assert all(row["load_s"] == row["compile_s"] == 7 and row["infer_s"] == 2
               and row["regions"] == [] for row in rows)
    expected, _ = layout.preprocess(Image.new("RGB", (3, 2), "black"))
    assert len(inputs) == 2
    for tensor in inputs:
        assert tensor.dtype == np.float32
        np.testing.assert_array_equal(tensor, expected)


@pytest.mark.parametrize("symlink", ["none", "root", "coreml-directory"])
def test_export_refuses_repo_destination_before_loading_any_runtime(tmp_path, monkeypatch, symlink):
    # Catches unchecked root and symlink escape; must refuse before any model work or mkdir.
    from vbench import coreml_export, sets
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(sets, "REPO_ROOT", repo)
    root = repo / "root"
    root.mkdir()
    if symlink == "root":
        alias = tmp_path / "root-alias"
        alias.symlink_to(root, target_is_directory=True)
        root = alias
    elif symlink == "coreml-directory":
        destination = root
        root = tmp_path / "external-root"
        (root / "models").mkdir(parents=True)
        (root / "models/coreml").symlink_to(destination, target_is_directory=True)
    monkeypatch.setenv("VISION_BENCH_ROOT", str(root))
    with pytest.raises(ValueError, match="outside the git worktree"):
        coreml_export.export()
    assert not list((repo / "root").iterdir())


def test_export_coreml_extra_is_pinned_with_only_package_prerelease_policy():
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert project["project"]["optional-dependencies"]["coreml"] == ["coremltools==9.1.dev1"]
    assert project["tool"]["uv"]["prerelease-package"] == {"coremltools": "allow"}
    assert "prerelease" not in project["tool"]["uv"]
    assert project["tool"]["uv"]["no-build"] is True
