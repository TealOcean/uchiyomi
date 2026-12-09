import json
from pathlib import Path
import shutil

from PIL import Image
import pytest

from vbench import sets


@pytest.fixture
def inputs(tmp_path):
    captions, pages = tmp_path / "captions", tmp_path / "pages"
    captions.mkdir()
    pages.mkdir()
    image = Image.new("RGB", (100, 100), "white")
    image.paste("black", (10, 20, 30, 40))
    image.save(pages / "p-001.png")
    (captions / "candidates.json").write_text(json.dumps([
        {"id": "c000", "page": "p-001.png", "box": [10, 20, 30, 40]},
        {"id": "c001", "page": "p-001.png", "box": [40, 50, 60, 70]},
    ]))
    (captions / "labels.tsv").write_text("id\tkind\ttext\tnote\nc000\tcaption\tfixture\t\nc001\tnoise\t\t\n")
    (captions / "stylized.txt").write_text("")
    return captions, pages, tmp_path / "out"


def test_build_skips_noise_and_keeps_ids(inputs):
    captions, pages, out = inputs
    crops = sets.build(captions, pages, out)
    assert len(crops) == 1
    crop = crops[0]
    assert (crop.id, crop.set, crop.kind, crop.style, crop.truth) == ("c000", "f-bj1", "caption", "plain", "fixture")
    assert crop.page == "p-001.png" and crop.box == (10, 20, 30, 40)
    with Image.open(crop.image) as image:
        assert image.size == (20, 20)
        assert image.getpixel((0, 0)) == (0, 0, 0)
    assert sets.load(out) == crops


def test_build_marks_stylized(inputs):
    captions, pages, out = inputs
    (captions / "stylized.txt").write_text("c000\n")
    assert sets.build(captions, pages, out)[0].style == "stylized"


def test_build_reads_text_column_and_ignores_note(inputs):
    captions, pages, out = inputs
    (captions / "labels.tsv").write_text(
        "id\tkind\ttext\tnote\n"
        "c000\tcaption\tテスト\tannotation, not transcription\n"
        "c001\tnoise\t\t\n"
    )
    crops = sets.build(captions, pages, out)
    assert len(crops) == 1
    assert crops[0].truth == "テスト"
    assert sets.load(out)[0].truth == "テスト"


@pytest.mark.parametrize("kind", ["speech", "sfx", "sign", "mixed", "fragment", "noise"])
def test_build_reading_kinds(inputs, kind):
    captions, pages, out = inputs
    (captions / "labels.tsv").write_text(f"id\tkind\ttext\tnote\nc000\t{kind}\tfixture\t\nc001\tnoise\t\t\n")
    result = sets.build(captions, pages, out)
    assert len(result) == (1 if kind in {"speech", "sfx", "sign"} else 0)


def test_manifest_moves_with_crop_images(inputs):
    captions, pages, out = inputs
    sets.build(captions, pages, out)
    row = json.loads((out / "crops.jsonl").read_text())
    assert row["image"] == "crops/c000.png"
    moved = out.with_name("moved")
    shutil.move(out, moved)
    assert sets.load(moved)[0].image == moved / "crops/c000.png"


@pytest.mark.parametrize("change", ["missing-label", "duplicate", "invalid-box", "escape-page", "escape-id"])
def test_build_rejects_invalid_inputs(inputs, change):
    captions, pages, out = inputs
    candidates = json.loads((captions / "candidates.json").read_text())
    if change == "missing-label":
        (captions / "labels.tsv").write_text("id\tkind\ttext\tnote\nc001\tnoise\t\t\n")
    elif change == "duplicate":
        candidates[1]["id"] = "c000"
    elif change == "invalid-box":
        candidates[0]["box"] = [30, 40, 10, 20]
    elif change == "escape-page":
        candidates[0]["page"] = "../outside.png"
    else:
        candidates[0]["id"] = "../escape"
    (captions / "candidates.json").write_text(json.dumps(candidates))
    with pytest.raises(ValueError):
        sets.build(captions, pages, out)


def test_load_rejects_escaping_image(inputs):
    _, _, out = inputs
    out.mkdir()
    (out / "crops.jsonl").write_text(json.dumps({"id": "c000", "set": "f-bj1", "kind": "caption", "style": "plain",
        "truth": "fixture", "page": None, "box": None, "image": "../escape.png"}) + "\n")
    with pytest.raises(ValueError):
        sets.load(out)
