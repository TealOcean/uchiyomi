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


@pytest.fixture(autouse=True)
def private_root(tmp_path, monkeypatch):
    monkeypatch.setenv("VISION_BENCH_ROOT", str(tmp_path))
    # The coordinator's test TMPDIR is itself in the checkout; simulate its boundary.
    monkeypatch.setattr(sets, "REPO_ROOT", tmp_path / "worktree", raising=False)


def test_add_jmb_filters_and_preserves_f_manifest(inputs):
    captions, pages, out = inputs
    sets.build(captions, pages, out)
    root = out.parent / "jmb"
    (root / "crops").mkdir(parents=True)
    rows = []
    for i, (role, style, rating) in enumerate([
        ("sfx", "handwritten", "g"), ("dialogue", "printed", "g"),
        ("dialogue", "handwritten", "e"), ("dialogue", "handwritten", "q"),
        ("dialogue", "handwritten", "g"), ("dialogue", "decorative_font", "g"),
        ("dialogue", "sfx_lettering", "g"),
    ]):
        rows.append(dict(file_name=f"fake{i}.png", key=f"fake{i}", text=f"invented {i}",
                         sol_role=role, visual_style=style, rating=rating, crop_wh=[8, 6]))
        Image.new("RGB", (8, 6), "white").save(root / "crops" / f"fake{i}.png")
    (root / "crops/metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = sets.add_jmb(root, out)
    assert [(c.id, c.set, c.truth) for c in result] == [
        ("jmb-fake4", "jmb-handwritten", "invented 4"),
        ("jmb-fake5", "jmb-stylized", "invented 5"),
        ("jmb-fake6", "jmb-stylized", "invented 6"),
    ]
    assert all(c.page is None and c.box is None for c in result)
    assert [c.id for c in sets.load(out)] == ["c000", "jmb-fake4", "jmb-fake5", "jmb-fake6"]
    assert sets.add_jmb(root, out) == result  # replace JMB slice, no duplication


@pytest.mark.parametrize("builder", ["jmb", "f"])
@pytest.mark.parametrize("location", ["repo", "symlink", "outside-root"])
def test_builders_refuse_nonprivate_output(inputs, monkeypatch, builder, location):
    captions, pages, out = inputs
    repo = out.parent / "worktree"
    repo.mkdir()
    if location == "repo":
        out = repo / "private-data"
    elif location == "symlink":
        link = out.parent / "linked"
        link.symlink_to(repo, target_is_directory=True)
        out = link / "private-data"
    else:
        monkeypatch.setenv("VISION_BENCH_ROOT", str(out.parent / "dedicated"))
    with pytest.raises(ValueError, match="worktree|VISION_BENCH_ROOT"):
        if builder == "jmb":
            sets.add_jmb(out.parent / "missing", out)
        else:
            sets.build(captions, pages, out)
    assert not out.exists()


def test_add_jmb_refuses_real_repository_before_reading(monkeypatch, tmp_path):
    repo = Path(sets.__file__).resolve().parents[3]
    monkeypatch.setattr(sets, "REPO_ROOT", repo)
    with pytest.raises(ValueError, match="worktree"):
        sets.add_jmb(tmp_path / "missing", repo / "must-not-create-jmb")
    assert not (repo / "must-not-create-jmb").exists()
