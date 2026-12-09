"""Build the private F reading set; persist portable JSONL manifests."""

import argparse
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

from PIL import Image

READING_KINDS = {"caption", "speech", "sfx", "sign"}
EXCLUDED_KINDS = {"noise", "mixed", "fragment"}


@dataclass(frozen=True)
class Crop:
    id: str
    set: str
    kind: str
    style: str
    truth: str
    page: str | None
    box: tuple[int, int, int, int] | None
    image: Path


def _inside(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not relative or path == Path("."):
        raise ValueError("expected a relative path within the input/output directory")
    target = root / path
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("path escapes the input/output directory")
    return target


def build(caption_dir: Path, pages_dir: Path, out: Path) -> list[Crop]:
    caption_dir, pages_dir, out = map(Path, (caption_dir, pages_dir, out))
    candidates = json.loads((caption_dir / "candidates.json").read_text())
    if not isinstance(candidates, list):
        raise ValueError("candidates.json must be an array of id/page/box records")
    labels = {}
    with (caption_dir / "labels.tsv").open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not {"id", "kind", "text"}.issubset(reader.fieldnames or []):
            raise ValueError("labels.tsv requires id, kind, text columns")
        for row in reader:
            if row["id"] in labels or row["kind"] not in READING_KINDS | EXCLUDED_KINDS or row["text"] is None:
                raise ValueError("duplicate or invalid label")
            labels[row["id"]] = row
    stylized = {line.strip() for line in (caption_dir / "stylized.txt").read_text().splitlines() if line.strip()}
    crops = []
    seen = set()
    for candidate in candidates:
        ident = candidate["id"]
        if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", ident) or ident in seen:
            raise ValueError("unsafe or duplicate candidate id")
        seen.add(ident)
        if ident not in labels:
            raise ValueError(f"candidate {ident} has no label")
        label = labels[ident]
        if label["kind"] not in READING_KINDS:
            continue
        page = candidate["page"]
        image_path = _inside(pages_dir, page)
        box = candidate["box"]
        if not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box):
            raise ValueError(f"invalid box for {ident}")
        left, top, right, bottom = box
        with Image.open(image_path) as image:
            if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
                raise ValueError(f"box outside page or empty: {ident}")
        crops.append(Crop(ident, "f-bj1", label["kind"], "stylized" if ident in stylized else "plain",
                          label["text"], page, tuple(box), _inside(out, f"crops/{ident}.png")))
    if labels.keys() - seen or stylized - seen:
        raise ValueError("labels/stylized ids absent from candidates")
    # Validate all records before writing images or replacing the manifest.
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for crop in crops:
        crop.image.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(_inside(pages_dir, crop.page)) as image:
            image.crop(crop.box).convert("RGB").save(crop.image)
        row = asdict(crop)
        row["image"] = crop.image.relative_to(out).as_posix()
        records.append(json.dumps(row, ensure_ascii=False))
    manifest = out / "crops.jsonl"
    temporary = manifest.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(row + "\n" for row in records))
    temporary.replace(manifest)
    return crops


def load(out: Path) -> list[Crop]:
    out = Path(out)
    crops = []
    seen = set()
    for line in (out / "crops.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["id"] in seen or row["set"] != "f-bj1" or row["kind"] not in READING_KINDS or row["style"] not in {"plain", "stylized"}:
            raise ValueError("duplicate or invalid F crop record")
        seen.add(row["id"])
        row["image"] = _inside(out, row["image"])
        if row["box"] is not None:
            row["box"] = tuple(row["box"])
        crops.append(Crop(**row))
    return crops


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("caption_dir", type=Path)
    parser.add_argument("pages_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.caption_dir, args.pages_dir, args.out)


if __name__ == "__main__":
    main()
