"""Score page-pixel layout regions against harness source boxes and F crops."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import rle, sets


def _rows(rows):
    if isinstance(rows, (str, Path)):
        rows = [json.loads(line) for line in Path(rows).read_text().splitlines()]
    result = {}
    for row in rows:
        if row["page"] in result:
            raise ValueError("duplicate layout page")
        result[row["page"]] = row
    return result


def _page(rows, name):
    if name not in rows:
        raise ValueError(f"missing layout page: {name}")
    return rows[name]


def _masks(row):
    result = []
    for region in row["regions"]:
        if region["cls"] == "bubble":
            mask = rle.decode(region["mask_rle"])
            if mask.shape != (row["H"], row["W"]):
                raise ValueError("bubble mask dimensions differ from page")
            result.append((region, mask))
    return result


def _box(box, width, height):
    if len(box) != 4 or not np.isfinite(box).all():
        raise ValueError("invalid source box")
    x0, y0, x1, y1 = box
    if x1 < x0 or y1 < y0:
        raise ValueError("reversed source box")
    return (max(0, min(width, int(np.floor(x0)))), max(0, min(height, int(np.floor(y0)))),
            max(0, min(width, int(np.ceil(x1)))), max(0, min(height, int(np.ceil(y1)))))


def bubbles(rows, groups) -> list[dict]:
    rows = _rows(rows)
    if isinstance(groups, (str, Path)):
        records = [json.loads(p.read_text()) for p in sorted(Path(groups).glob("*.json")) if p.name != "summary.json"]
    else:
        records = groups  # iterable of harness PageRecord objects
    result = []
    for record in records:
        row = _page(rows, record["page"])
        masks = _masks(row)
        for index, group in enumerate(record["groups"]):
            if "boxes" not in group:
                raise ValueError("harness group lacks source boxes; regenerate the log with boxes")
            source = np.zeros((row["H"], row["W"]), dtype=bool)
            for box in group["boxes"]:
                x0, y0, x1, y1 = _box(box, row["W"], row["H"])
                source[y0:y1, x0:x1] = True
            area = int(source.sum())  # union: overlapping source boxes count once
            best, overlap = None, 0
            for region, mask in masks:
                count = int(np.count_nonzero(source & mask))
                if count > overlap:
                    best, overlap = region, count
            result.append(dict(page=record["page"], group=index, outcome=group["outcome"],
                               bubble=best, covered=overlap / area if area else 0.0))
    return result


def captions(rows, crops) -> dict:
    rows = _rows(rows)
    result = {}
    for crop in crops:
        if crop.set != "f-bj1":
            continue
        row = _page(rows, crop.page)
        if crop.id in result or crop.box is None:
            raise ValueError("duplicate crop id or missing F box")
        x0, y0, x1, y1 = crop.box
        area = max(0, x1 - x0) * max(0, y1 - y0)
        best, rank = None, (-1, -1, -1)
        for region in row["regions"]:
            if region["cls"] not in {"text", "onomatopoeia"}:
                continue
            a, b, c, d = region["box"]
            intersection = max(0, min(x1, c) - max(x0, a)) * max(0, min(y1, d) - max(y0, b))
            union = area + max(0, c - a) * max(0, d - b) - intersection
            iou, covered = intersection / union if union else 0, intersection / area if area else 0
            candidate = (iou, covered, region["score"])
            if (iou >= .3 or covered >= .5) and candidate > rank:
                best, rank = region, candidate
        cx, cy = int((x0 + x1) / 2), int((y0 + y1) / 2)
        inside = any(0 <= cy < mask.shape[0] and 0 <= cx < mask.shape[1] and bool(mask[cy, cx])
                     for _, mask in _masks(row))
        result[crop.id] = dict(found=best is not None, as_sfx=best is not None and best["cls"] == "onomatopoeia",
                               in_bubble=inside)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--crops", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.groups and not args.crops:
        parser.error("--groups or --crops is required")
    out = sets.private_output(args.out)
    result = {}
    if args.groups:
        result["bubbles"] = bubbles(args.rows, args.groups)
    if args.crops:
        result["captions"] = captions(args.rows, sets.load(args.crops))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
