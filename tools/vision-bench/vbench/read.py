"""Score reading adapters without dropping failed or tiny crops."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import time

from PIL import Image

from . import metrics, sets
from .footprint import footprint
from .readers import NAMES, Reader, get


class _Peak:
    def __enter__(self):
        self.peak = 0
        self.failure = None
        self.sample()
        return self

    def sample(self):
        try:
            value = footprint(os.getpid(), peak=True)
            if not math.isfinite(value):
                raise RuntimeError("process physical footprint is unreadable")
            self.peak = max(self.peak, value)
        except Exception as error:
            self.failure = error

    def __exit__(self, *exc):
        self.sample()
        if self.failure is not None and exc[0] is None:
            raise self.failure


def _read(reader, images):
    try:
        predictions = reader.read(images)
        if len(predictions) != len(images) or any(not isinstance(p, str) for p in predictions):
            raise ValueError("reader returned invalid prediction count/type")
        return [(pred, None) for pred in predictions]
    except Exception as error:
        if len(images) == 1:
            return [("", type(error).__name__)]
        return [item for image in images for item in _read(reader, [image])]


def run(reader: Reader, crops: list[sets.Crop], out: Path, batch: int | None = None):
    out = sets.private_output(out)
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", reader.name):
        raise ValueError("unsafe reader name")
    batch = batch if batch is not None else getattr(reader, "batch_size", 1)
    if batch <= 0:
        raise ValueError("batch must be positive")
    reader.batch_size = batch
    out.mkdir(parents=True, exist_ok=True)
    target = sets._inside(out, f"read-{reader.name}.jsonl")
    temporary = sets._inside(out, target.name + ".tmp")
    with _Peak() as peak:
        start = time.perf_counter()
        reader.load()
        # Keep PIL objects independent of open file descriptors. Failed images retain their rows.
        images, results = [], []
        for crop in crops:
            try:
                with Image.open(crop.image) as im:
                    image = im.convert("RGB") if min(im.size) > 3 else None
                images.append(image)
                results.append(("", None))
            except Exception as error:
                images.append(None)
                results.append(("", type(error).__name__))
        valid = [(i, im) for i, im in enumerate(images) if im is not None]
        if valid:
            warm_size = getattr(reader, "warmup_size", min(batch, len(valid)))
            warm = [valid[i % len(valid)][1] for i in range(warm_size)]
            _read(reader, warm)  # First call and fallback are excluded from inference timing.
        load_s = time.perf_counter() - start
        peak.sample()
        elapsed = 0.
        for offset in range(0, len(valid), batch):
            chunk = valid[offset:offset + batch]
            start = time.perf_counter()
            predictions = _read(reader, [im for _, im in chunk])
            elapsed += time.perf_counter() - start
            for (index, _), prediction in zip(chunk, predictions):
                results[index] = prediction
            peak.sample()
        single_s, single_n = 0., 0
        for image in images[:32]:
            if image is None:
                continue
            start = time.perf_counter()
            _read(reader, [image])
            single_s += time.perf_counter() - start
            single_n += 1
            peak.sample()
    summary = dict(load_s=load_s, ms_per_crop_batched=elapsed * 1000 / len(valid) if valid else None,
                   ms_per_crop_single=single_s * 1000 / single_n if single_n else None,
                   peak_gb=peak.peak / 2**30)
    with temporary.open("w") as stream:
        for crop, (pred, error) in zip(crops, results):
            row = dict(id=crop.id, set=crop.set, kind=crop.kind, style=crop.style, pred=pred, error=error,
                       exact=metrics.exact(pred, crop.truth), cer=metrics.cer(pred, crop.truth))
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.write(json.dumps(summary, allow_nan=False) + "\n")
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", choices=NAMES)
    parser.add_argument("set_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sets")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")
    crops = sets.load(args.set_dir)
    if args.sets:
        selected = set(args.sets.split(","))
        known = {"f", "f-bj1", "jmb-handwritten", "jmb-stylized"}
        if selected - known:
            parser.error("unknown --sets selection")
        crops = [c for c in crops if c.set in selected or ("f" in selected and c.set.startswith("f-"))]
    if args.limit is not None:
        crops = crops[:args.limit]
    run(get(args.reader), crops, args.out, args.batch)


if __name__ == "__main__":
    main()
