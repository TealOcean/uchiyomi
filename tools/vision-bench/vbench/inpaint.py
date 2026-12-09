"""Clean caption windows and write private source/render/cleaned contact sheets."""

import argparse
import json
import math
from pathlib import Path
import re
import time
from typing import Literal

import numpy as np
from PIL import Image

from . import lama, rle, sets
from .read import _Peak


def _dilate(mask, radius):
    """Binary square max-pool (2r+1, stride 1, zero padding r), without Torch."""
    if radius == 0:
        return mask.copy()
    k = 2 * radius + 1
    integral = np.pad(mask, radius).astype(np.int64)
    integral = np.pad(integral, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (integral[k:, k:] - integral[:-k, k:] - integral[k:, :-k] + integral[:-k, :-k]) > 0


def _panel(row, box, W, H):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    panels = [r['box'] for r in row['regions'] if r['cls'] == 'panel'
              and r['box'][0] <= cx < r['box'][2] and r['box'][1] <= cy < r['box'][3]]
    if not panels:
        return 0, 0, W, H
    p = min(panels, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return max(0, math.floor(p[0])), max(0, math.floor(p[1])), min(W, math.ceil(p[2])), min(H, math.ceil(p[3]))


def caption_mask(row, box, W, H) -> np.ndarray:
    """Union overlapping text/onomatopoeia masks, widen, then clip to the panel."""
    if not (0 <= box[0] < box[2] <= W and 0 <= box[1] < box[3] <= H):
        raise ValueError('crop box must be within the page')
    x0, y0, x1, y1 = math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])
    full = np.zeros((H, W), bool)
    for region in row['regions']:
        if region['cls'] not in {'text', 'onomatopoeia'}:
            continue
        mask = rle.decode(region['mask_rle'])
        if mask.shape != full.shape:
            raise ValueError('layout mask differs from page dimensions')
        if mask[y0:y1, x0:x1].any():
            full |= mask
    full = _dilate(full, round(.007 * min(W, H)))
    left, top, right, bottom = _panel(row, box, W, H)
    full[:top] = False
    full[bottom:] = False
    full[:, :left] = False
    full[:, right:] = False
    return full


def _ring(mask):
    return _dilate(mask, 6) & ~mask


def tier(img, mask) -> Literal['flat', 'gradient', 'lama']:
    image = np.asarray(img)
    mask = np.asarray(mask, dtype=bool)
    if image.shape != (*mask.shape, 3) or mask.ndim != 2:
        raise ValueError('invalid image/mask shape')
    ring = _ring(mask)
    if not ring.any():
        return 'lama'  # No evidence for a simpler fill.
    values = image[ring].astype(np.float64)
    if np.all(np.abs(values - np.median(values, axis=0)) <= 16):
        return 'flat'
    y, x = np.nonzero(ring)
    design = np.column_stack((x, y, np.ones(len(x))))
    residual = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    if np.all(np.abs(residual - np.median(residual, axis=0)) <= 16):
        return 'gradient'
    return 'lama'


def _window(row, box, mask):
    H, W = mask.shape
    y, x = np.nonzero(mask)
    left, top, right, bottom = _panel(row, box, W, H)
    return (max(left, int(x.min()) - 256), max(top, int(y.min()) - 256),
            min(right, int(x.max()) + 1 + 256), min(bottom, int(y.max()) + 1 + 256))


def clean_window(source, local_mask, get_lama):
    """Choose the fill and retain only masked pixels; load LaMa only if needed."""
    selected = tier(source, local_mask)
    try:
        if selected == 'flat':
            cleaned = np.broadcast_to(np.median(source[_ring(local_mask)], axis=0), source.shape)
        elif selected == 'gradient':
            import cv2
            cleaned = cv2.inpaint(source, local_mask.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
        else:
            cleaned = get_lama()(source, local_mask)
        return selected, np.where(local_mask[..., None], cleaned, source).astype(np.uint8)
    except Exception as error:
        # Preserve run's original failed-crop row without repeating tier analysis.
        error._vbench_clean_tier = selected
        raise


def run(crops, rows, pages_dir, renders_dir, out, limit=None):
    """Keep a row for every crop, including skipped and failed crops, plus one peak."""
    out = sets.private_output(out)
    crops = list(crops)
    if limit is not None:
        if limit < 0:
            raise ValueError('limit must be nonnegative')
        crops = crops[:limit]
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+', crop.id) for crop in crops):
        raise ValueError('unsafe crop id')
    if len({crop.id for crop in crops}) != len(crops):
        raise ValueError('duplicate crop id')
    layouts = {}
    for row in rows:
        if 'page' not in row:  # Permit a layout summary record.
            continue
        if row['page'] in layouts:
            raise ValueError('duplicate layout page')
        layouts[row['page']] = row
    out.mkdir(parents=True, exist_ok=True)
    temporary = sets._inside(out, 'inpaint.jsonl.tmp')
    target = sets._inside(out, 'inpaint.jsonl')
    lama_runner = None

    def get_lama():
        nonlocal lama_runner
        if lama_runner is None:
            lama_runner = lama.load()
        return lama_runner

    with temporary.open('w') as stream:
        with _Peak() as peak:
            for crop in crops:
                result = dict(id=crop.id, tier='none', window_px=[0, 0], mask_px=0, ms=0., error=None)
                start = None
                try:
                    if crop.box is not None:
                        with Image.open(sets._inside(Path(pages_dir), crop.page)) as im:
                            image = np.array(im.convert('RGB'))
                        H, W = image.shape[:2]
                        row = layouts[crop.page]
                        if (row['W'], row['H']) != (W, H):
                            raise ValueError('layout dimensions differ from source page')
                        mask = caption_mask(row, crop.box, W, H)
                        result['mask_px'] = int(mask.sum())
                        if mask.any():
                            x0, y0, x1, y1 = _window(row, crop.box, mask)
                            source = image[y0:y1, x0:x1]
                            local_mask = mask[y0:y1, x0:x1]
                            result['window_px'] = [x1 - x0, y1 - y0]
                            render_name = Path(crop.page).with_suffix('.en.jpg').as_posix()
                            with Image.open(sets._inside(Path(renders_dir), render_name)) as im:
                                if im.size != (W, H):
                                    raise ValueError('render dimensions differ from source page')
                                rendered = np.array(im.convert('RGB'))[y0:y1, x0:x1]
                            start = time.perf_counter()
                            result['tier'], cleaned = clean_window(source, local_mask, get_lama)
                            result['ms'] = (time.perf_counter() - start) * 1000
                            start = None
                            clean_path = sets._inside(out, f'clean/{crop.id}.png')
                            sheet_path = sets._inside(out, f'sheets/{crop.id}.png')
                            clean_path.parent.mkdir(parents=True, exist_ok=True)
                            sheet_path.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(cleaned).save(clean_path)
                            Image.fromarray(np.concatenate((source, rendered, cleaned), axis=1)).save(sheet_path)
                except Exception as error:
                    result['error'] = type(error).__name__
                    result['tier'] = getattr(error, '_vbench_clean_tier', result['tier'])
                    if start is not None:
                        result['ms'] = (time.perf_counter() - start) * 1000
                peak.sample()
                stream.write(json.dumps(result, allow_nan=False) + '\n')
        stream.write(json.dumps(dict(peak_gb=peak.peak / 2**30), allow_nan=False) + '\n')
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('set_dir', type=Path)
    parser.add_argument('layout', type=Path)
    parser.add_argument('pages_dir', type=Path)
    parser.add_argument('renders_dir', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--kinds', default='caption,sign')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error('--limit must be nonnegative')
    kinds = set(args.kinds.split(','))
    if kinds - sets.READING_KINDS:
        parser.error('unknown --kinds selection')
    crops = [crop for crop in sets.load(args.set_dir) if crop.kind in kinds]
    rows = [json.loads(line) for line in args.layout.read_text().splitlines() if line.strip()]
    run(crops, rows, args.pages_dir, args.renders_dir, args.out, limit=args.limit)


if __name__ == '__main__':
    main()
