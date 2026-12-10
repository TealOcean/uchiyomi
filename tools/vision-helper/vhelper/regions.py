"""Turn layout rows into translation units: bubbles, captions and sound effects.

Worker side only (imports the kit's inpaint module); the front end never imports this.
"""

import math
from typing import Literal, TypedDict

import numpy as np

from vbench import rle
from vbench.inpaint import _dilate, _panel

# Lettering tones closer than this (luminance, 0-255) to the background count as background.
TONE_GAP = 48
# An onomatopoeia block with this share of its box inside a bubble's text block is a duplicate of that text.
SFX_DUPLICATE = .5


class Region(TypedDict):
    id: str
    cls: Literal['bubble', 'caption', 'sfx']
    box: list[float]
    shape: dict | None
    ink: dict
    blocks: list[list[float]]
    fill: list[int] | None
    outline: list[int] | None
    tilt: float


def reading_order(blocks: list[list[float]]) -> list[int]:
    """Vertical lines right to left; horizontal lines top to bottom, then left to right.

    The blocks are vertical when tall ones are at least as many as wide ones (Japanese default).
    """
    if not blocks:
        return []
    tall = sum((b[3] - b[1]) > (b[2] - b[0]) for b in blocks)
    wide = sum((b[2] - b[0]) > (b[3] - b[1]) for b in blocks)
    centres = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in blocks]
    if tall >= wide:
        key = lambda i: (-centres[i][0], centres[i][1])
    else:
        key = lambda i: (centres[i][1], centres[i][0])
    return sorted(range(len(blocks)), key=key)


def _union_box(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _contains(box, x, y):
    return box[0] <= x < box[2] and box[1] <= y < box[3]


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _gap(a, b):
    """Chebyshev distance between two boxes; 0 when they overlap or touch."""
    dx = max(0.0, b[0] - a[2], a[0] - b[2])
    dy = max(0.0, b[1] - a[3], a[1] - b[3])
    return max(dx, dy)


def _groups(boxes, reach):
    """Union-find over boxes that overlap or lie within `reach` of each other."""
    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _gap(boxes[i], boxes[j]) <= reach:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(boxes)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _overlap(a, b):
    """Area shared by two boxes."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _rect(box, W, H):
    mask = np.zeros((H, W), bool)
    x0, y0 = max(0, math.floor(box[0])), max(0, math.floor(box[1]))
    x1, y1 = min(W, math.ceil(box[2])), min(H, math.ceil(box[3]))
    mask[y0:y1, x0:x1] = True
    return mask


def _own_ink(row, blocks, W, H, exclude=None):
    """A region's own blocks only: union, widen by round(.007 * min(W, H)), clip to the panel of their box,
    then remove `exclude` (sound effects stay as drawn, so no other region's ink may cover them)."""
    ink = np.zeros((H, W), bool)
    for block in blocks:
        ink |= block['mask']
    ink = _dilate(ink, round(.007 * min(W, H)))
    left, top, right, bottom = _panel(row, _union_box([b['box'] for b in blocks]), W, H)
    clip = np.zeros_like(ink)
    clip[top:bottom, left:right] = True
    ink &= clip
    if exclude is not None:
        ink &= ~exclude
    return ink


def _rows(boxes):
    """Group box indices into rows, top to bottom: a box joins a row when its vertical overlap with a member
    is more than half the shorter one's height."""
    rows = []
    for i in sorted(range(len(boxes)), key=lambda i: (boxes[i][1], boxes[i][3])):
        top, bottom = boxes[i][1], boxes[i][3]
        for members in rows:
            if any(min(bottom, boxes[j][3]) - max(top, boxes[j][1])
                   > .5 * min(bottom - top, boxes[j][3] - boxes[j][1]) for j in members):
                members.append(i)
                break
        else:
            rows.append([i])
    rows.sort(key=lambda members: min(boxes[j][1] for j in members))
    return rows


def _row_order(boxes, rtl):
    """Rows top to bottom; within a row by centre x, right to left when rtl."""
    order = []
    for members in _rows(boxes):
        order += sorted(members, key=lambda j: (boxes[j][0] + boxes[j][2]) / 2, reverse=rtl)
    return order


def page_order(boxes, panels, W, H, rtl=True):
    """Region indices in reading order: each region joins the smallest panel holding its box centre (none: one
    page-sized panel); panels and the regions inside each panel follow the row rule."""
    panels = [list(map(float, p)) for p in panels]
    page_panel = len(panels)
    members = {}
    for i, box in enumerate(boxes):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        holders = [k for k, p in enumerate(panels) if _contains(p, cx, cy)]
        key = min(holders, key=lambda k: _area(panels[k])) if holders else page_panel
        members.setdefault(key, []).append(i)
    keys = list(members)
    panel_boxes = [panels[k] if k != page_panel else [0.0, 0.0, float(W), float(H)] for k in keys]
    order = []
    for p in _row_order(panel_boxes, rtl):
        inside = members[keys[p]]
        order += [inside[j] for j in _row_order([boxes[i] for i in inside], rtl)]
    return order


def _luminance(pixels):
    return pixels.astype(np.float64) @ np.array([.299, .587, .114])


def _two_means(values):
    """Labels 0/1 from 1-D 2-means started at the extremes."""
    centres = np.array([values.min(), values.max()], dtype=np.float64)
    labels = np.zeros(len(values), int)
    for _ in range(32):
        labels = (np.abs(values - centres[1]) < np.abs(values - centres[0])).astype(int)
        updated = np.array([values[labels == k].mean() if (labels == k).any() else centres[k] for k in (0, 1)])
        if np.allclose(updated, centres):
            break
        centres = updated
    return labels, centres


def _colours(page, blocks_mask, shape, ink):
    """Lettering fill and outline colours, or None where they can't be told apart.

    Background: the shape's pixels outside the ink, else a ring around the ink. Lettering: pixels in the block masks
    more than TONE_GAP from the background. If those split into two tones, the tone touching the background more is
    the outline and the other the fill; an outline must differ from both by more than TONE_GAP and must not lie between
    them (anti-aliased edges do). One tone: it is the fill, with no outline.
    """
    H, W = blocks_mask.shape
    background = shape & ~ink if shape is not None else np.zeros_like(ink)
    if background.sum() < 16:
        background = _dilate(ink, max(1, round(.007 * min(W, H)))) & ~ink
    if not background.any():
        return None, None
    bg = _luminance(np.median(page[background], axis=0))
    lum = _luminance(page.reshape(-1, 3)).reshape(H, W)
    letters = blocks_mask & (np.abs(lum - bg) > TONE_GAP)
    if not letters.any():
        return None, None
    values = lum[letters]
    labels, centres = _two_means(values)
    pixels = page[letters]
    median = lambda k: [int(round(v)) for v in np.median(pixels[labels == k], axis=0)]
    if abs(centres[1] - centres[0]) <= TONE_GAP or not (labels == 0).any() or not (labels == 1).any():
        return median(int(np.argmax(np.bincount(labels, minlength=2)))), None
    edge = (_dilate(~letters, 1) & letters)[letters]
    touching = [edge[labels == k].mean() for k in (0, 1)]
    out = int(np.argmax(touching))
    fill = 1 - out
    lf, lo = centres[fill], centres[out]
    between = min(lf, bg) < lo < max(lf, bg)
    if abs(lo - bg) > TONE_GAP and abs(lo - lf) > TONE_GAP and not between:
        return median(fill), median(out)
    return median(fill), None


def _tilt(ink):
    """Degrees, clockwise on screen (y down), of the ink's minimum-area rectangle, in (-45, 45]."""
    import cv2
    y, x = np.nonzero(ink)
    if len(x) < 3:
        return 0.0
    points = np.column_stack((x, y)).astype(np.float32)
    angle = float(cv2.minAreaRect(points)[2])
    while angle > 45:
        angle -= 90
    while angle <= -45:
        angle += 90
    return angle


def assemble(layout: list[dict], page: np.ndarray, rtl: bool = True) -> list[Region]:
    """Group layout rows (as vbench.layout.postprocess returns them) into regions on an H x W x 3 uint8 page.

    Regions come in page reading order (see page_order); `rtl` reads panels right to left.
    """
    page = np.asarray(page)
    if page.ndim != 3 or page.shape[2] != 3 or page.dtype != np.uint8:
        raise ValueError('page must be H x W x 3 uint8')
    H, W = page.shape[:2]
    row = dict(regions=layout)

    def decoded(item):
        mask = rle.decode(item['mask_rle'])
        if mask.shape != (H, W):
            raise ValueError('layout mask differs from page dimensions')
        return mask

    bubbles = [dict(box=r['box'], rle=r['mask_rle'], mask=decoded(r), blocks=[])
               for r in layout if r['cls'] == 'bubble']
    loose, sfx = [], []
    for r in layout:
        if r['cls'] not in {'text', 'onomatopoeia'}:
            continue
        block = dict(box=[float(v) for v in r['box']], mask=decoded(r))
        if r['cls'] == 'onomatopoeia':
            sfx.append(block)
            continue
        cx, cy = (block['box'][0] + block['box'][2]) / 2, (block['box'][1] + block['box'][3]) / 2
        holders = [b for b in bubbles if _contains(b['box'], cx, cy)]
        if holders:
            min(holders, key=lambda b: _area(b['box']))['blocks'].append(block)
        else:
            loose.append(block)

    # The layout model sometimes reports a bubble's lettering twice, as text and as onomatopoeia. Sound effects stay as
    # drawn, so the duplicate would keep the bubble's own lettering from being erased under its English (owner,
    # 2026-12-09: bubble text wins). An onomatopoeia block with at least half its box inside a text block of a bubble
    # is that duplicate and is dropped; one that only clips a bubble's text stays a sound effect.
    bubble_text = [block['box'] for bubble in bubbles for block in bubble['blocks']]
    sfx = [block for block in sfx if not any(_overlap(block['box'], box) >= SFX_DUPLICATE * _area(block['box'])
                                             for box in bubble_text)]

    sfx_mask = np.zeros((H, W), bool)
    for block in sfx:
        sfx_mask |= block['mask']

    found = []
    for bubble in bubbles:
        if not bubble['blocks']:
            continue
        blocks = [bubble['blocks'][i] for i in reading_order([b['box'] for b in bubble['blocks']])]
        found.append(dict(cls='bubble', box=[float(v) for v in bubble['box']], shape=bubble['mask'],
                          shape_rle=bubble['rle'], ink=_own_ink(row, blocks, W, H, sfx_mask), blocks=blocks))

    if loose:
        letter = float(np.median([min(b['box'][2] - b['box'][0], b['box'][3] - b['box'][1]) for b in loose]))
        for group in _groups([b['box'] for b in loose], letter):
            members = [loose[i] for i in group]
            blocks = [members[i] for i in reading_order([b['box'] for b in members])]
            box = _union_box([b['box'] for b in blocks])
            shape = _rect(box, W, H)
            found.append(dict(cls='caption', box=box, shape=shape, shape_rle=rle.encode(shape),
                              ink=_own_ink(row, blocks, W, H, sfx_mask), blocks=blocks))

    for block in sfx:
        found.append(dict(cls='sfx', box=block['box'], shape=None, shape_rle=None,
                          ink=_own_ink(row, [block], W, H), blocks=[block]))

    result = []
    panels = [r['box'] for r in layout if r['cls'] == 'panel']
    for number, index in enumerate(page_order([item['box'] for item in found], panels, W, H, rtl)):
        item = found[index]
        fill = outline = None
        tilt = 0.0
        if item['cls'] != 'sfx':
            letters = np.zeros((H, W), bool)
            for block in item['blocks']:
                letters |= block['mask']
            fill, outline = _colours(page, letters, item['shape'], item['ink'])
            tilt = _tilt(item['ink'])
        result.append(Region(id=f'r{number}', cls=item['cls'], box=item['box'], shape=item['shape_rle'],
                             ink=rle.encode(item['ink']), blocks=[b['box'] for b in item['blocks']],
                             fill=fill, outline=outline, tilt=tilt))
    return result
