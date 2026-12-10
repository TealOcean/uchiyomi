"""Region assembly on synthetic pages: no models, no files."""

import math

import numpy as np
import pytest

from vbench import rle
from vbench.inpaint import _dilate
from vhelper.regions import assemble, reading_order

W = H = 400
WIDEN = round(0.007 * min(W, H))


def page(value=255):
    return np.full((H, W, 3), value, np.uint8)


def rect_mask(x0, y0, x1, y1):
    mask = np.zeros((H, W), bool)
    mask[y0:y1, x0:x1] = True
    return mask


def row(cls, mask, box=None):
    if box is None:
        y, x = np.nonzero(mask)
        box = [float(x.min()), float(y.min()), float(x.max() + 1), float(y.max() + 1)]
    return dict(cls=cls, score=0.9, box=box, mask_rle=rle.encode(mask))


def ellipse(cx, cy, rx, ry):
    y, x = np.mgrid[:H, :W]
    return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1


def test_empty_page():
    assert assemble([], page()) == []


def test_block_in_bubble_joins_bubble():
    bubble = ellipse(150, 200, 100, 150)
    right = rect_mask(160, 120, 190, 280)
    left = rect_mask(110, 120, 140, 280)
    regions = assemble([row("text", left), row("bubble", bubble), row("text", right)], page())
    assert len(regions) == 1
    (region,) = regions
    assert region["cls"] == "bubble"
    assert region["id"] == "r0"
    assert region["blocks"] == [[160.0, 120.0, 190.0, 280.0], [110.0, 120.0, 140.0, 280.0]]
    assert np.array_equal(rle.decode(region["shape"]), bubble)


def test_smallest_bubble_wins():
    outer = ellipse(200, 200, 180, 180)
    inner = ellipse(200, 200, 60, 90)
    block = rect_mask(190, 150, 210, 250)
    regions = assemble([row("bubble", outer), row("bubble", inner), row("text", block)], page())
    assert [r["cls"] for r in regions] == ["bubble"]
    assert np.array_equal(rle.decode(regions[0]["shape"]), inner)


def test_bubble_without_text_is_skipped():
    assert assemble([row("bubble", ellipse(200, 200, 80, 80))], page()) == []


def test_caption_merges_overlapping_blocks():
    a = rect_mask(40, 40, 200, 70)
    b = rect_mask(150, 60, 300, 90)
    regions = assemble([row("text", a), row("text", b)], page())
    assert len(regions) == 1
    (region,) = regions
    assert region["cls"] == "caption"
    assert region["box"] == [40.0, 40.0, 300.0, 90.0]
    assert np.array_equal(rle.decode(region["shape"]), rect_mask(40, 40, 300, 90))
    ink = rle.decode(region["ink"])
    assert ink[a].all() and ink[b].all()


def test_caption_joins_blocks_within_a_letter_height():
    a = rect_mask(40, 40, 200, 70)   # short side 30
    b = rect_mask(40, 95, 200, 125)  # 25 px below a
    regions = assemble([row("text", a), row("text", b)], page())
    assert [r["cls"] for r in regions] == ["caption"]
    assert regions[0]["blocks"] == [[40.0, 40.0, 200.0, 70.0], [40.0, 95.0, 200.0, 125.0]]


def test_distant_blocks_are_separate_captions():
    a = rect_mask(40, 40, 200, 70)
    b = rect_mask(40, 300, 200, 330)
    regions = assemble([row("text", b), row("text", a)], page())
    assert [r["cls"] for r in regions] == ["caption", "caption"]
    assert [r["id"] for r in regions] == ["r0", "r1"]
    assert regions[0]["box"] == [40.0, 40.0, 200.0, 70.0]


def test_sfx_has_no_shape():
    mask = rect_mask(100, 100, 200, 160)
    regions = assemble([row("onomatopoeia", mask)], page())
    assert len(regions) == 1
    (region,) = regions
    assert region["cls"] == "sfx"
    assert region["shape"] is None
    assert region["fill"] is None and region["outline"] is None
    assert rle.decode(region["ink"])[mask].all()


@pytest.mark.parametrize("in_bubble", [False, True])
def test_ink_widened(in_bubble):
    block = rect_mask(150, 100, 180, 300)
    panel = [0.0, 0.0, 170.0, float(H)]  # cuts through the block's right half
    layout = [row("text", block), row("panel", rect_mask(0, 0, 170, H), box=panel)]
    if in_bubble:
        layout.append(row("bubble", ellipse(165, 200, 60, 150)))
    (region,) = [r for r in assemble(layout, page()) if r["cls"] != "sfx"]
    assert region["cls"] == ("bubble" if in_bubble else "caption")
    expected = _dilate(block, WIDEN)
    expected[:, 170:] = False
    assert WIDEN > 0
    assert np.array_equal(rle.decode(region["ink"]), expected)


def test_reading_order_vertical():
    blocks = [[100, 10, 120, 200], [200, 10, 220, 150], [150, 10, 170, 300]]
    assert reading_order(blocks) == [1, 2, 0]


def test_reading_order_horizontal():
    blocks = [[10, 100, 300, 120], [10, 10, 200, 30], [10, 50, 250, 70]]
    assert reading_order(blocks) == [1, 2, 0]


def test_reading_order_empty():
    assert reading_order([]) == []


def strokes():
    """Three vertical strokes, 5 px wide, as a lettering mask."""
    mask = np.zeros((H, W), bool)
    for x in (150, 170, 190):
        mask[120:280, x:x + 5] = True
    return mask


def close(colour, expected):
    return colour is not None and all(abs(a - b) <= 8 for a, b in zip(colour, expected))


def test_colours():
    image = page(128)
    letters = strokes()
    outline = _dilate(letters, 3) & ~letters
    image[outline] = 255
    image[letters] = 0
    block = rect_mask(140, 110, 205, 290)
    (region,) = assemble([row("text", block)], image)
    assert close(region["fill"], [0, 0, 0]), region["fill"]
    assert close(region["outline"], [255, 255, 255]), region["outline"]


def test_colours_without_outline():
    image = page(128)
    image[strokes()] = 0
    block = rect_mask(140, 110, 205, 290)
    (region,) = assemble([row("text", block)], image)
    assert close(region["fill"], [0, 0, 0]), region["fill"]
    assert region["outline"] is None


def test_colours_in_white_bubble():
    image = page(40)
    bubble = ellipse(175, 200, 90, 140)
    image[bubble] = 255
    image[strokes()] = 20
    block = rect_mask(140, 110, 205, 290)
    (region,) = assemble([row("bubble", bubble), row("text", block)], image)
    assert region["cls"] == "bubble"
    assert close(region["fill"], [20, 20, 20]), region["fill"]
    assert region["outline"] is None


def bar(angle_deg, length=200, thickness=30):
    """A bar through the page centre, turned clockwise on screen (y down) by angle_deg."""
    y, x = np.mgrid[:H, :W].astype(float)
    a = math.radians(angle_deg)
    u = (x - 200) * math.cos(a) + (y - 200) * math.sin(a)
    v = -(x - 200) * math.sin(a) + (y - 200) * math.cos(a)
    return (np.abs(u) <= length / 2) & (np.abs(v) <= thickness / 2)


@pytest.mark.parametrize("angle", [12, -12])
def test_tilt(angle):
    (region,) = assemble([row("text", bar(angle))], page())
    assert abs(region["tilt"] - angle) <= 1.5, region["tilt"]


@pytest.mark.parametrize("mask", [rect_mask(185, 100, 215, 300), rect_mask(100, 185, 300, 215)])
def test_tilt_upright(mask):
    (region,) = assemble([row("text", mask)], page())
    assert abs(region["tilt"]) <= 1.5, region["tilt"]


def test_mask_size_mismatch_refused():
    small = np.zeros((10, 10), bool)
    small[2:5, 2:5] = True
    with pytest.raises(ValueError):
        assemble([row("text", small)], page())


def test_page_must_be_rgb():
    with pytest.raises(ValueError):
        assemble([], np.zeros((H, W), np.uint8))


def test_caption_ink_excludes_sfx_and_bubble_blocks():
    caption = rect_mask(100, 100, 200, 140)
    sfx = rect_mask(190, 120, 230, 160)           # touches the caption's box
    bubble = ellipse(170, 240, 60, 90)            # box 110-230 x 150-330, excludes the caption's centre
    bubble_text = rect_mask(150, 130, 170, 300)   # centre inside the bubble, mask reaches into the caption's box
    layout = [row("text", caption), row("onomatopoeia", sfx), row("bubble", bubble), row("text", bubble_text)]
    regions = {r["cls"]: r for r in assemble(layout, page())}
    ink = rle.decode(regions["caption"]["ink"])
    assert not (ink & sfx).any()
    assert not ink[150:, :].any()                 # the bubble's block below the caption is not taken in
    assert np.array_equal(ink, _dilate(caption, WIDEN) & ~sfx)
    assert not (rle.decode(regions["bubble"]["ink"]) & sfx).any()


def test_sfx_ink_is_its_own_block_widened():
    sfx = rect_mask(100, 100, 200, 160)
    text = rect_mask(150, 150, 300, 180)          # overlaps the sound effect's box
    panel = [0.0, 0.0, 180.0, float(H)]
    layout = [row("onomatopoeia", sfx), row("text", text), row("panel", rect_mask(0, 0, 180, H), box=panel)]
    (region,) = [r for r in assemble(layout, page()) if r["cls"] == "sfx"]
    expected = _dilate(sfx, WIDEN)
    expected[:, 180:] = False
    assert np.array_equal(rle.decode(region["ink"]), expected)


GRID = {"tl": [0, 0, 200, 200], "tr": [200, 0, 400, 200], "bl": [0, 200, 200, 400], "br": [200, 200, 400, 400]}


def grid_layout():
    layout = []
    for name, (x0, y0, x1, y1) in GRID.items():
        layout.append(row("panel", rect_mask(x0, y0, x1, y1), box=[float(x0), float(y0), float(x1), float(y1)]))
        layout.append(row("text", rect_mask(x0 + 80, y0 + 40, x0 + 110, y0 + 160)))
    return layout


def corner(region):
    x = "l" if region["box"][0] < 200 else "r"
    y = "t" if region["box"][1] < 200 else "b"
    return y + x


@pytest.mark.parametrize("rtl,expected", [(True, ["tr", "tl", "br", "bl"]), (False, ["tl", "tr", "bl", "br"])])
def test_region_order_follows_panels(rtl, expected):
    regions = assemble(grid_layout(), page(), rtl=rtl)
    assert [corner(r) for r in regions] == expected
    assert [r["id"] for r in regions] == ["r0", "r1", "r2", "r3"]


def test_region_order_rtl_is_default():
    assert [corner(r) for r in assemble(grid_layout(), page())] == ["tr", "tl", "br", "bl"]


def test_tall_top_left_region_before_short_bottom_right():
    tall = rect_mask(20, 10, 60, 250)
    short = rect_mask(300, 300, 380, 330)
    regions = assemble([row("text", short), row("text", tall)], page())
    assert [r["box"] for r in regions] == [[20.0, 10.0, 60.0, 250.0], [300.0, 300.0, 380.0, 330.0]]


def test_bubble_text_also_reported_as_sfx_is_erased():
    # Live, 2026-12-09: the layout model reported a bubble's column as text and as onomatopoeia, the sound effect's
    # mask was taken out of the bubble's ink, and the Japanese stayed under the English.
    bubble = ellipse(200, 200, 100, 150)
    column = rect_mask(185, 110, 215, 290)
    duplicate = rect_mask(184, 112, 214, 288)
    regions = assemble([row("bubble", bubble), row("text", column), row("onomatopoeia", duplicate)], page())
    assert [r["cls"] for r in regions] == ["bubble"]
    ink = rle.decode(regions[0]["ink"])
    assert ink[column].all()


def test_sfx_mostly_inside_bubble_text_is_a_duplicate():
    bubble = ellipse(200, 200, 100, 150)
    column = rect_mask(185, 110, 215, 290)
    partial = rect_mask(185, 200, 215, 330)        # 90 of its 130 rows lie in the column: 69%
    regions = assemble([row("bubble", bubble), row("text", column), row("onomatopoeia", partial)], page())
    assert [r["cls"] for r in regions] == ["bubble"]
    assert rle.decode(regions[0]["ink"])[column].all()


def test_sfx_clipping_a_bubble_text_stays_drawn():
    bubble = ellipse(200, 200, 100, 150)
    column = rect_mask(185, 110, 215, 290)
    real = rect_mask(200, 270, 300, 330)            # shares 15 x 20 of its 100 x 60 box with the column: 5%
    regions = assemble([row("bubble", bubble), row("text", column), row("onomatopoeia", real)], page())
    assert sorted(r["cls"] for r in regions) == ["bubble", "sfx"]
    bubble_region = next(r for r in regions if r["cls"] == "bubble")
    assert not (rle.decode(bubble_region["ink"]) & real).any()


def test_sfx_outside_bubbles_is_not_a_duplicate_of_a_caption():
    caption = rect_mask(100, 100, 200, 140)
    sfx = rect_mask(110, 105, 190, 135)             # wholly inside the caption's box
    regions = assemble([row("text", caption), row("onomatopoeia", sfx)], page())
    assert sorted(r["cls"] for r in regions) == ["caption", "sfx"]
