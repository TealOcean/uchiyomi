import json
from pathlib import Path

import numpy as np
import pytest

from vbench.sets import Crop


def page(regions):
    return dict(page="p-001.png", W=10, H=10, regions=regions)


def bubble():
    from vbench.rle import encode
    mask = np.zeros((10, 10), dtype=bool)
    mask[:, :5] = True
    return dict(cls="bubble", score=.9, box=[0, 0, 5, 10], mask_rle=encode(mask))


def test_bubbles_reads_harness_logs_and_union_area(tmp_path):
    from vbench.layout_eval import bubbles
    groups = [dict(boxes=[[0, 0, 5, 10], [0, 0, 5, 5]], outcome="boxed", source="fake one"),
              dict(boxes=[[0, 0, 10, 10]], outcome="no-room", source="fake two")]
    (tmp_path / "p-001.json").write_text(json.dumps(dict(page="p-001.png", width=10, height=10, groups=groups)))
    (tmp_path / "summary.json").write_text(json.dumps(dict(pages=1, groups=2)))
    result = bubbles([page([bubble()])], tmp_path)
    assert [r["covered"] for r in result] == [1.0, .5]
    assert [r["outcome"] for r in result] == ["boxed", "no-room"]
    assert all("source" not in r for r in result)
    assert bubbles([page([])], tmp_path)[1]["covered"] == 0
    with pytest.raises(ValueError, match="page"):
        bubbles([], tmp_path)


def test_bubbles_refuses_harness_groups_without_source_boxes(tmp_path):
    from vbench.layout_eval import bubbles
    (tmp_path / "p.json").write_text(json.dumps(dict(page="p-001.png", groups=[dict(outcome="boxed", source="fake")])))
    with pytest.raises(ValueError, match="boxes"):
        bubbles([page([])], tmp_path)


def test_captions_sfx_noise_and_empty_rows():
    from vbench.layout_eval import captions
    crops = [Crop("c0", "f-bj1", "caption", "stylized", "fake", "p-001.png", (0, 0, 4, 4), Path("fake.png")),
             Crop("n0", "f-bj1", "noise", "plain", "", "p-001.png", (5, 0, 10, 10), Path("fake.png"))]
    sfx = dict(cls="onomatopoeia", score=.9, box=[0, 0, 4, 4], mask_rle=None)
    result = captions([page([sfx, bubble()])], crops)
    assert result["c0"] == dict(found=True, as_sfx=True, in_bubble=True)
    assert result["n0"] == dict(found=False, as_sfx=False, in_bubble=False)
    assert captions([page([])], crops)["c0"] == dict(found=False, as_sfx=False, in_bubble=False)
    with pytest.raises(ValueError, match="page"):
        captions([], crops)
