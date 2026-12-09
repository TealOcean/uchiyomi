import builtins
from dataclasses import replace
import importlib
import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from vbench import rle, sets


def region(cls, mask, box=None):
    return dict(cls=cls, box=box or [0, 0, mask.shape[1], mask.shape[0]],
                mask_rle=rle.encode(mask), score=1.)


@pytest.mark.parametrize('texture,expected', [('flat', 'flat'), ('ramp', 'gradient'), ('noise', 'lama')])
def test_tiers(texture, expected):
    from vbench.inpaint import tier
    y, x = np.indices((100, 100))
    image = np.full((100, 100, 3), 100, dtype=np.uint8)
    if texture == 'ramp':
        image[:] = (2 * x)[..., None]
    if texture == 'noise':
        image = np.random.default_rng(7).integers(0, 256, image.shape, dtype=np.uint8)
    mask = np.zeros((100, 100), bool)
    mask[35:65, 35:65] = True
    image[mask] = 0  # lettering inside the mask must not affect ring statistics
    assert tier(image, mask) == expected


def test_caption_mask_unions_text_classes_and_square_dilates_ten_pixels():
    from vbench.inpaint import caption_mask
    a = np.zeros((2000, 1414), bool)
    a[100, 100] = True
    b = np.zeros_like(a)
    b[110, 110] = True
    ignored = np.ones_like(a)
    row = dict(regions=[region('text', a), region('onomatopoeia', b),
                         region('bubble', ignored), region('panel', ignored)])
    actual = caption_mask(row, (99, 99, 111, 111), 1414, 2000)
    expected = np.zeros_like(a)
    expected[90:111, 90:111] = True
    expected[100:121, 100:121] = True
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(caption_mask(dict(regions=[region('text', a)]),
                                             (99, 99, 101, 101), 1414, 2000)[90:111, 90:111], True)
    assert not caption_mask(row, (900, 900, 910, 910), 1414, 2000).any()


def test_smallest_panel_clips_mask_after_dilation():
    from vbench.inpaint import caption_mask
    mask = np.zeros((200, 200), bool)
    mask[40:60, 40:60] = True
    row = dict(regions=[region('text', mask), region('panel', mask, [0, 0, 200, 200]),
                         region('panel', mask, [40, 40, 60, 60])])
    actual = caption_mask(row, (40, 40, 60, 60), 200, 200)
    np.testing.assert_array_equal(actual, mask)


@pytest.fixture
def scene(tmp_path, monkeypatch):
    from vbench import read
    monkeypatch.setenv('VISION_BENCH_ROOT', str(tmp_path))
    monkeypatch.setattr(sets, 'REPO_ROOT', tmp_path / 'checkout')
    monkeypatch.setattr(read, 'footprint', lambda pid, *, peak: 3 * 2**30)
    pages, renders = tmp_path / 'pages', tmp_path / 'renders'
    pages.mkdir()
    renders.mkdir()
    image = np.full((800, 800, 3), 100, np.uint8)
    image[390:410, 390:410] = 0
    Image.fromarray(image).save(pages / 'p.png')
    Image.new('RGB', (800, 800), (20, 30, 40)).save(renders / 'p.en.jpg')
    mask = np.zeros((800, 800), bool)
    mask[390:410, 390:410] = True
    row = dict(page='p.png', W=800, H=800, regions=[region('text', mask),
               region('panel', mask, [100, 200, 700, 650])])
    crop = sets.Crop('c1', 'f-bj1', 'caption', 'stylized', '', 'p.png',
                     (390, 390, 410, 410), tmp_path / 'unused.png')
    return crop, row, pages, renders, tmp_path / 'out', image


def output_rows(out):
    return [json.loads(line) for line in (out / 'inpaint.jsonl').read_text().splitlines()]


def test_run_flat_window_sheets_and_unchanged_unmasked_pixels(scene):
    from vbench.inpaint import caption_mask, run
    crop, row, pages, renders, out, image = scene
    run([crop], [row], pages, renders, out)
    result, summary = output_rows(out)
    assert result['id'] == 'c1' and result['tier'] == 'flat' and result['error'] is None
    assert result['mask_px'] == 32**2 and result['ms'] >= 0
    # Mask bounds [384,384,416,416] plus 256, clipped to the smallest panel.
    assert result['window_px'] == [544, 450]
    assert summary == {'peak_gb': 3.}
    window = np.s_[200:650, 128:672]
    with Image.open(out / 'clean/c1.png') as im:
        clean = np.array(im)
    with Image.open(out / 'sheets/c1.png') as im:
        sheet = np.array(im)
    assert sheet.shape == (450, 3 * 544, 3)
    np.testing.assert_array_equal(sheet[:, :544], image[window])
    with Image.open(renders / 'p.en.jpg') as im:
        np.testing.assert_array_equal(sheet[:, 544:1088], np.array(im)[window])
    np.testing.assert_array_equal(sheet[:, 1088:], clean)
    np.testing.assert_array_equal(clean, 100)
    mask = caption_mask(row, crop.box, 800, 800)[window]
    np.testing.assert_array_equal(clean[~mask], image[window][~mask])


def test_empty_mask_and_missing_box_keep_none_rows_without_loading(scene, monkeypatch):
    from vbench import inpaint, lama
    crop, row, pages, renders, out, _ = scene
    monkeypatch.setattr(lama, 'load', lambda: pytest.fail('no model should load'))
    crops = [replace(crop, id='empty', box=(1, 1, 3, 3)),
             replace(crop, id='no-box', page=None, box=None)]
    inpaint.run(crops, [row], pages, renders, out)
    a, b, summary = output_rows(out)
    assert [a['tier'], b['tier']] == ['none', 'none']
    assert all(r['mask_px'] == 0 and r['error'] is None for r in [a, b])
    assert summary == {'peak_gb': 3.}


def test_run_failed_crop_keeps_error_type_and_continues(scene):
    from vbench.inpaint import run
    crop, row, pages, renders, out, _ = scene
    run([replace(crop, id='bad', page='missing.png'), crop], [row], pages, renders, out)
    bad, good, _ = output_rows(out)
    assert bad['id'] == 'bad' and bad['error'] == 'FileNotFoundError'
    assert good['id'] == 'c1' and good['tier'] == 'flat'
    assert 'missing.png' not in (out / 'inpaint.jsonl').read_text()


@pytest.mark.parametrize('selected', ['gradient', 'lama'])
def test_run_other_tiers_keep_only_masked_pixels(scene, monkeypatch, selected):
    from vbench import inpaint, lama
    crop, row, pages, renders, out, image = scene
    monkeypatch.setattr(inpaint, 'tier', lambda *args: selected)
    calls = []
    def clean(img, mask, *args):
        calls.append((img.copy(), mask.copy(), args))
        return np.full_like(img, 220)
    if selected == 'gradient':
        monkeypatch.setitem(sys.modules, 'cv2', SimpleNamespace(inpaint=clean, INPAINT_TELEA=99))
    else:
        monkeypatch.setattr(lama, 'load', lambda: clean)
    inpaint.run([crop], [row], pages, renders, out)
    assert len(calls) == 1
    if selected == 'gradient':
        assert calls[0][2] == (3, 99)
        assert calls[0][1].dtype == np.uint8 and calls[0][1].max() == 255
    with Image.open(out / 'clean/c1.png') as im:
        cleaned = np.array(im)
    mask = inpaint.caption_mask(row, crop.box, 800, 800)[200:650, 128:672]
    np.testing.assert_array_equal(cleaned[mask], 220)
    np.testing.assert_array_equal(cleaned[~mask], image[200:650, 128:672][~mask])


def test_limit_and_cli_kind_filter(scene, monkeypatch):
    from vbench import inpaint
    crop, row, pages, renders, out, _ = scene
    inpaint.run([crop, replace(crop, id='c2')], [row], pages, renders, out, limit=1)
    assert len(output_rows(out)) == 2
    layout = out.parent / 'layout.jsonl'
    layout.write_text(json.dumps(row) + '\n')
    monkeypatch.setattr(sets, 'load', lambda path: [crop, replace(crop, kind='speech')])
    captured = []
    monkeypatch.setattr(inpaint, 'run', lambda *args, **kwargs: captured.append((args, kwargs)))
    monkeypatch.setattr(sys, 'argv', ['inpaint', 'set-dir', str(layout), str(pages), str(renders),
                                    str(out), '--limit', '1', '--kinds', 'caption,sign'])
    inpaint.main()
    assert captured[0][0][0] == [crop]
    assert captured[0][1] == {'limit': 1}


def test_private_output_and_unsafe_crop_ids_are_refused(scene):
    from vbench.inpaint import run
    crop, row, pages, renders, out, _ = scene
    with pytest.raises(ValueError):
        run([crop], [row], pages, renders, out.parent / 'checkout/results')
    with pytest.raises(ValueError):
        run([replace(crop, id='../escape')], [row], pages, renders, out)


def test_imports_are_runtime_lazy(monkeypatch):
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split('.')[0] in {'torch', 'safetensors', 'cv2'}:
            pytest.fail(f'base import attempted {name}')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    for name in ['vbench.lama', 'vbench.inpaint']:
        importlib.reload(importlib.import_module(name))
