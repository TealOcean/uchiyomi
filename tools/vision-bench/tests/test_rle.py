import numpy as np
import pytest


def test_row_major_counts_and_roundtrip():
    from vbench import rle
    assert rle.encode(np.array([[1, 0, 0], [0, 1, 1]], dtype=bool)) == {
        "size": [2, 3], "counts": [0, 1, 3, 2]}
    mask = np.random.default_rng(42).integers(0, 2, (37, 53), dtype=np.uint8)
    np.testing.assert_array_equal(rle.decode(rle.encode(mask)), mask)


@pytest.mark.parametrize("shape", [(0, 3), (2, 0), (1, 1)])
def test_empty_and_full_masks(shape):
    from vbench import rle
    for value in (False, True):
        mask = np.full(shape, value)
        np.testing.assert_array_equal(rle.decode(rle.encode(mask)), mask)


@pytest.mark.parametrize("counts", [[1], [-1, 5], [2, 3], [1.5, 2.5]])
def test_invalid_counts_refused(counts):
    from vbench import rle
    with pytest.raises(ValueError):
        rle.decode({"size": [2, 2], "counts": counts})
