"""Uncompressed COCO-style alternating counts, explicitly in row-major order."""

import numpy as np


def encode(mask: np.ndarray) -> dict:
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must have two dimensions")
    flat = mask.ravel(order="C")
    changes = np.flatnonzero(np.diff(flat)) + 1
    counts = np.diff(np.r_[0, changes, flat.size]).tolist()
    if flat.size and flat[0]:
        counts.insert(0, 0)
    return dict(size=list(mask.shape), counts=counts)


def decode(d: dict) -> np.ndarray:
    shape, counts = d["size"], d["counts"]
    if (len(shape) != 2 or any(type(n) is not int or n < 0 for n in shape)
            or any(type(n) is not int or n < 0 for n in counts)
            or sum(counts) != shape[0] * shape[1]):
        raise ValueError("invalid RLE size/counts")
    return np.repeat(np.arange(len(counts)) % 2, counts).astype(bool).reshape(shape)
