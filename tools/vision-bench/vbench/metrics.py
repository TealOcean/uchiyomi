"""Japanese reading metrics, independent of any model runtime."""

import unicodedata

_DASHES = str.maketrans({char: "ー" for char in "-‐‑‒–—―−ｰ─━〜～"})


def norm(s: str) -> str:
    text = unicodedata.normalize("NFKC", s).translate(_DASHES)
    return "".join(char for char in text
                   if not char.isspace() and not unicodedata.category(char).startswith("P"))


def exact(pred: str, truth: str) -> bool:
    return norm(pred) == norm(truth)


def cer(pred: str, truth: str) -> float:
    pred, truth = norm(pred), norm(truth)
    denominator = len(truth)
    if not denominator:
        return 1.0 if pred else 0.0
    # Keep one DP row, with the shorter string on the horizontal axis.
    if len(pred) > len(truth):
        pred, truth = truth, pred
    previous = list(range(len(pred) + 1))
    for index, expected in enumerate(truth, 1):
        current = [index]
        for column, actual in enumerate(pred, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (actual != expected)))
        previous = current
    return previous[-1] / denominator
