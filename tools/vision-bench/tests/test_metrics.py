import pytest

from vbench.metrics import norm, exact, cer


@pytest.mark.parametrize("text,want", [("！！", ""), ("!!", ""), ("いてーよー!!", "いてーよー"),
    ("ガ チャ", "ガチャ"), ("……", ""), ("...", ""), ("ｶﾞﾁｬ", "ガチャ"),
    ("カ—ナ−", "カーナー"), (" \tあ\n", "あ")])
def test_norm(text, want):
    assert norm(text) == want


def test_exact_keeps_kana_and_long_vowel_differences():
    assert exact("エスカレータ", "エスカレーター") is False
    assert exact("か", "が") is False
    assert exact("ｶﾞ ﾁｬ!!", "ガチャ") is True


@pytest.mark.parametrize("pred,truth,want", [("エスカレータ", "エスカレーター", 1 / 7),
    ("", "", 0.0), ("あ", "", 1.0), ("", "あいう", 1.0),
    ("あえう", "あいう", 1 / 3), ("あいうえ", "あいう", 1 / 3),
    ("か", "が", 1.0)])
def test_cer(pred, truth, want):
    assert cer(pred, truth) == pytest.approx(want)
