"""Held-slot cues: bar colour, swap glyph, and their combination (synthetic bars only)."""
import numpy as np
import pytest

from core import held_slot as hs


def _bar_img(bright_left=True):
    """Two name bars 30 px tall: one saturated/bright green, one dull; white text in each."""
    img = np.zeros((70, 200, 3), np.uint8)
    bright, dull = (40, 220, 90), (40, 80, 50)            # BGR
    img[0:30, :] = bright if bright_left else dull
    img[40:70, :] = dull if bright_left else bright
    img[10:20, 60:140] = 255                              # white text on both
    img[50:60, 60:140] = 255
    return img


BOX_A, BOX_B = (60, 10, 140, 20), (60, 50, 140, 60)


def test_bar_score_ignores_white_text_and_ranks_bright_bar():
    img = _bar_img()
    a, b = hs.bar_score(img, BOX_A), hs.bar_score(img, BOX_B)
    assert a is not None and b is not None and a > b + 0.3


def test_bar_score_none_without_data():
    assert hs.bar_score(None, BOX_A) is None
    assert hs.bar_score(np.zeros((10, 10, 3), np.uint8), (500, 500, 600, 600)) is None
    white = np.full((30, 100, 3), 255, np.uint8)           # only text-coloured pixels
    assert hs.bar_score(white, (30, 5, 70, 20)) is None


def test_glyph_score_finds_template_left_of_name():
    cv2 = pytest.importorskip("cv2")
    img = _bar_img()
    rng = np.random.default_rng(1)
    tpl = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    img[8:16, 34:42] = tpl                                  # glyph left of slot A's name
    hit, miss = hs.glyph_score(img, BOX_A, tpl), hs.glyph_score(img, BOX_B, tpl)
    assert hit > 0.9 and miss < hit - 0.3
    assert hs.glyph_score(img, BOX_A, None) is None
    assert cv2 is not None


def test_decide_held_combinations():
    c = {"2": {"bar": 0.8, "glyph": 0.1}, "3": {"bar": 0.4, "glyph": 0.9}}
    assert hs.decide_held(c) == ("2", "bar+glyph")
    assert hs.decide_held({"2": {"bar": 0.8}, "3": {"bar": 0.4}}) == ("2", "bar")
    assert hs.decide_held({"2": {"glyph": 0.1}, "3": {"glyph": 0.9}}) == ("2", "glyph")
    # disagreement: bar says 2, glyph says 3 is held -> unknown
    assert hs.decide_held({"2": {"bar": 0.8, "glyph": 0.9}, "3": {"bar": 0.4, "glyph": 0.1}}) == (None, None)
    # too close / missing data / single slot -> unknown
    assert hs.decide_held({"2": {"bar": 0.52}, "3": {"bar": 0.5}}) == (None, None)
    assert hs.decide_held({"2": {"bar": 0.9}, "3": {}}) == (None, None)
    assert hs.decide_held({"2": {"bar": 0.9}}) == (None, None)
