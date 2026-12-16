"""Attachment icon identity with a synthetic icon library (no game artwork; thresholds untested on live frames)."""
import json
import os

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from core import attachment_icons as ai  # noqa: E402
from core import attachment_slots as a  # noqa: E402
from core.weapon_state import WeaponStateTracker, format_attachments  # noqa: E402


def _glyph(kind: str, n: int = 64) -> np.ndarray:
    m = np.zeros((n, n), np.uint8)
    c = n // 2
    if kind == "ring":
        cv2.circle(m, (c, c), n // 3, 255, max(2, n // 8))
    elif kind == "cross":
        cv2.line(m, (c, 8), (c, n - 8), 255, max(2, n // 8))
        cv2.line(m, (8, c), (n - 8, c), 255, max(2, n // 8))
    elif kind == "bar":
        cv2.rectangle(m, (6, c - n // 8), (n - 6, c + n // 8), 255, -1)
    elif kind == "tri":
        cv2.fillPoly(m, [np.array([(c, 8), (8, n - 10), (n - 8, n - 10)])], 255)
    elif kind == "tri2":                      # nearly the same as "tri"
        cv2.fillPoly(m, [np.array([(c, 10), (9, n - 10), (n - 9, n - 10)])], 255)
    return m


ITEMS = [("Ring Scope", "Optics", "ring"), ("Cross Scope", "Optics", "cross"),
         ("Long Barrel", "Barrels_and_Lasers", "bar"), ("Spike", "HopUps", "tri"),
         ("Spike II", "HopUps", "tri2")]


@pytest.fixture()
def lib(tmp_path):
    icons = []
    for name, cat, kind in ITEMS:
        os.makedirs(tmp_path / cat, exist_ok=True)
        rel = f"{cat}/{name.replace(' ', '_')}.png"
        cv2.imwrite(str(tmp_path / rel), _glyph(kind))
        icons.append({"file": rel, "name": name, "category": cat, "variant": "standard"})
    (tmp_path / "index.json").write_text(json.dumps({"version": 1, "icons": icons}), encoding="utf-8")
    library = ai.load_library(str(tmp_path))
    assert library is not None
    return library


def _patch(kind: str, tint=(160, 60, 110), size: int = 26, noise: float = 5.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(cv2.resize(_glyph(kind), (size, size), interpolation=cv2.INTER_AREA), (0, 0), 1.0) / 255.0
    bg = np.array(tint, np.float32) * 0.8
    out = np.stack([bg[c] * (1 - g) + 235 * g for c in range(3)], axis=2)
    return np.clip(out + rng.normal(0, noise, out.shape), 0, 255).astype(np.uint8)


def test_library_loads_items_not_variants(lib):
    assert len(lib) == len(ITEMS)
    assert set(lib.categories) == {"Optics", "Barrels_and_Lasers", "HopUps"}


def test_names_the_item_and_its_category(lib):
    m = ai.match_icon(_patch("ring"), lib)
    assert m["name"] == "Ring Scope" and m["category"] == "Optics"
    m = ai.match_icon(_patch("bar", tint=(200, 120, 30)), lib)
    assert (m["name"], m["category"]) == ("Long Barrel", "Barrels_and_Lasers")


def test_a_near_tie_inside_one_category_gives_only_the_category(lib):
    m = ai.match_icon(_patch("tri", seed=3), lib)
    assert m is not None and m["category"] == "HopUps" and m["name"] is None


def test_unrelated_or_flat_patches_are_rejected(lib):
    noise = np.random.default_rng(5).integers(0, 255, (26, 26, 3), dtype=np.uint8)
    assert ai.match_icon(noise, lib) is None
    assert ai.match_icon(np.full((26, 26, 3), 90, np.uint8), lib) is None
    assert ai.match_icon(np.zeros((4, 4, 3), np.uint8), lib) is None


def test_no_library_means_no_identification(lib):
    assert ai.match_icon(_patch("ring"), None) is None
    assert ai.load_library("/nonexistent/folder") is None


def test_index_cannot_point_outside_the_folder(tmp_path):
    outside = tmp_path / "outside.png"
    cv2.imwrite(str(outside), _glyph("ring"))
    d = tmp_path / "lib"
    d.mkdir()
    (d / "index.json").write_text(json.dumps({"icons": [
        {"file": "../outside.png", "name": "X", "category": "Optics", "variant": "standard"}]}), encoding="utf-8")
    assert ai.load_library(str(d)) is None


def test_category_labels():
    assert ai.category_label("HopUps") == "Hop-up"
    assert ai.category_label("Optics") == "Optic"
    assert ai.category_label(None) is None


def _crop(kinds, w=390, h=107):
    """Dark crop; ``kinds[i]`` = glyph kind painted into a rarity-filled box, or None for an empty ghost box."""
    img = np.full((h, w, 3), 45, np.uint8)
    for (x1, y1, x2, y2), k in zip(a.box_rects(w, h), kinds):
        if k is None:
            img[y1:y2, x1:x2] = 70
        else:
            img[y1:y2, x1:x2] = cv2.resize(_patch(k, size=64, noise=3.0), (x2 - x1, y2 - y1))
    return img


def test_read_slots_names_equipped_boxes_only(lib):
    slots = a.read_slots(_crop([None, "ring", None, "bar"]), lib)
    assert slots[0]["state"] == "empty" and "name" not in slots[0]
    assert slots[1]["name"] == "Ring Scope" and slots[1]["category"] == "Optics"
    assert slots[3]["category"] == "Barrels_and_Lasers"
    assert a.format_slots(slots).startswith("Box 1 -, Optic: Ring Scope (epic)")


def test_read_slots_without_library_keeps_presence_and_rarity():
    slots = a.read_slots(_crop([None, "ring", None, None]))
    assert slots[1]["state"] == "equipped" and slots[1]["rarity"] == "epic" and "name" not in slots[1]


def test_unnamed_box_is_labelled_by_position_only_as_box_n():
    slot = {"state": "equipped", "rarity": "epic"}
    assert a.describe_slot(slot, 2) == "Box 3 (epic)"
    assert a.describe_slot({**slot, "category": "HopUps", "name": None}, 0) == "Hop-up (epic)"
    assert a.describe_slot({**slot, "category": "Optics", "name": "1x Holo"}, 1) == "Optic: 1x Holo (epic)"


def test_tracker_confirms_name_and_card_text(lib):
    t = WeaponStateTracker()
    slots = a.read_slots(_crop([None, "ring", None, None]), lib)
    t.update([], 0.0, None, None, slots)
    t.update([], 0.5, None, None, slots)
    got = t.snapshot()["attachments"][1]
    assert got == {"state": "equipped", "rarity": "epic", "category": "Optics", "name": "Ring Scope"}
    assert format_attachments(t.snapshot()["attachments"]) == "Optic: Ring Scope (epic)"


def test_tracker_keeps_old_two_field_boxes_working():
    t = WeaponStateTracker()
    plain = [None, {"state": "equipped", "rarity": "common"}, None, None]
    t.update([], 0.0, None, None, plain)
    t.update([], 0.5, None, None, plain)
    assert t.snapshot()["attachments"][1] == {"state": "equipped", "rarity": "common"}


def test_get_library_reads_the_user_folder_and_reloads_on_change(tmp_path, monkeypatch):
    monkeypatch.setenv("AXIOM_USER_DIR", str(tmp_path))
    ai._cache.update(stamp=ai._UNSET, lib=None)
    assert ai.get_library() is None                          # nothing built yet
    d = tmp_path / "attachment_icons"
    d.mkdir()
    cv2.imwrite(str(d / "a.png"), _glyph("ring"))
    (d / "index.json").write_text(json.dumps({"icons": [
        {"file": "a.png", "name": "Ring Scope", "category": "Optics", "variant": "standard"}]}), encoding="utf-8")
    first = ai.get_library()
    assert first is not None and first.names == ["Ring Scope"]
    assert ai.get_library() is first                          # cached while index.json is unchanged
    cv2.imwrite(str(d / "b.png"), _glyph("cross"))
    (d / "index.json").write_text(json.dumps({"icons": [
        {"file": "a.png", "name": "Ring Scope", "category": "Optics", "variant": "standard"},
        {"file": "b.png", "name": "Cross Scope", "category": "Optics", "variant": "standard"}]}), encoding="utf-8")
    assert len(ai.get_library()) == 2
    ai._cache.update(stamp=ai._UNSET, lib=None)
