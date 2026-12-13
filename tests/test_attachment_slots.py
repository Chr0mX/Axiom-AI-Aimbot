"""Attachment boxes of the held weapon (pure numpy, synthetic crops; thresholds untested on live frames)."""
import numpy as np

from core import attachment_slots as a
from core.weapon_state import WeaponStateTracker, format_smart_detected


def _crop(fills, w=390, h=107):
    """A dark crop with the four boxes painted; fills = per box None (empty ghost), BGR colour or 'white'."""
    img = np.full((h, w, 3), 45, np.uint8)
    for (x1, y1, x2, y2), f in zip(a.box_rects(w, h), fills):
        if f is None:
            img[y1:y2, x1:x2] = 70
        elif f == "white":
            img[y1:y2, x1:x2] = 70
            img[y1:y1 + 2, x1:x2] = 235          # lit outline only
            img[y2 - 2:y2, x1:x2] = 235
        else:
            img[y1:y2, x1:x2] = f
    return img


PURPLE = (200, 60, 120)      # BGR: epic
BLUE = (220, 140, 40)
GOLD = (40, 180, 230)


def test_empty_boxes():
    assert a.format_slots(a.read_slots(_crop([None] * 4))) == "Box 1 -, Box 2 -, Box 3 -, Box 4 -"


def test_rarity_colours():
    slots = a.read_slots(_crop([BLUE, PURPLE, GOLD, None]))
    assert [s["rarity"] for s in slots] == ["rare", "epic", "legendary", None]
    assert slots[3]["state"] == "empty"


def test_lit_white_box_is_common():
    slots = a.read_slots(_crop([None, None, None, "white"]))
    assert slots[3] == {"state": "equipped", "rarity": "common"}


def test_unusable_image_is_none():
    assert a.read_slots(None) is None
    assert a.read_slots(np.zeros((10, 10, 3), np.uint8)) is None
    assert a.format_slots(None) == ""


def test_format_lists_only_equipped_on_the_card():
    snap = {"display": "Havoc Rifle", "optic": None,
            "attachments": [{"state": "empty", "rarity": None}, {"state": "equipped", "rarity": "epic"},
                            {"state": "empty", "rarity": None}, {"state": "equipped", "rarity": "common"}]}
    assert format_smart_detected(snap) == "Weapon: Havoc Rifle\nAttachments: Box 2 (epic), Box 4 (common)"
    snap["attachments"] = [{"state": "empty", "rarity": None}] * 4
    assert format_smart_detected(snap) == "Weapon: Havoc Rifle"


def test_tracker_confirms_attachments_over_two_readings():
    t = WeaponStateTracker()
    purple = a.read_slots(_crop([None, PURPLE, None, None]))
    t.update([], 0.0, None, None, purple)
    assert t.snapshot()["attachments"] is None            # one reading is not enough
    t.update([], 0.5, None, None, purple)
    snap = t.snapshot()
    assert snap["attachments"][1] == {"state": "equipped", "rarity": "epic"}
    assert snap["attachments"][0] == {"state": "empty", "rarity": None} or snap["attachments"][0] is None


def test_tracker_clears_attachments_when_not_read():
    t = WeaponStateTracker()
    purple = a.read_slots(_crop([None, PURPLE, None, None]))
    for i in range(3):
        t.update([], i * 0.5, None, None, purple)
    assert t.snapshot()["attachments"] is not None
    t.update([], 20.0, None, None, None)                   # box reading missing for longer than clear_after_s
    t.tick(30.0)
    assert t.snapshot()["attachments"] is None
