"""OCR1 weapon state -> aim-lead weapon context (user/weapon_profiles.json)."""
from core.weapon_context import ContextTracker, ProfileBook, book_from_dict
from core.weapon_state import status_from_state


def _book():
    return book_from_dict({
        "weapons": {"R-301 Carbine": {"recoil": {"pattern": [[0, 4], [1, 5]], "interval_ms": 50}}},
        "optics": {"2x HCOG Bruiser": 2},
    })


def test_empty_state_is_nothing_detected():
    assert status_from_state(None) == {}
    assert status_from_state({"weapons": {}, "active": None, "optic": None}) == {}


def test_state_shape_matches_hud_status_keys():
    st = status_from_state({"active": "R-301 Carbine", "optic": "2x HCOG Bruiser"})
    assert st["weapon"]["value"] == "R-301 Carbine"
    assert st["optic"]["value"] == "2x HCOG Bruiser"


def test_ocr_state_resolves_profile_after_confirmation():
    tr = ContextTracker(_book(), confirm=2)
    st = status_from_state({"active": "R-301 Carbine", "optic": "2x HCOG Bruiser"})
    assert tr.update(st) is None            # first reading: not confirmed yet
    ctx = tr.update(st)
    assert ctx is not None and ctx.weapon == "R-301 Carbine"
    assert ctx.recoil is not None and len(ctx.recoil.steps) == 2


def test_two_slots_means_no_weapon_has_no_pattern():
    tr = ContextTracker(_book(), confirm=1)
    # two readable slots -> weapon_state.active is None -> weapon omitted
    assert tr.update(status_from_state({"weapons": {"1": "a", "2": "b"}, "active": None, "optic": None})) is None


def test_profilebook_default_import():
    assert ProfileBook() is not None
