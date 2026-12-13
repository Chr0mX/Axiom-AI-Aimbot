"""core.weapon_state: OCR1 text -> confirmed weapon state (pure Python)."""

from core import weapon_state as ws
from core.weapon_state import (
    WeaponStateTracker,
    classify_token,
    match_weapon,
    parse_ocr_lines,
    read_line,
    status_from_state,
)


class TestParse:
    def test_pairs_and_single_token_lines(self):
        lines = ["Weapon 1: 2 , ALTERNATOR", "Weapon 2: R-301"]
        assert parse_ocr_lines(lines) == [["2", "ALTERNATOR"], ["R-301"]]

    def test_empty_and_garbage_input(self):
        assert parse_ocr_lines(None) == []
        assert parse_ocr_lines([]) == []
        assert parse_ocr_lines(["", "Weapon 1:"]) == []


class TestMatch:
    def test_exact_and_prefix(self):
        assert match_weapon("R-301") == "R-301 Carbine"
        assert match_weapon("ALTERNATOR") == "Alternator SMG"
        assert match_weapon("P2020") == "P2020"

    def test_ambiguous_or_short_text_is_none(self):
        assert match_weapon("Moz") is None          # < 4 chars
        assert match_weapon("Hem") is None
        assert match_weapon("") is None
        assert match_weapon("zzzzzz") is None

    def test_numbers_and_unknowns_are_not_classified(self):
        assert classify_token("2") is None
        assert classify_token("hello world") is None

    def test_optic_is_classified(self):
        assert classify_token("2x HCOG Bruiser") == ("optic", "2x HCOG Bruiser")

    def test_read_line_ignores_token_order(self):
        assert read_line(["ALTERNATOR", "2"])[:2] == ("2", "Alternator SMG")
        assert read_line(["2", "ALTERNATOR"])[:2] == ("2", "Alternator SMG")


LINES_A = ["Weapon 1: 2 , ALTERNATOR"]
LINES_B = ["Weapon 1: 2 , WINGMAN"]


class TestTracker:
    def test_needs_confirm_readings(self):
        t = WeaponStateTracker()
        assert t.update(LINES_A, 0.0) is False
        assert t.snapshot()["weapons"] == {}
        assert t.update(LINES_A, 0.5) is True
        assert t.snapshot()["weapons"] == {"2": "Alternator SMG"}
        assert t.snapshot()["active"] == "Alternator SMG"

    def test_single_misread_does_not_switch(self):
        t = WeaponStateTracker()
        t.update(LINES_A, 0.0), t.update(LINES_A, 0.5)
        assert t.update(LINES_B, 1.0) is False
        assert t.snapshot()["weapons"] == {"2": "Alternator SMG"}
        t.update(LINES_A, 1.5)
        assert t.update(LINES_B, 2.0) is False        # pending count restarted by the good read

    def test_switch_replaces_old_weapon(self):
        t = WeaponStateTracker()
        t.update(LINES_A, 0.0), t.update(LINES_A, 0.5)
        t.update(LINES_B, 1.0)
        assert t.update(LINES_B, 1.5) is True
        assert t.snapshot()["weapons"] == {"2": "Wingman"}   # no stale Alternator

    def test_unreadable_keeps_state_then_clears(self):
        t = WeaponStateTracker()
        t.update(LINES_A, 0.0), t.update(LINES_A, 0.5)
        t.update([], 1.0)                                     # empty OCR: no invention, no clear yet
        assert t.snapshot()["weapons"] == {"2": "Alternator SMG"}
        t.tick(5.0)
        assert t.snapshot()["weapons"] == {}

    def test_unchanged_input_does_not_expire(self):
        t = WeaponStateTracker()
        t.update(LINES_A, 0.0), t.update(LINES_A, 0.5)
        for i in range(1, 40):                                # same crop for 20 s: still the same weapon
            t.tick(0.5 + i * 0.5, unchanged=True)
        assert t.snapshot()["weapons"] == {"2": "Alternator SMG"}

    def test_two_slots_have_no_active_weapon(self):
        t = WeaponStateTracker()
        both = ["Weapon 1: 2 , ALTERNATOR", "Weapon 2: 3 , WINGMAN"]
        t.update(both, 0.0), t.update(both, 0.5)
        snap = t.snapshot()
        assert snap["weapons"] == {"2": "Alternator SMG", "3": "Wingman"}
        assert snap["active"] is None                          # text alone cannot say which is in hand

    def test_reset_and_version(self):
        t = WeaponStateTracker()
        t.update(LINES_A, 0.0), t.update(LINES_A, 0.5)
        v = t.snapshot()["version"]
        t.reset()
        assert t.snapshot()["weapons"] == {}
        assert t.snapshot()["version"] == v + 1

    def test_module_constants_sane(self):
        assert ws.CONFIRM_READINGS >= 1 and ws.CLEAR_AFTER_S > 0


class TestHeldWeapon:
    TWO = ["Weapon 1: 2 , ALTERNATOR", "Weapon 2: 3 , WINGMAN"]

    def _t(self, hls_seq):
        t = WeaponStateTracker()
        for i, hls in enumerate(hls_seq):
            t.update(self.TWO, i * 0.5, hls)
        return t.snapshot()

    def test_highlighted_slot_is_held(self):
        snap = self._t([[0.9, 0.4]] * 3)
        assert snap["held_slot"] == "2" and snap["held_by"] == "highlight"
        assert snap["active"] == "Alternator SMG"

    def test_other_slot_highlighted(self):
        snap = self._t([[0.4, 0.9]] * 3)
        assert snap["active"] == "Wingman"

    def test_close_highlights_stay_unknown(self):
        snap = self._t([[0.62, 0.60]] * 3)
        assert snap["held_slot"] is None and snap["active"] is None

    def test_no_highlight_data_stays_unknown_with_two_weapons(self):
        assert self._t([None] * 3)["active"] is None

    def test_single_readable_weapon_is_held_by_single(self):
        t = WeaponStateTracker()
        t.update(["Weapon 1: 2 , ALTERNATOR"], 0.0), t.update(["Weapon 1: 2 , ALTERNATOR"], 0.5)
        snap = t.snapshot()
        assert (snap["held_slot"], snap["held_by"]) == ("2", "single")

    def test_status_uses_held_weapon(self):
        assert status_from_state(self._t([[0.9, 0.4]] * 3))["weapon"]["value"] == "Alternator SMG"


def test_format_smart_detected():
    from core.weapon_state import format_smart_detected as f
    assert f(None) == "—"
    assert f({"active": "Wingman", "optic": "1x Holo", "weapons": {"2": "Wingman"}}) == "Weapon: Wingman   Optic: 1x Holo"
    assert f({"active": None, "weapons": {"2": "A", "3": "B"}}) == "\u2014"      # never lists two weapons
    assert f({"active": None, "display": "A", "weapons": {"2": "A", "3": "B"}}) == "Weapon: A"


class TestCueDecision:
    TWO = ["Weapon 1: 2 , ALTERNATOR", "Weapon 2: 3 , WINGMAN"]

    def _snap(self, cues, n=3):
        t = WeaponStateTracker()
        for i in range(n):
            t.update(self.TWO, i * 0.5, cues)
        return t.snapshot()

    def test_bar_and_glyph_pick_held(self):
        snap = self._snap([{"bar": 0.8, "glyph": 0.1}, {"bar": 0.4, "glyph": 0.9}])
        assert (snap["held_slot"], snap["held_by"], snap["active"]) == ("2", "bar+glyph", "Alternator SMG")

    def test_disagreeing_cues_stay_unknown_even_with_text_brightness(self):
        snap = self._snap([{"bar": 0.8, "glyph": 0.9, "text": 0.9}, {"bar": 0.4, "glyph": 0.1, "text": 0.2}])
        assert snap["held_slot"] is None and snap["active"] is None

    def test_text_only_floats_still_work(self):
        assert self._snap([0.9, 0.4])["held_by"] == "highlight"


class TestRowMode:
    """Positional name row: names are separate slots, the held one comes from panel colour."""

    @staticmethod
    def _row(left, right, lc, rc, digits=False):
        return [{"text": left, "slot": "2" if digits else "#1", "x": 100.0, "cues": {"colour": lc}},
                {"text": right, "slot": "3" if digits else "#2", "x": 300.0, "cues": {"colour": rc}}]

    def _snap(self, row, n=3, lines=None):
        t = WeaponStateTracker()
        for i in range(n):
            t.update(lines or [], i * 0.5, None, row)
        return t.snapshot()

    def test_left_weapon_held_by_colour(self):
        snap = self._snap(self._row("KRABER", "R-301", 0.9, 0.1))
        assert (snap["active"], snap["held_by"]) == ("Kraber", "colour")

    def test_right_weapon_held_by_colour(self):
        snap = self._snap(self._row("KRABER", "R-301", 0.1, 0.9))
        assert (snap["active"], snap["display"]) == ("R-301 Carbine", "R-301 Carbine")

    def test_pc_slot_digits_are_the_slot_keys(self):
        snap = self._snap(self._row("PROWLER", "HAVOC", 0.1, 0.9, digits=True))
        assert set(snap["weapons"]) == {"2", "3"} and snap["held_slot"] == "3"

    def test_unknown_shows_one_guess_but_not_active(self):
        snap = self._snap(self._row("PROWLER", "NEMESIS", None, None))
        assert snap["active"] is None and snap["held_by"] == "guess"
        assert snap["display"] == "Nemesis Burst AR"           # right-hand name, exactly one weapon

    def test_guess_prefers_last_identified_weapon(self):
        t = WeaponStateTracker()
        for i in range(3):
            t.update([], i * 0.5, None, self._row("KRABER", "R-301", 0.9, 0.1))
        for i in range(3, 6):
            t.update([], i * 0.5, None, self._row("KRABER", "R-301", None, None))
        assert t.snapshot()["display"] == "Kraber" and t.snapshot()["active"] is None

    def test_guess_leans_to_the_brighter_bar_over_a_stale_last_held(self):
        # R-99 | R-301, same amber hue (no colour verdict): the held bar is the brighter one
        t = WeaponStateTracker()
        for i in range(3):
            t.update([], i * 0.5, None, self._row("KRABER", "R-99", 0.9, 0.1))     # earlier: Kraber held
        def bars(a, b):
            return [{"text": "R-99", "slot": "#1", "x": 100.0, "cues": {"bar": a}},
                    {"text": "R-301", "slot": "#2", "x": 300.0, "cues": {"bar": b}}]
        t2 = WeaponStateTracker()
        for i in range(3):
            t2.update([], i * 0.5, None, bars(0.10, 0.16))
        snap = t2.snapshot()
        assert snap["display"] == "R-301 Carbine" and snap["held_by"] == "guess" and snap["active"] is None

    def test_guess_without_cues_still_prefers_last_held(self):
        t = WeaponStateTracker()
        for i in range(3):
            t.update([], i * 0.5, None, self._row("KRABER", "R-301", 0.9, 0.1))
        for i in range(3, 6):
            t.update([], i * 0.5, None, self._row("KRABER", "R-301", None, None))
        assert t.snapshot()["display"] == "Kraber"

    def test_lone_name_is_a_guess_and_hidden_when_colour_says_holstered(self):
        one = [{"text": "PROWLER", "slot": "#1", "x": 100.0, "cues": {}}]
        snap = self._snap(one)
        assert snap["display"] == "Prowler Burst PDW" and snap["active"] is None
        held_elsewhere = [{"text": "PROWLER", "slot": "#1", "x": 100.0, "cues": {"colour": 0.05}}]
        assert self._snap(held_elsewhere)["display"] is None

    def test_two_names_are_never_glued_into_one_line(self):
        snap = self._snap(self._row("PROWLER", "NEMESIS", 0.1, 0.9), lines=["Weapon 1: PROWLER , NEMESIS"])
        assert len(snap["weapons"]) == 2
