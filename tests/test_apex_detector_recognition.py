"""apex_detector: catalogue, OCR matching, templates, slots, fusion and the per-frame analyzer."""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from apex_detector.analyzer import Analyzer  # noqa: E402
from apex_detector.config import DetectorConfig  # noqa: E402
from apex_detector.fusion import OpticState, fuse_optic, fuse_weapon  # noqa: E402
from apex_detector.hud import HudProfile  # noqa: E402
from apex_detector.recognition.catalog import Catalog, default_catalog, load_catalog  # noqa: E402
from apex_detector.recognition.ocr import (  # noqa: E402
    OcrLine, TextMatch, match_optic, match_weapon, parse_paddle_result,
)
from apex_detector.recognition.slots import detect_slot  # noqa: E402
from apex_detector.recognition.templates import NONE_LABEL, TemplateLibrary, TemplateMatch  # noqa: E402

CFG = DetectorConfig().validate()


def texture(seed, size=(40, 60)):
    """A deterministic, distinctive 'icon': blurred noise (different seeds are uncorrelated)."""
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 255, size, dtype=np.uint8)
    return cv2.GaussianBlur(g, (0, 0), 1.5)


# ── catalogue ───────────────────────────────────────────────────────────────

class TestCatalog:
    def test_default_contents(self):
        c = default_catalog()
        assert "R-301 Carbine" in c.weapon_names() and "Mozambique Akimbo" in c.weapon_names()
        assert "3x HCOG Ranger" in c.optic_names()
        assert c.zoom_of("4x-10x Digital Sniper Threat") == 10.0

    def test_short_names_resolve_to_long(self):
        c = default_catalog()
        assert c.canonical_weapon("R301") == "R-301 Carbine"
        assert c.canonical_weapon("flatline") == "VK-47 Flatline"
        assert c.canonical_weapon("Hemlock") == "Hemlok Burst AR"
        assert c.canonical_weapon("nonsense") is None

    def test_aliases_are_unambiguous(self):
        seen = {}
        for w in default_catalog().weapons:
            for n in w.all_names():
                key = "".join(ch for ch in n.lower() if ch.isalnum())
                assert seen.setdefault(key, w.name) == w.name, n

    def test_user_catalogue_round_trip(self, tmp_path):
        p = tmp_path / "cat.json"
        p.write_text(json.dumps({"weapons": [{"name": "Newgun", "aliases": ["NG"]}, "Oldgun"],
                                 "optics": [{"name": "5x Scope", "zoom": 5}, {"name": "9x Scope"}]}))
        c = load_catalog(str(p))
        assert c.weapon_names() == ["Newgun", "Oldgun"] and c.canonical_weapon("ng") == "Newgun"
        assert c.zoom_of("5x Scope") == 5.0 and c.zoom_of("9x Scope") == 9.0
        assert Catalog.from_dict(c.to_dict()).weapon_names() == c.weapon_names()

    def test_empty_user_catalogue_rejected(self, tmp_path):
        p = tmp_path / "cat.json"
        p.write_text(json.dumps({"weapons": []}))
        with pytest.raises(ValueError):
            Catalog.load(str(p))
        assert len(load_catalog(str(tmp_path / "missing.json")).weapons) > 20


# ── OCR matching ─────────────────────────────────────────────────────────────

class TestOcr:
    def test_parse_paddle_3x_dict(self):
        res = [{"rec_texts": ["2", "ALTERNATOR"], "rec_scores": [0.9, 0.97]}]
        lines = parse_paddle_result(res)
        assert [(l.text, round(l.score, 2)) for l in lines] == [("2", 0.9), ("ALTERNATOR", 0.97)]

    def test_parse_paddle_2x_nested_list(self):
        res = [[[[[0, 0], [1, 0], [1, 1], [0, 1]], ("R-99", 0.88)]]]
        assert [(l.text, l.score) for l in parse_paddle_result(res)] == [("R-99", 0.88)]

    def test_parse_handles_empty(self):
        assert parse_paddle_result(None) == [] and parse_paddle_result([None]) == []

    @pytest.mark.parametrize("text,expected", [
        ("R-301 CARBINE", "R-301 Carbine"), ("R301", "R-301 Carbine"), ("2 ALTERNATOR", "Alternator SMG"),
        ("FLATLINE", "VK-47 Flatline"), ("HEMLOK", "Hemlok Burst AR"), ("L-STAR", "L-STAR EMG"),
        ("PEACEKEEPER", "Peacekeeper"), ("Mozambique Akimbo", "Mozambique Akimbo"), ("MOZAMBIQUE", "Mozambique"),
        ("R-99", "R-99 SMG"), ("30-30 REPEATER", "30-30 Repeater"),
    ])
    def test_match_weapon(self, text, expected):
        m = match_weapon([OcrLine(text, 0.95)], default_catalog(), 0.72)
        assert m is not None and m.name == expected

    def test_one_character_error_still_matches(self):
        m = match_weapon([OcrLine("PEACEKEEPFR", 0.9)], default_catalog(), 0.72)
        assert m is not None and m.name == "Peacekeeper"

    def test_garbage_and_ambiguity_rejected(self):
        c = default_catalog()
        assert match_weapon([OcrLine("QXZWV", 0.99)], c, 0.72) is None
        assert match_weapon([OcrLine("", 0.9)], c, 0.72) is None
        assert match_weapon([], c, 0.72) is None

    def test_confidence_scales_with_recogniser_score(self):
        c = default_catalog()
        hi = match_weapon([OcrLine("WINGMAN", 0.99)], c, 0.72)
        lo = match_weapon([OcrLine("WINGMAN", 0.50)], c, 0.72)
        assert hi.confidence > lo.confidence

    def test_match_optic(self):
        m = match_optic([OcrLine("3x HCOG RANGER", 0.9)], default_catalog(), 0.72)
        assert m is not None and m.name == "3x HCOG Ranger"


# ── templates ────────────────────────────────────────────────────────────────

class TestTemplates:
    @pytest.fixture()
    def lib(self):
        lib = TemplateLibrary()
        lib.add("R-301 Carbine", texture(1))
        lib.add("Wingman", texture(2))
        lib.add("Peacekeeper", texture(3))
        return lib

    def test_exact_and_shifted_and_noisy_match(self, lib):
        m = lib.match(texture(2))
        assert m.label == "Wingman" and m.score > 0.95 and m.margin > 0.5
        shifted = np.roll(texture(2), (2, 3), axis=(0, 1))
        assert lib.match(shifted).label == "Wingman"
        noisy = np.clip(texture(3).astype(int) + np.random.default_rng(9).integers(-12, 12, (40, 60)), 0, 255)
        assert lib.match(noisy.astype(np.uint8)).label == "Peacekeeper"

    def test_unrelated_image_scores_low(self, lib):
        m = lib.match(texture(99))
        assert m.score < CFG.template_min_score

    def test_different_query_size_is_resampled(self, lib):
        big = cv2.resize(texture(1), (120, 80), interpolation=cv2.INTER_CUBIC)
        assert lib.match(big).label == "R-301 Carbine"

    def test_empty_library_returns_none(self):
        assert TemplateLibrary().match(texture(1)) is None

    def test_flat_none_template(self):
        lib = TemplateLibrary()
        lib.add(NONE_LABEL, np.full((30, 30), 40, np.uint8))
        lib.add("6x Sniper", texture(5, (30, 30)))
        assert lib.match(np.full((30, 30), 42, np.uint8)).label == NONE_LABEL
        assert lib.match(texture(5, (30, 30))).label == "6x Sniper"
        assert lib.match(np.full((30, 30), 200, np.uint8)).score < CFG.template_min_score

    def test_save_and_load_names_map_to_catalogue(self, tmp_path):
        cat = default_catalog()
        d = str(tmp_path / "t")
        TemplateLibrary.save_sample(d, "weapons", "R-301 Carbine", texture(1))
        p2 = TemplateLibrary.save_sample(d, "weapons", "R-301 Carbine", texture(11))
        TemplateLibrary.save_sample(d, "optics", NONE_LABEL, np.full((20, 20), 30, np.uint8))
        TemplateLibrary.save_sample(d, "optics", "3x HCOG Ranger", texture(4))
        assert p2.endswith("R_301_Carbine__2.png")
        (tmp_path / "t" / "weapons" / "Unknown_Gun.png").write_bytes(b"junk")
        w = TemplateLibrary.load(d, "weapons", cat)
        o = TemplateLibrary.load(d, "optics", cat)
        assert w.labels() == ["R-301 Carbine"] and len(w._samples["R-301 Carbine"]) == 2
        assert o.labels() == sorted([NONE_LABEL, "3x HCOG Ranger"])
        assert len(TemplateLibrary.load(str(tmp_path / "missing"), "weapons", cat)) == 0


# ── slots ─────────────────────────────────────────────────────────────────────

class TestSlots:
    def test_bright_box_is_equipped(self):
        bright, dim = np.full((20, 40, 3), 220, np.uint8), np.full((20, 40, 3), 90, np.uint8)
        assert detect_slot(bright, dim, 0.08).slot == "primary"
        assert detect_slot(dim, bright, 0.08).slot == "secondary"

    def test_too_close_or_missing_is_unknown(self):
        a, b = np.full((20, 40, 3), 200, np.uint8), np.full((20, 40, 3), 195, np.uint8)
        assert detect_slot(a, b, 0.08).slot == "unknown"
        assert detect_slot(a, None, 0.08).slot == "unknown"
        assert detect_slot(np.zeros((5, 5, 3), np.uint8), np.zeros((5, 5, 3), np.uint8), 0.08).slot == "unknown"


# ── fusion ────────────────────────────────────────────────────────────────────

def tm(name, conf, ratio=1.0):
    return TextMatch(name, ratio, conf, name)


def tmpl(label, score, margin=0.3):
    return TemplateMatch(label, score, margin)


class TestWeaponFusion:
    def test_agreement_boosts_confidence(self):
        both = fuse_weapon(tm("Wingman", 0.8), tmpl("Wingman", 0.8), CFG)
        ocr_only = fuse_weapon(tm("Wingman", 0.8), None, CFG)
        assert both.name == "Wingman" and both.source == "both" and both.confidence > ocr_only.confidence

    def test_disagreement_halves_and_is_flagged(self):
        w = fuse_weapon(tm("Wingman", 0.9), tmpl("Peacekeeper", 0.8), CFG)
        assert w.disagree and w.confidence == pytest.approx(0.45) and w.name is None   # below weapon_min_conf

    def test_single_sources(self):
        assert fuse_weapon(tm("Kraber", 0.95), None, CFG).source == "ocr"
        assert fuse_weapon(None, tmpl("Kraber", 0.9), CFG).source == "template"
        assert fuse_weapon(None, None, CFG).name is None

    def test_weak_template_ignored(self):
        assert fuse_weapon(None, tmpl("Kraber", 0.5), CFG).name is None
        assert fuse_weapon(None, tmpl("Kraber", 0.9, margin=0.0), CFG).name is None   # ambiguous

    def test_low_ocr_ratio_ignored(self):
        assert fuse_weapon(TextMatch("Kraber", 0.5, 0.5, "x"), None, CFG).name is None


class TestOpticFusion:
    def optic(self, **kw):
        a = dict(hud_visible=True, has_region=True, contrast=40.0, sharpness=200.0, tmpl=None, ocr=None, cfg=CFG)
        a.update(kw)
        return fuse_optic(**a)

    def test_known_optic_needs_confidence(self):
        o = self.optic(tmpl=tmpl("3x HCOG Ranger", 0.92))
        assert o.state == OpticState.KNOWN and o.name == "3x HCOG Ranger"
        weak = self.optic(tmpl=tmpl("3x HCOG Ranger", 0.5))
        assert weak.state == OpticState.UNKNOWN and weak.name is None

    def test_optic_name_text_agrees_with_template(self):
        o = self.optic(tmpl=tmpl("6x Sniper", 0.8), ocr=tm("6x Sniper", 0.9))
        assert o.state == OpticState.KNOWN and o.confidence > 0.8

    def test_none_by_template_or_by_flat_crop(self):
        assert self.optic(tmpl=tmpl(NONE_LABEL, 0.95)).state == OpticState.NONE
        assert self.optic(contrast=1.0).state == OpticState.NONE

    def test_unreadable_cases_never_name_an_optic(self):
        assert self.optic(hud_visible=False, tmpl=tmpl("6x Sniper", 0.99)).state == OpticState.UNREADABLE
        assert self.optic(has_region=False).state == OpticState.UNREADABLE
        assert self.optic(sharpness=3.0).state == OpticState.UNREADABLE          # blurred, unmatched

    def test_confident_match_overrides_blur(self):
        assert self.optic(sharpness=3.0, tmpl=tmpl("6x Sniper", 0.95)).state == OpticState.KNOWN

    def test_unknown_when_readable_but_unmatched(self):
        assert self.optic(tmpl=tmpl("6x Sniper", 0.3)).state == OpticState.UNKNOWN


# ── analyzer (synthetic HUD) ─────────────────────────────────────────────────

class FakeOcr:
    """Reads the bright text out of a crop by lookup: 'reads' whatever the test registers."""

    def __init__(self, text="", score=0.95):
        self.text, self.score, self.calls = text, score, 0

    def read(self, image):
        self.calls += 1
        return [OcrLine(self.text, self.score)] if self.text else []


PROFILE = HudProfile(regions={
    "weapon_name": (0.70, 0.90, 0.20, 0.05), "weapon_icon": (0.70, 0.85, 0.20, 0.04),
    "optic_icon": (0.70, 0.78, 0.05, 0.05), "slot_primary": (0.70, 0.95, 0.08, 0.04),
    "slot_secondary": (0.80, 0.95, 0.08, 0.04)})


def make_frame(w=1920, h=1080, name_text="WINGMAN", optic_seed=None, primary_bright=True, hud=True):
    f = np.full((h, w, 3), 15, np.uint8)
    if hud:
        x1, y1, x2, y2 = PROFILE.rect_px("weapon_name", w, h)
        cv2.putText(f, name_text, (x1 + 5, y2 - 8), cv2.FONT_HERSHEY_SIMPLEX, (y2 - y1) / 40.0, (240, 240, 240), 2)
        ox1, oy1, ox2, oy2 = PROFILE.rect_px("optic_icon", w, h)
        if optic_seed is not None:
            if optic_seed >= 100:      # crisp, unmatched icon (native-resolution noise)
                g = np.random.default_rng(optic_seed).integers(0, 255, (oy2 - oy1, ox2 - ox1), dtype=np.uint8)
            else:
                g = cv2.resize(texture(optic_seed), (ox2 - ox1, oy2 - oy1))
            f[oy1:oy2, ox1:ox2] = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        for name, bright in (("slot_primary", primary_bright), ("slot_secondary", not primary_bright)):
            a, b, c, d = PROFILE.rect_px(name, w, h)
            f[b:d, a:c] = 230 if bright else 80
    return f


class TestAnalyzer:
    def build(self, ocr_text="WINGMAN", optic_label=None):
        optics = TemplateLibrary()
        crop = None
        if optic_label:
            crop = texture(7)
            optics.add(optic_label, crop)
        optics.add(NONE_LABEL, np.full((10, 10), 15, np.uint8))
        return Analyzer(CFG, PROFILE, catalog=default_catalog(), ocr=FakeOcr(ocr_text),
                        weapon_templates=TemplateLibrary(), optic_templates=optics)

    def test_weapon_optic_and_slot(self):
        a = self.build(optic_label="3x HCOG Ranger")
        obs = a.analyze(make_frame(optic_seed=7, primary_bright=False), 1.5, 30)
        assert obs.hud_visible and obs.weapon.name == "Wingman" and obs.weapon.source == "ocr"
        assert obs.optic.state == OpticState.KNOWN and obs.optic.name == "3x HCOG Ranger"
        assert obs.slot == "secondary" and obs.ts_s == 1.5 and obs.frame_idx == 30

    def test_empty_optic_slot_is_none(self):
        obs = self.build().analyze(make_frame(optic_seed=None), 0, 0)
        assert obs.optic.state == OpticState.NONE

    def test_unmatched_icon_is_unknown(self):
        obs = self.build(optic_label="6x Sniper").analyze(make_frame(optic_seed=123), 0, 0)
        assert obs.optic.state == OpticState.UNKNOWN

    def test_hud_hidden_gives_unreadable_and_skips_ocr(self):
        a = self.build()
        obs = a.analyze(make_frame(hud=False), 0, 0)
        assert not obs.hud_visible and obs.weapon.name is None and obs.optic.state == OpticState.UNREADABLE
        assert a.ocr.calls == 0

    def test_resolution_independent(self):
        a = self.build()
        for w, h in ((1280, 720), (2560, 1440)):
            obs = a.analyze(make_frame(w, h), 0, 0)
            assert obs.weapon.name == "Wingman", (w, h)

    def test_without_ocr_or_templates_reports_nothing(self):
        a = Analyzer(CFG, PROFILE, catalog=default_catalog(), ocr=None,
                     weapon_templates=TemplateLibrary(), optic_templates=TemplateLibrary())
        obs = a.analyze(make_frame(), 0, 0)
        assert obs.weapon.name is None
        assert "OCR=off" in a.describe()
