"""apex_detector: config, HUD profile, calibration and extraction (pure, synthetic frames)."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from apex_detector.config import DetectorConfig  # noqa: E402
from apex_detector.hud import (  # noqa: E402
    HudProfile, calibrate, crop, default_profile, extract, prepare_for_ocr, quality,
)
from apex_detector.hud.extract import REF_HEIGHT, normalise_scale  # noqa: E402


class TestConfig:
    def test_defaults_valid(self):
        cfg = DetectorConfig().validate()
        assert cfg.confirm_samples <= cfg.confirm_window

    def test_from_dict_clamps_and_ignores_unknown(self):
        cfg = DetectorConfig.from_dict({"weapon_min_conf": 7, "confirm_window": 4, "confirm_samples": 9,
                                        "sample_fps": float("nan"), "bogus": 1})
        assert cfg.weapon_min_conf == 1.0
        assert cfg.confirm_samples == 4              # never above the window
        assert cfg.sample_fps == DetectorConfig().sample_fps
        assert not hasattr(cfg, "bogus")

    def test_round_trip_and_digest(self, tmp_path):
        cfg = DetectorConfig(sample_fps=10.0)
        p = tmp_path / "c.json"
        cfg.save(str(p))
        assert DetectorConfig.load(str(p)).sample_fps == 10.0
        assert cfg.digest() == DetectorConfig(sample_fps=10.0).digest()
        assert cfg.digest() != DetectorConfig(sample_fps=2.0).digest()

    def test_load_missing_or_garbage_gives_defaults(self, tmp_path):
        assert DetectorConfig.load(str(tmp_path / "nope.json")).sample_fps == DetectorConfig().sample_fps
        bad = tmp_path / "bad.json"
        bad.write_text("{not json")
        assert DetectorConfig.load(str(bad)).sample_fps == DetectorConfig().sample_fps


class TestProfile:
    def test_rect_px_scales_with_frame(self):
        prof = HudProfile(regions={"weapon_name": (0.5, 0.5, 0.25, 0.1)})
        assert prof.rect_px("weapon_name", 1920, 1080) == (960, 540, 1440, 648)
        assert prof.rect_px("weapon_name", 3840, 2160) == (1920, 1080, 2880, 1296)
        assert prof.rect_px("optic_icon", 1920, 1080) is None

    def test_rect_clamped_to_frame(self):
        prof = HudProfile(regions={"weapon_name": (0.9, 0.9, 0.5, 0.5)})
        x1, y1, x2, y2 = prof.rect_px("weapon_name", 100, 100)
        assert (x2, y2) == (100, 100) and x1 == 90

    def test_save_load_round_trip(self, tmp_path):
        prof = default_profile()
        prof.calibrated = True
        p = tmp_path / "hud.json"
        prof.save(str(p))
        back = HudProfile.load(str(p))
        assert back.calibrated and back.regions.keys() == prof.regions.keys()
        for k in prof.regions:
            assert back.regions[k] == pytest.approx(prof.regions[k], abs=1e-5)

    def test_from_dict_drops_bad_regions(self):
        prof = HudProfile.from_dict({"regions": {"weapon_name": [0.1, 0.1, 0.2, 0.1], "nonsense": [0, 0, 1, 1],
                                                 "optic_icon": [2, 0, 1, 1], "weapon_icon": ["a"]}})
        assert list(prof.regions) == ["weapon_name"]
        assert prof.missing_required() == ["optic_icon"]

    def test_default_profile_has_required_regions(self):
        assert default_profile().missing_required() == []


class TestCalibration:
    def test_calibrate_saves_fractions(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        asked = []

        def select(title, img):
            asked.append(title)
            return (128, 72, 256, 36)          # x, y, w, h in pixels

        prof = calibrate(frame, select_fn=select)
        assert len(asked) == 6
        assert prof.calibrated and prof.reference == (1280, 720)
        assert prof.regions["weapon_name"] == pytest.approx((0.1, 0.1, 0.2, 0.05))

    def test_empty_selection_keeps_required_and_drops_optional(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        base = default_profile()
        before = base.regions["weapon_name"]
        prof = calibrate(frame, base=base, select_fn=lambda t, i: (0, 0, 0, 0))
        assert prof.regions["weapon_name"] == before
        assert "slot_primary" not in prof.regions and "weapon_icon" not in prof.regions
        assert prof.calibrated                      # required regions still present

    def test_only_limits_regions_asked(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        asked = []
        calibrate(frame, select_fn=lambda t, i: asked.append(t) or (10, 10, 50, 20), only=["optic_icon"])
        assert len(asked) == 1


class TestExtract:
    def test_same_hud_at_two_resolutions_gives_same_scale(self):
        prof = HudProfile(regions={"weapon_name": (0.5, 0.5, 0.2, 0.05), "optic_icon": (0.1, 0.1, 0.05, 0.05)})
        a = extract(np.zeros((1080, 1920, 3), np.uint8), prof).get("weapon_name")
        b = extract(np.zeros((2160, 3840, 3), np.uint8), prof).get("weapon_name")
        assert a.shape[:2] == b.shape[:2]
        assert a.shape[0] == pytest.approx(0.05 * REF_HEIGHT, abs=1)

    def test_missing_region_is_absent(self):
        prof = HudProfile(regions={"weapon_name": (0.1, 0.1, 0.2, 0.05)})
        crops = extract(np.zeros((1080, 1920, 3), np.uint8), prof)
        assert crops.get("weapon_name") is not None and crops.get("optic_icon") is None

    def test_normalise_scale_noop_at_reference(self):
        img = np.zeros((50, 80, 3), np.uint8)
        assert normalise_scale(img, 1080) is img

    def test_quality_flat_vs_textured_vs_blurred(self):
        flat = np.full((40, 120, 3), 90, np.uint8)
        img = np.full((40, 120, 3), 20, np.uint8)
        cv2.putText(img, "R-301", (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        blur = cv2.GaussianBlur(img, (0, 0), 6)
        qf, qt, qb = quality(flat), quality(img), quality(blur)
        assert qf.contrast == 0 and qf.sharpness == 0
        assert qt.contrast > 30 and qt.sharpness > qb.sharpness * 3

    def test_prepare_for_ocr_upscales_small_text(self):
        out = prepare_for_ocr(np.full((20, 100, 3), 50, np.uint8))
        assert out.shape[0] >= 48 and out.ndim == 3 and out.shape[2] == 3

    def test_crop_returns_view_of_region(self):
        frame = np.zeros((100, 200, 3), np.uint8)
        frame[10:20, 50:100] = 255
        prof = HudProfile(regions={"weapon_name": (0.25, 0.1, 0.25, 0.1)})
        c = crop(frame, prof, "weapon_name")
        assert c.shape[:2] == (10, 50) and c.min() == 255
