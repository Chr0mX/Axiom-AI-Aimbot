"""Projectile lead (core/ballistics.py) and weapon context (core/weapon_context.py). Pure Python."""
import json
from types import SimpleNamespace

import pytest

from core import ballistics as bl
from core import weapon_context as wc


def cfg(**kw):
    c = SimpleNamespace(
        ballistics_enabled=True, ballistics_projectile_speed_mps=500.0, ballistics_gravity=9.81,
        ballistics_drop_enabled=True, ballistics_zoom=1.0, ballistics_ref_box_px=100.0,
        ballistics_ref_range_m=50.0, ballistics_target_height_m=1.8, ballistics_auto_profile=False)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


# ── range / time of flight / drop ────────────────────────────────────────────
def test_range_from_box_height_and_zoom():
    assert bl.range_m(100.0, 1.0, 100.0, 50.0) == pytest.approx(50.0)       # the calibration point itself
    assert bl.range_m(50.0, 1.0, 100.0, 50.0) == pytest.approx(100.0)       # half the size -> twice as far
    assert bl.range_m(200.0, 4.0, 100.0, 50.0) == pytest.approx(100.0)      
    assert bl.range_m(400.0, 4.0, 100.0, 50.0) == pytest.approx(50.0)       # 4x: the calibration box at 4x is 400 px


def test_range_rejects_unusable_input():
    assert bl.range_m(2.0, 1.0, 100.0, 50.0) == 0.0                          # box too small
    assert bl.range_m(50.0, 1.0, 0.0, 50.0) == 0.0                           # not calibrated
    assert bl.range_m(50.0, 0.0, 100.0, 50.0) == 0.0
    assert bl.range_m(5.0, 1.0, 100.0, 5000.0) <= 2000.0                    # clamped


def test_calibration_helper_round_trips():
    ref = bl.calibrated_ref_box(box_h_px=320.0, zoom=4.0)
    assert ref == pytest.approx(80.0)
    assert bl.range_m(320.0, 4.0, ref, 75.0) == pytest.approx(75.0)


def test_time_of_flight_and_drop():
    assert bl.time_of_flight(100.0, 500.0) == pytest.approx(0.2)
    assert bl.time_of_flight(100.0, 0.0) == 0.0
    # 0.2 s of flight: drop 0.5*9.81*0.04 = 0.1962 m; a 1.8 m target is 90 px tall -> 50 px/m -> 9.81 px
    assert bl.drop_pixels(0.2, 9.81, 90.0, 1.8) == pytest.approx(9.81)
    assert bl.drop_pixels(0.2, 0.0, 90.0, 1.8) == 0.0
    assert bl.drop_pixels(0.0, 9.81, 90.0, 1.8) == 0.0


def test_drop_is_clamped_to_a_few_box_heights():
    assert bl.drop_pixels(5.0, 9.81, 40.0, 1.8) == pytest.approx(bl.MAX_DROP_BOX_FRACTION * 40.0)


# ── lead_plan ────────────────────────────────────────────────────────────────
def test_disabled_returns_the_base_horizon_untouched():
    p = bl.lead_plan(cfg(ballistics_enabled=False), 100.0, 0.01)
    assert (p.horizon_s, p.drop_px, p.zoom_scale, p.active) == (0.01, 0.0, 1.0, False)
    p2 = bl.lead_plan(SimpleNamespace(), 100.0, 0.01)                      # a config without any ballistics field
    assert (p2.horizon_s, p2.drop_px) == (0.01, 0.0)


def test_lead_horizon_adds_the_time_of_flight():
    p = bl.lead_plan(cfg(), 50.0, 0.01)                                      # 100 m at 500 m/s -> 0.2 s
    assert p.range_m == pytest.approx(100.0) and p.tof_s == pytest.approx(0.2)
    assert p.horizon_s == pytest.approx(0.21)
    assert p.drop_px > 0.0 and p.active


def test_farther_targets_get_more_lead_and_more_drop():
    near = bl.lead_plan(cfg(), 100.0, 0.01)
    far = bl.lead_plan(cfg(), 25.0, 0.01)
    assert far.horizon_s > near.horizon_s
    assert far.tof_s == pytest.approx(4 * near.tof_s)
    # drop in metres grows with tof^2 (x16) but px/m shrinks with the box (x1/4)
    assert far.drop_px == pytest.approx(near.drop_px * 4, rel=0.01)


def test_drop_can_be_switched_off_and_horizon_is_capped():
    p = bl.lead_plan(cfg(ballistics_drop_enabled=False), 50.0, 0.01)
    assert p.drop_px == 0.0 and p.horizon_s > 0.01
    slow = bl.lead_plan(cfg(ballistics_projectile_speed_mps=10.0), 50.0, 0.01)
    assert slow.horizon_s == pytest.approx(bl.MAX_HORIZON_S)


def test_no_range_estimate_keeps_the_latency_lead_but_still_reports_the_zoom():
    p = bl.lead_plan(cfg(ballistics_ref_box_px=0.0, ballistics_zoom=4.0), 50.0, 0.01)
    assert p.horizon_s == 0.01 and p.drop_px == 0.0 and p.zoom_scale == 4.0 and p.active


def test_zoom_changes_the_range_estimate_and_the_speed_cap_scale():
    a = bl.lead_plan(cfg(ballistics_zoom=1.0), 100.0, 0.0)
    b = bl.lead_plan(cfg(ballistics_zoom=4.0), 100.0, 0.0)
    assert b.range_m == pytest.approx(4 * a.range_m) and b.zoom_scale == 4.0


def test_bad_numbers_fall_back_to_defaults():
    p = bl.lead_plan(cfg(ballistics_projectile_speed_mps=float("nan"), ballistics_gravity="x"), 50.0, 0.01)
    assert p.horizon_s == 0.01                                               # speed 0 -> no flight time
    assert p.drop_px == 0.0


def test_auto_profile_overrides_manual_values_only_when_known():
    ctx = wc.Context("W", "O", speed=1000.0, gravity=5.0, zoom=6.0)
    assert bl.effective_params(cfg(), ctx) == (500.0, 9.81, 1.0)             # auto off: manual
    assert bl.effective_params(cfg(ballistics_auto_profile=True), ctx) == (1000.0, 5.0, 6.0)
    partial = wc.Context("W", "O", speed=None, gravity=None, zoom=3.0)
    assert bl.effective_params(cfg(ballistics_auto_profile=True), partial) == (500.0, 9.81, 3.0)
    assert bl.effective_params(cfg(ballistics_auto_profile=True), None) == (500.0, 9.81, 1.0)
    assert bl.context_for_display(ctx) == "W / O" and bl.context_for_display(None) == ""


# ── weapon context ───────────────────────────────────────────────────────────
@pytest.mark.parametrize("name, zoom", [
    ("3x HCOG Ranger", 3.0), ("2x-4x Variable AOG", 4.0), ("4x-10x Digital Sniper Threat", 10.0),
    ("6x Sniper", 6.0), ("1x Holo", 1.0), ("Iron sights", None), ("", None), (None, None)])
def test_zoom_is_parsed_from_the_optic_name(name, zoom):
    assert wc.parse_zoom(name) == zoom


def test_book_resolves_weapon_and_optic_and_ignores_garbage():
    book = wc.book_from_dict({
        "weapons": {"Longbow DMR": {"projectile_speed_mps": 700, "gravity_mps2": 9.0}, "bad": 3,
                    "neg": {"projectile_speed_mps": -5}},
        "optics": {"6x Sniper": 7.5, "junk": "x"}})
    c = book.resolve("longbow-dmr", "6x Sniper")
    assert (c.speed, c.gravity, c.zoom) == (700.0, 9.0, 7.5)                 # the file wins over the name parse
    unknown = book.resolve("Wingman", "3x HCOG Ranger")
    assert (unknown.speed, unknown.gravity, unknown.zoom) == (None, None, 3.0)
    assert book.resolve("neg", None).speed is None
    assert wc.book_from_dict("nonsense").weapons == {} and wc.book_from_dict(None).optics == {}


def test_load_book_reads_the_file_and_survives_missing_or_broken_files(tmp_path):
    f = tmp_path / "weapon_profiles.json"
    assert wc.load_book(str(f)).weapons == {}
    f.write_text("{not json", encoding="utf-8")
    assert wc.load_book(str(f)).weapons == {}
    f.write_text(json.dumps({"weapons": {"Kraber": {"projectile_speed_mps": 900}}}), encoding="utf-8")
    assert wc.load_book(str(f)).resolve("kraber", None).speed == 900.0


def test_tracker_needs_repeated_readings_before_switching():
    book = wc.book_from_dict({"weapons": {"a": {"projectile_speed_mps": 100}, "b": {"projectile_speed_mps": 200}}})
    t = wc.ContextTracker(book, confirm=3)
    st = lambda w, o=None: {"weapon": {"value": w}, **({"optic": {"value": o}} if o else {})}
    assert t.update(st("A")) is None and t.update(st("A")) is None
    assert t.update(st("A")).speed == 100.0                                    # third identical reading
    assert t.update(st("B")).speed == 100.0                                    # a single flicker doesn't switch
    assert t.update(st("A")).speed == 100.0                                    # and a return resets the count
    for _ in range(3):
        ctx = t.update(st("B"))
    assert ctx.speed == 200.0
    assert t.update({}).speed == 200.0                                         # nothing detected: keep the last context
    t.reset()
    assert t.context is None


# ── refresh_context (the loop's throttled poll) ──────────────────────────────
def _status(weapon=None, optic=None):
    st = {}
    if weapon:
        st["weapon"] = {"value": weapon}
    if optic:
        st["optic"] = {"value": optic}
    return st


def test_refresh_context_is_off_and_clears_when_disabled():
    t = wc.ContextTracker(wc.ProfileBook())
    c = cfg(ballistics_auto_profile=False, ballistics_context=wc.Context("x"))
    assert wc.refresh_context(t, c, 10.0, 0.0, lambda: _status("A")) == 0.0
    assert c.ballistics_context is None
    c2 = cfg(ballistics_enabled=False, ballistics_auto_profile=True, ballistics_context=None)
    assert wc.refresh_context(t, c2, 10.0, 0.0, lambda: _status("A")) == 0.0


def test_refresh_context_throttles_and_survives_a_failing_hud():
    book = wc.book_from_dict({"weapons": {"a": {"projectile_speed_mps": 300}}})
    t = wc.ContextTracker(book, confirm=1)
    c = cfg(ballistics_auto_profile=True, ballistics_context=None)
    calls = []
    def getter():
        calls.append(1)
        return _status("A", "4x Scope")
    last = wc.refresh_context(t, c, 10.0, 0.0, getter, book_loader=lambda: book)
    assert last == 10.0 and c.ballistics_context.speed == 300.0 and c.ballistics_context.zoom == 4.0
    assert wc.refresh_context(t, c, 10.2, last, getter, book_loader=lambda: book) == 10.0     # inside the interval
    assert len(calls) == 1
    def boom():
        raise RuntimeError("hud not running")
    keep = c.ballistics_context
    assert wc.refresh_context(t, c, 11.0, last, boom, book_loader=lambda: book) == 11.0
    assert c.ballistics_context is keep                                                        # last context kept


# ── config ───────────────────────────────────────────────────────────────────
def _new_config():
    from unittest.mock import patch
    with patch("core.config._get_screen_size", return_value=(1920, 1080)):
        from core.config import Config
        return Config()


def test_ballistics_settings_default_off_persist_clamp_and_are_preset_fields():
    from core import config as cfgmod
    from core.config_manager import _AIM_PRESET_FIELDS
    c = _new_config()
    assert c.ballistics_enabled is False and c.ballistics_projectile_speed_mps == 0.0 and c.prediction_accel_comp == 0
    c.ballistics_enabled, c.ballistics_projectile_speed_mps, c.prediction_accel_comp = True, 620.0, 60
    d = c.to_dict()
    assert d["tracking"]["ballistics"]["projectile_speed_mps"] == 620.0 and d["tracking"]["prediction"]["accel_comp"] == 60
    c2 = _new_config()
    c2.from_dict(d)
    assert (c2.ballistics_enabled, c2.ballistics_projectile_speed_mps, c2.prediction_accel_comp) == (True, 620.0, 60)
    c.ballistics_zoom, c.ballistics_gravity, c.ballistics_ref_range_m = 999, float("nan"), -5
    c.prediction_accel_comp, c.ballistics_target_height_m = 500, 0.0
    cfgmod.validate_config(c)
    assert (c.ballistics_zoom, c.ballistics_gravity, c.ballistics_ref_range_m) == (50.0, 9.81, 1.0)
    assert (c.prediction_accel_comp, c.ballistics_target_height_m) == (100, 0.5)
    assert {"ballistics_enabled", "ballistics_ref_box_px", "prediction_accel_comp"} <= set(_AIM_PRESET_FIELDS)
    assert "ballistics_context" not in str(d)                                                   # runtime only



# ── Web Control calibrate action (web_control_settings.calibrate_ballistics) ─
def test_web_calibrate_stores_reference_box_at_effective_zoom():
    from core.web_control_settings import calibrate_ballistics
    c = cfg(ballistics_zoom=4.0, ballistics_ref_box_px=0.0, ballistics_context=None,
            display_locked_box=(100, 100, 140, 260))              # 160 px tall at 4x
    res = calibrate_ballistics(c)
    assert res["ok"] and res["ref_box_px"] == pytest.approx(40.0)
    assert c.ballistics_ref_box_px == pytest.approx(40.0)


def test_web_calibrate_without_a_locked_target_refuses_and_changes_nothing():
    from core.web_control_settings import calibrate_ballistics
    c = cfg(ballistics_ref_box_px=12.0, display_locked_box=None, ballistics_context=None)
    assert calibrate_ballistics(c) == {"ok": False, "reason": "no_target"}
    assert c.ballistics_ref_box_px == 12.0


# ── starter template (weapon_profiles.example.json) ──────────────────────────
def _template_path():
    from core import paths
    import os
    return os.path.join(paths.project_root(), wc.EXAMPLE_FILE)


def test_starter_template_covers_every_detector_name_and_ships_no_numbers():
    from core import hud_categories as hc
    data = json.loads(open(_template_path(), encoding="utf-8").read())
    book = wc.book_from_dict(data)
    for name in hc._WEAPON_NAMES:
        assert wc.normalise(name) in book.weapons, name
        c = book.resolve(name, None)
        assert c.speed is None and c.gravity is None, name        # a fresh file never changes the manual values
    optic_names = [n for n, cat in hc._BASE_NAME_CATEGORY.items() if cat == "optic"]
    assert optic_names
    for name in optic_names:
        assert book.optics[wc.normalise(name)] == wc.parse_zoom(name), name


def test_ensure_profile_file_copies_once_and_never_overwrites(tmp_path):
    src = tmp_path / "example.json"
    src.write_text('{"weapons": {}}', encoding="utf-8")
    dest = tmp_path / "user" / "weapon_profiles.json"
    assert wc.ensure_profile_file(str(dest), str(src)) is True
    assert dest.read_text(encoding="utf-8") == '{"weapons": {}}'
    dest.write_text('{"weapons": {"kraber": {"projectile_speed_mps": 900}}}', encoding="utf-8")
    assert wc.ensure_profile_file(str(dest), str(src)) is False       # the user's edits stay
    assert "900" in dest.read_text(encoding="utf-8")
    assert wc.ensure_profile_file(str(tmp_path / "x.json"), str(tmp_path / "missing.json")) is False


def test_refresh_context_creates_the_profile_file_once_when_auto_profile_is_on(tmp_path):
    from core import paths
    import os
    dest = paths.user_path(wc.PROFILE_FILE)
    assert not os.path.exists(dest)
    c = SimpleNamespace(ballistics_enabled=True, ballistics_auto_profile=True, ballistics_context=None)
    t = wc.ContextTracker()
    wc.refresh_context(t, c, 1.0, -10.0, lambda: None)
    assert os.path.isfile(dest)
    os.remove(dest)
    wc.refresh_context(t, c, 5.0, 1.0, lambda: None)                 # same tracker: not re-seeded
    assert not os.path.exists(dest)
    off = SimpleNamespace(ballistics_enabled=True, ballistics_auto_profile=False, ballistics_context=None)
    wc.refresh_context(wc.ContextTracker(), off, 1.0, -10.0, lambda: None)
    assert not os.path.exists(dest)                                   # feature off: nothing created
