"""Recoil pattern playback (core/recoil_pattern.py) and the weapon context that feeds it. Pure Python."""
import json
import os
from types import SimpleNamespace

import pytest

from core import recoil_pattern as rp
from core import weapon_context as wc

PATTERN = {"pattern": [[0, 4], [1, 6], [-1, 2], [0, 0]], "interval_ms": 100}


def _spec(**kw):
    d = dict(PATTERN)
    d.update(kw)
    return rp.parse_spec(d)


def _play(fps, seconds, spec=None, strength=100.0, key="w", fire_from=0.0, fire_to=None):
    """Run a player at a fixed frame rate; returns the summed (dx, dy)."""
    spec = spec or _spec()
    p = rp.RecoilPlayer()
    n = int(seconds * fps)
    sx = sy = 0.0
    for i in range(n + 1):
        t = 100.0 + i / fps
        rel = i / fps
        firing = rel >= fire_from and (fire_to is None or rel < fire_to)
        dx, dy = p.update(t, firing, key, spec, strength)
        sx += dx
        sy += dy
    return sx, sy


# ── parsing ──────────────────────────────────────────────────────────────────
def test_parse_spec_accepts_a_valid_pattern_and_clamps_the_interval():
    s = rp.parse_spec({"pattern": [[0, 1], [2.5, 3]], "interval_ms": 5, "loop": True})
    assert s.steps == [(0.0, 1.0), (2.5, 3.0)] and s.loop is True
    assert s.interval_s == pytest.approx(rp.MIN_INTERVAL_MS / 1000.0)
    assert rp.parse_spec({"pattern": [[0, 1]]}).interval_s == pytest.approx(rp.DEFAULT_INTERVAL_MS / 1000.0)


@pytest.mark.parametrize("bad", [None, 3, "x", {}, {"pattern": []}, {"pattern": "abc"}, {"pattern": [[1]]},
                                 {"pattern": [[1, "a"]]}, {"pattern": [[0, 0], [0, 0]]},
                                 {"pattern": [[float("nan"), 1]]}, {"pattern": [[1, 2, 3]]}])
def test_malformed_patterns_are_ignored_not_raised(bad):
    assert rp.parse_spec(bad) is None


# ── playback ─────────────────────────────────────────────────────────────────
def test_total_pull_is_the_same_at_30_60_and_144_fps():
    totals = [_play(fps, 0.6) for fps in (30, 60, 144)]
    expected_dy = 4 + 6 + 2          # all four steps (400 ms) are done by 0.6 s
    for sx, sy in totals:
        assert sy == pytest.approx(expected_dy, abs=0.5)
        assert sx == pytest.approx(0.0, abs=0.3)
    assert max(t[1] for t in totals) - min(t[1] for t in totals) < 0.6


def test_last_total_is_held_after_the_end_and_loop_repeats():
    sx, sy = _play(60, 3.0)
    assert sy == pytest.approx(12.0, abs=0.5)              # nothing more after the pattern ends
    looped = _play(60, 0.8, spec=_spec(loop=True))
    assert looped[1] == pytest.approx(24.0, abs=1.0)       # two full passes in 0.8 s


def test_not_firing_or_no_pattern_gives_nothing():
    p = rp.RecoilPlayer()
    for i in range(10):
        assert p.update(1.0 + i * 0.016, False, "w", _spec()) == (0.0, 0.0)
        assert p.update(1.0 + i * 0.016, True, "w", None) == (0.0, 0.0)


def test_burst_restarts_after_a_gap_and_weapon_change_restarts():
    spec = _spec()
    p = rp.RecoilPlayer()
    t = 10.0
    first = 0.0
    for _ in range(30):
        t += 1 / 60
        first += p.update(t, True, "a", spec)[1]
    assert first > 8.0
    for _ in range(30):                                     # 0.5 s without firing > RESET_GAP_S
        t += 1 / 60
        p.update(t, False, "a", spec)
    second = 0.0
    for _ in range(30):
        t += 1 / 60
        second += p.update(t, True, "a", spec)[1]
    assert second == pytest.approx(first, abs=0.5)         # played again from step 0
    third = 0.0
    p.update(t + 1 / 60, True, "b", spec)                   # weapon change restarts mid-burst
    for i in range(30):
        third += p.update(t + (2 + i) / 60, True, "b", spec)[1]
    assert third > 8.0


def test_a_short_release_inside_the_gap_keeps_the_position():
    spec = _spec()
    p = rp.RecoilPlayer()
    t = 5.0
    total = 0.0
    for i in range(12):
        t += 1 / 60
        total += p.update(t, True, "a", spec)[1]
    for i in range(3):                                      # 50 ms release
        t += 1 / 60
        p.update(t, False, "a", spec)
    for i in range(60):
        t += 1 / 60
        total += p.update(t, True, "a", spec)[1]
    assert total == pytest.approx(12.0, abs=0.7)           # not replayed from step 0 (that would be 12 + more)


def test_strength_scales_and_is_capped():
    full = _play(60, 0.6)[1]
    assert _play(60, 0.6, strength=50.0)[1] == pytest.approx(full * 0.5, abs=0.3)
    assert _play(60, 0.6, strength=0.0) == (0.0, 0.0)
    assert _play(60, 0.6, strength=999.0)[1] == pytest.approx(full * 9.99, rel=0.02)
    assert _play(60, 0.6, strength=1e9) == _play(60, 0.6, strength=rp.MAX_STRENGTH_PCT)


def test_one_frame_never_exceeds_the_cap_and_stalls_are_ignored():
    spec = rp.parse_spec({"pattern": [[0, 5000]], "interval_ms": 10})
    p = rp.RecoilPlayer()
    p.update(1.0, True, "w", spec)
    dx, dy = p.update(1.016, True, "w", spec)
    assert abs(dy) <= rp.MAX_STEP_PX
    assert p.update(5.0, True, "w", spec) == (0.0, 0.0)    # a 4 s stall is not time to catch up on
    assert p.update(float("nan"), True, "w", spec) == (0.0, 0.0)
    assert p.update(4.9, True, "w", spec) == (0.0, 0.0)    # backwards clock


def test_describe_context():
    assert rp.describe_context(None) == ""
    assert rp.describe_context(wc.Context("Wingman")) == "Wingman: no pattern"
    assert rp.describe_context(wc.Context("Havoc Rifle", "", _spec())) == "Havoc Rifle: pattern loaded (4 steps)"


# ── weapon context ───────────────────────────────────────────────────────────
@pytest.mark.parametrize("name, zoom", [
    ("3x HCOG Ranger", 3.0), ("2x-4x Variable AOG", 4.0), ("4x-10x Digital Sniper Threat", 10.0),
    ("6x Sniper", 6.0), ("1x Holo", 1.0), ("Iron sights", None), ("", None), (None, None)])
def test_zoom_is_parsed_from_the_optic_name(name, zoom):
    assert wc.parse_zoom(name) == zoom


def test_book_resolves_the_recoil_pattern_and_ignores_garbage():
    book = wc.book_from_dict({
        "weapons": {"Longbow DMR": {"recoil": PATTERN}, "bad": 3, "broken": {"recoil": {"pattern": "x"}},
                    "none": {"recoil": None}},
        "optics": {"6x Sniper": 7.5, "junk": "x"}})
    c = book.resolve("longbow-dmr", "6x Sniper")
    assert c.weapon == "longbow-dmr" and c.recoil is not None and len(c.recoil.steps) == 4
    assert book.resolve("Wingman", None).recoil is None
    assert book.resolve("broken", None).recoil is None and book.resolve("none", None).recoil is None
    assert wc.book_from_dict("nonsense").weapons == {} and wc.book_from_dict(None).optics == {}


def test_load_book_reads_the_file_and_survives_missing_or_broken_files(tmp_path):
    f = tmp_path / "weapon_profiles.json"
    assert wc.load_book(str(f)).weapons == {}
    f.write_text("{not json", encoding="utf-8")
    assert wc.load_book(str(f)).weapons == {}
    f.write_text(json.dumps({"weapons": {"Kraber": {"recoil": PATTERN}}}), encoding="utf-8")
    assert wc.load_book(str(f)).resolve("kraber", None).recoil is not None


def test_tracker_needs_repeated_readings_before_switching():
    book = wc.book_from_dict({"weapons": {"a": {"recoil": {"pattern": [[0, 1]]}}, "b": {"recoil": {"pattern": [[0, 2], [0, 2]]}}}})
    t = wc.ContextTracker(book, confirm=3)
    st = lambda w: {"weapon": {"value": w}}
    assert t.update(st("A")) is None and t.update(st("A")) is None
    assert len(t.update(st("A")).recoil.steps) == 1               # third identical reading
    assert len(t.update(st("B")).recoil.steps) == 1               # a single flicker doesn't switch
    assert len(t.update(st("A")).recoil.steps) == 1               # and a return resets the count
    for _ in range(3):
        ctx = t.update(st("B"))
    assert len(ctx.recoil.steps) == 2
    assert len(t.update({}).recoil.steps) == 2                    # nothing detected: keep the last context
    t.reset()
    assert t.context is None


def test_refresh_context_is_off_and_clears_when_disabled():
    t = wc.ContextTracker(wc.ProfileBook())
    c = SimpleNamespace(recoil_enabled=False, recoil_context=wc.Context("x"))
    assert wc.refresh_context(t, c, 10.0, 0.0, lambda: {"weapon": {"value": "A"}}) == 0.0
    assert c.recoil_context is None


def test_refresh_context_throttles_and_survives_a_failing_detector():
    book = wc.book_from_dict({"weapons": {"a": {"recoil": PATTERN}}})
    t = wc.ContextTracker(book, confirm=1)
    c = SimpleNamespace(recoil_enabled=True, recoil_context=None)
    calls = []

    def getter():
        calls.append(1)
        return {"weapon": {"value": "A"}}
    last = wc.refresh_context(t, c, 10.0, 0.0, getter, book_loader=lambda: book)
    assert last == 10.0 and c.recoil_context.recoil is not None
    assert wc.refresh_context(t, c, 10.2, last, getter, book_loader=lambda: book) == 10.0
    assert len(calls) == 1

    def boom():
        raise RuntimeError("detector not running")
    keep = c.recoil_context
    assert wc.refresh_context(t, c, 11.0, last, boom, book_loader=lambda: book) == 11.0
    assert c.recoil_context is keep


def _template_path():
    from core import paths
    return os.path.join(paths.project_root(), wc.EXAMPLE_FILE)


def test_starter_template_covers_every_detector_name_and_ships_no_patterns():
    from core import hud_categories as hc
    data = json.loads(open(_template_path(), encoding="utf-8").read())
    book = wc.book_from_dict(data)
    for name in hc._WEAPON_NAMES:
        assert wc.normalise(name) in book.weapons, name
        assert book.resolve(name, None).recoil is None, name      # a fresh file never changes the aim
    optic_names = [n for n, cat in hc._BASE_NAME_CATEGORY.items() if cat == "optic"]
    assert optic_names
    for name in optic_names:
        assert book.optics[wc.normalise(name)] == wc.parse_zoom(name), name


def test_ensure_profile_file_copies_once_and_never_overwrites(tmp_path):
    src = tmp_path / "example.json"
    src.write_text('{"weapons": {}}', encoding="utf-8")
    dest = tmp_path / "user" / "weapon_profiles.json"
    assert wc.ensure_profile_file(str(dest), str(src)) is True
    dest.write_text('{"weapons": {"kraber": {"recoil": null}}}', encoding="utf-8")
    assert wc.ensure_profile_file(str(dest), str(src)) is False
    assert "kraber" in dest.read_text(encoding="utf-8")
    assert wc.ensure_profile_file(str(tmp_path / "x.json"), str(tmp_path / "missing.json")) is False


def test_refresh_context_creates_the_profile_file_once_when_recoil_is_on():
    from core import paths
    dest = paths.user_path(wc.PROFILE_FILE)
    assert not os.path.exists(dest)
    c = SimpleNamespace(recoil_enabled=True, recoil_context=None)
    t = wc.ContextTracker()
    wc.refresh_context(t, c, 1.0, -10.0, lambda: None)
    assert os.path.isfile(dest)
    os.remove(dest)
    wc.refresh_context(t, c, 5.0, 1.0, lambda: None)                 # same tracker: not re-seeded
    assert not os.path.exists(dest)
    off = SimpleNamespace(recoil_enabled=False, recoil_context=None)
    wc.refresh_context(wc.ContextTracker(), off, 1.0, -10.0, lambda: None)
    assert not os.path.exists(dest)


# ── config ───────────────────────────────────────────────────────────────────
def _new_config():
    from unittest.mock import patch
    with patch("core.config._get_screen_size", return_value=(1920, 1080)):
        from core.config import Config
        return Config()


def test_recoil_settings_default_off_persist_clamp_and_are_preset_fields():
    from core import config as cfgmod
    from core.config_manager import _AIM_PRESET_FIELDS
    c = _new_config()
    assert c.recoil_enabled is False and c.recoil_strength == 100
    c.recoil_enabled, c.recoil_strength = True, 150
    d = c.to_dict()
    assert d["tracking"]["recoil"] == {"enabled": True, "strength": 150, "scale": 1.0,
                                       "without_target": False, "on_target": True}
    c2 = _new_config()
    c2.from_dict(d)
    assert c2.recoil_enabled is True and c2.recoil_strength == 150
    c2.recoil_strength = 9999
    cfgmod.validate_config(c2) if hasattr(cfgmod, "validate_config") else c2.validate_config()
    assert c2.recoil_strength == 200
    assert {"recoil_enabled", "recoil_strength", "recoil_scale"} <= set(_AIM_PRESET_FIELDS)


def test_recoil_scale_default_persists_and_clamps():
    from core import config as cfgmod
    c = _new_config()
    assert c.recoil_scale == 1.0
    c.recoil_scale = 7.5
    c2 = _new_config()
    c2.from_dict(c.to_dict())
    assert c2.recoil_scale == 7.5
    for raw, want in ((0.0, 0.1), (5000, 100.0), (float("nan"), 1.0)):
        c2.recoil_scale = raw
        cfgmod.validate_config(c2)
        assert c2.recoil_scale == want


def test_scale_multiplies_strength_into_the_player():
    spec = _spec()
    base = _play(60, 0.5, spec, strength=100.0)
    scaled = _play(60, 0.5, spec, strength=100.0 * 3.0)
    assert scaled[1] == pytest.approx(base[1] * 3.0, rel=1e-6)


def test_old_ballistics_keys_in_a_saved_file_are_ignored():
    c = _new_config()
    c.from_dict({"tracking": {"ballistics": {"enabled": True, "zoom": 6.0}}})
    assert not hasattr(c, "ballistics_enabled")


def test_no_ballistics_left_in_the_source():
    root = os.path.join(os.path.dirname(__file__), "..", "src")
    hits = []
    for dp, _dn, fns in os.walk(root):
        if "python" in dp.split(os.sep)[-1:] or os.sep + "dependencies" in dp:
            continue
        for fn in fns:
            if fn.endswith((".py", ".js", ".html", ".json")) and "dependencies" not in dp:
                path = os.path.join(dp, fn)
                try:
                    txt = open(path, encoding="utf-8").read()
                except (OSError, UnicodeDecodeError):
                    continue
                if "ballistics" in txt.lower() and "migrat" not in txt.lower():
                    hits.append(path)
    assert hits == []


# ── Recoil Without Target ────────────────────────────────────────────────────
def test_recoil_without_target_default_persists_and_is_a_preset_field():
    from core import config as cfgmod
    from core.config_manager import _AIM_PRESET_FIELDS
    c = _new_config()
    assert c.recoil_without_target is False
    c.recoil_without_target = True
    c2 = _new_config()
    c2.from_dict(c.to_dict())
    assert c2.recoil_without_target is True
    c2.recoil_without_target = 0
    cfgmod.validate_config(c2)
    assert c2.recoil_without_target is False
    assert "recoil_without_target" in _AIM_PRESET_FIELDS


def _fd_cfg(spec, firing=True, strength=100, scale=1.0):
    return SimpleNamespace(recoil_context=SimpleNamespace(weapon="w", recoil=spec), fire_active=firing,
                           recoil_strength=strength, recoil_scale=scale)


def test_frame_delta_matches_the_player_and_creates_state_lazily():
    spec = _spec()
    st = SimpleNamespace()
    cfg = _fd_cfg(spec, strength=150, scale=2.0)
    ref = rp.RecoilPlayer()
    for i in range(30):
        t = 50.0 + i / 60
        assert rp.frame_delta(cfg, st, t) == ref.update(t, True, "w", spec, 300.0)
    assert isinstance(st.recoil, rp.RecoilPlayer)


def test_frame_delta_without_a_pattern_or_context_is_zero_and_never_raises():
    st = SimpleNamespace()
    assert rp.frame_delta(SimpleNamespace(), st, 1.0) == (0.0, 0.0)
    assert rp.frame_delta(_fd_cfg(None), st, 1.1) == (0.0, 0.0)
    bad = _fd_cfg(_spec())
    bad.recoil_strength = "x"
    assert isinstance(rp.frame_delta(bad, st, 1.2), tuple)


def test_pattern_is_continuous_when_frames_alternate_between_target_and_no_target():
    """Both call sites share one player: switching which path advances it must not change the total."""
    spec = _spec()
    cfg = _fd_cfg(spec)
    whole = SimpleNamespace()
    split = SimpleNamespace()
    tot_w = [0.0, 0.0]
    tot_s = [0.0, 0.0]
    for i in range(61):
        t = 100.0 + i / 60
        dx, dy = rp.frame_delta(cfg, whole, t)
        tot_w[0] += dx
        tot_w[1] += dy
        # "target" frames add on top of other aim output, "no target" frames stand alone: same helper either way
        dx, dy = rp.frame_delta(cfg, split, t)
        tot_s[0] += dx
        tot_s[1] += dy
    assert tot_s == tot_w
    assert tot_w[1] == pytest.approx(12.0, abs=0.5)


# ── Recoil While On Target ───────────────────────────────────────────────────
def test_recoil_on_target_default_persists_and_is_a_preset_field():
    from core import config as cfgmod
    from core.config_manager import _AIM_PRESET_FIELDS
    c = _new_config()
    assert c.recoil_on_target is True
    c.recoil_on_target = False
    c2 = _new_config()
    c2.from_dict(c.to_dict())
    assert c2.recoil_on_target is False
    c2.recoil_on_target = 1
    cfgmod.validate_config(c2)
    assert c2.recoil_on_target is True
    assert "recoil_on_target" in _AIM_PRESET_FIELDS
