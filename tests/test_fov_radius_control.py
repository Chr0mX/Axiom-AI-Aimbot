"""FOV Radius switch (``fov_radius_control_enabled``) for Adaptive and Dynamic.

On (the default) is today's behaviour bit for bit; off keeps the FOV at its full configured size while locked
(no shrink, no grow) but leaves the mode selected, so boundary hysteresis and the other settings stay.
Fixed, Off and Anchor ignore the switch.
"""
import os
from unittest import mock

import pytest

import fov_sim as fs
from core import ai_loop_utils as U
from core import fov_mode
from test_dynamic_variant import CONFIGS, FPS, GOLD, NOISES, PATHS, _digest_run

FULL = 200


def _burst(el):
    if el < 0.6:
        return 330.0, 310.0
    if el < 2.0:
        return 330.0 + 200.0 * (el - 0.6), 310.0
    if el < 3.0:
        return 330.0 + 200.0 * 1.4 - 200.0 * (el - 2.0), 310.0
    return 330.0 + 200.0 * 1.4 - 200.0, 310.0


def _still(el):
    return 330.0, 310.0


def _gone_after(el):
    """Locked for 2 s, then no target at all."""
    return (330.0, 310.0) if el < 2.0 else None


def _run(mode, radius, path, fps, **kw):
    c = fs.make_cfg(mode, fov_radius_control_enabled=radius, **kw)
    return fs.simulate(mode, path, fps=fps, secs=4.5, cfg=c, noise=("white", 1.5), seed=7)


# ── the pure gate ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode,radius,expected", [
    ("adaptive", False, True), ("dynamic", False, True),
    ("adaptive", True, False), ("dynamic", True, False),
    ("fixed", False, False), ("off", False, False), ("anchor", False, False),
])
def test_radius_control_off_only_for_adaptive_and_dynamic(mode, radius, expected):
    assert fov_mode.radius_control_off(fs.make_cfg(mode, fov_radius_control_enabled=radius)) is expected


def test_a_config_without_the_field_reads_as_on():
    assert fov_mode.radius_control_off(fs.make_cfg("dynamic")) is False


# ── on is bit-identical ───────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("key", sorted(GOLD))
def test_on_reproduces_the_existing_dynamic_goldens(key):
    variant, name, path, kind, fps = key.split("/")
    kw = dict(CONFIGS[name], fov_radius_control_enabled=True)
    assert _digest_run("dynamic", variant, path, int(fps), (kind, dict(NOISES)[kind]), kw) == GOLD[key]


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
@pytest.mark.parametrize("fps", FPS)
@pytest.mark.parametrize("path", sorted(PATHS))
def test_missing_field_and_explicit_on_are_identical(mode, fps, path):
    def make(**extra):
        return fs.make_cfg(mode, **extra)
    a = fs.simulate(mode, PATHS[path], fps=fps, secs=4.5, cfg=make(), noise=("white", 1.5), seed=7)
    b = fs.simulate(mode, PATHS[path], fps=fps, secs=4.5, cfg=make(fov_radius_control_enabled=True),
                    noise=("white", 1.5), seed=7)
    assert (a.w, a.h) == (b.w, b.h)


# ── off keeps the full size ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
@pytest.mark.parametrize("fps", FPS)
@pytest.mark.parametrize("path", [_still, _burst])
def test_off_never_shrinks_or_grows(mode, fps, path):
    tr = _run(mode, False, path, fps, fov_size=FULL, fov_height=FULL, fov_min_size_pct=25,
              fov_min_size_duration=0.2, fov_expand_delay_ms=0)
    assert set(tr.w) == {FULL} and set(tr.h) == {FULL}


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_off_matches_the_unshrunk_size_where_on_really_shrinks(mode):
    kw = dict(fov_size=FULL, fov_height=FULL, fov_min_size_pct=25, fov_min_size_duration=0.2, fov_expand_delay_ms=0)
    on = _run(mode, True, _still, 60, **kw)
    off = _run(mode, False, _still, 60, **kw)
    assert min(on.w) < FULL                     # the setting is not a no-op while on
    assert min(off.w) == FULL


@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_off_resets_the_runtime_scale(mode):
    from core.ai_loop_state import LoopState
    cfg = fs.make_cfg(mode, fov_size=FULL, fov_height=FULL, fov_radius_control_enabled=True)
    st = LoopState()
    st.fov_scale, st.fov_reduce_since, st.fov_last_t, st.fov_lost_since = 0.4, 5.0, 6.0, 7.0
    cfg.fov_radius_control_enabled = False
    w, h = U.compute_effective_fov(cfg, st, 100.0)
    assert (w, h) == (FULL, FULL)
    assert (st.fov_scale, st.fov_reduce_since, st.fov_last_t, st.fov_lost_since) == (1.0, 0.0, 0.0, 0.0)


def test_switching_back_on_resumes_shrinking():
    cfg = fs.make_cfg("adaptive", fov_size=FULL, fov_height=FULL, fov_min_size_pct=25,
                      fov_min_size_duration=0.2, fov_expand_delay_ms=0, fov_radius_control_enabled=False)
    off = fs.simulate("adaptive", _still, fps=60, secs=3.0, cfg=cfg, noise=("white", 1.5), seed=7)
    assert min(off.w) == FULL
    cfg.fov_radius_control_enabled = True
    on = fs.simulate("adaptive", _still, fps=60, secs=3.0, cfg=cfg, noise=("white", 1.5), seed=7)
    assert min(on.w) < FULL


# ── other modes and the mode's own behaviour ──────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["fixed", "anchor", "off"])
@pytest.mark.parametrize("path", [_still, _burst])
def test_other_modes_ignore_the_switch(mode, path):
    a = _run(mode, True, path, 60)
    b = _run(mode, False, path, 60)
    assert (a.w, a.h, a.cx, a.cy) == (b.w, b.h, b.cx, b.cy)


def test_boundary_hysteresis_still_follows_the_mode_not_the_switch():
    for mode, variant, expected in (("adaptive", "new", True), ("dynamic", "new", True), ("dynamic", "old", False)):
        for radius in (True, False):
            cfg = fs.make_cfg(mode, fov_dynamic_variant=variant, fov_radius_control_enabled=radius)
            assert U.boundary_hysteresis_active(cfg) is expected


def test_retention_fov_is_only_active_while_the_radius_is_on():
    kw = dict(fov_retention_enabled=True, fov_retention_pct=150, sticky_lock_enabled=True,
              fov_size=FULL, fov_height=FULL)
    on = fs.make_cfg("adaptive", fov_radius_control_enabled=True, **kw)
    off = fs.make_cfg("adaptive", fov_radius_control_enabled=False, **kw)
    assert U.active_retention_fov(on) == (300, 300)
    assert U.active_retention_fov(off) is None
    fixed_off = fs.make_cfg("fixed", fov_radius_control_enabled=False, **kw)
    assert U.active_retention_fov(fixed_off) == (300, 300)


def test_resolve_retained_lock_is_inert_while_the_radius_is_off():
    from core.ai_loop_state import LoopState
    cfg = fs.make_cfg("dynamic", fov_retention_enabled=True, sticky_lock_enabled=True,
                      fov_radius_control_enabled=False)
    st = LoopState()
    st.locked_box = (100.0, 100.0, 140.0, 180.0)
    st.retained_since = 5.0
    box = (100.0, 100.0, 140.0, 180.0)
    out = U.resolve_retained_lock(cfg, st, [], [box], [0.9], 320.0, 320.0, 1000.0, 0.3)
    assert out is None
    assert st.retained_since == 0.0


# ── config ────────────────────────────────────────────────────────────────────────────────────

def _config():
    from core import config as core_config
    with mock.patch.object(core_config, "_get_screen_size", return_value=(1920, 1080)):
        return core_config.Config()


def test_config_default_roundtrip_and_json_path():
    cfg = _config()
    assert cfg.fov_radius_control_enabled is True
    cfg.fov_radius_control_enabled = False
    d = cfg.to_dict()
    assert d["aim"]["fov_reduce"]["radius_control"] is False
    again = _config()
    again.from_dict(d)
    assert again.fov_radius_control_enabled is False


def test_an_old_file_without_the_key_loads_as_on_and_junk_is_normalised():
    from core.config import validate_config
    cfg = _config()
    cfg.from_dict({"aim": {"fov_reduce": {"mode": "adaptive"}}})
    assert cfg.fov_radius_control_enabled is True
    cfg.fov_radius_control_enabled = "yes"
    validate_config(cfg)
    assert cfg.fov_radius_control_enabled is True
    cfg.fov_radius_control_enabled = 0
    validate_config(cfg)
    assert cfg.fov_radius_control_enabled is False


def test_the_setting_travels_with_aim_presets_but_not_snapshot_exclusions():
    from core import config_manager
    assert "fov_radius_control_enabled" in config_manager._AIM_PRESET_FIELDS
    assert "fov_radius_control_enabled" not in config_manager._SNAPSHOT_EXCLUDED_FIELDS


def test_web_schema_exposes_the_switch():
    from core import web_control_settings as w
    assert w._SCHEMA["inference"]["fov_radius_control_enabled"] == {"type": "bool"}


def test_golden_file_is_present():
    assert os.path.exists(os.path.join(os.path.dirname(__file__), "dynamic_variant_golden.json"))
