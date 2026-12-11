"""FOV Modes Adaptive and Dynamic have two behaviours (``fov_dynamic_variant``, shown as "FOV Behaviour"): ``new``
(the default, noise-aware windowed signals plus boundary hysteresis) and ``old`` (the original Adaptive/Dynamic,
commit 1f774e0: per-frame signals that read detector jitter as motion, the original edge ratio, and the plain FOV
filter).

``dynamic_variant_golden.json`` holds sha256 digests of Dynamic and Adaptive FOV width/height trajectories recorded by
running ``record_all()`` against a checkout of 1f774e0 (``old``) and of the commit before the setting reached Adaptive
(``new``), see ``write_golden``.  A pass means ``old`` reproduces the original behaviour bit for bit and ``new`` is
unchanged.  Fixed and Anchor must not depend on the setting at all.  Keys without a mode segment are Dynamic.
"""
import hashlib
import json
import math
import os

import pytest

import fov_sim as fs
from core import ai_loop_utils as U
from core.target_tracking import TargetTracker

_GOLDEN = os.path.join(os.path.dirname(__file__), "dynamic_variant_golden.json")
FPS = (60, 144)
NOISES = (("white", 1.5), ("ar1", 1.5))
CONFIGS = {
    "default": {},
    "safeguards": dict(fov_dynamic_safeguards=True),
    "tight": dict(fov_size=150, fov_height=150, fov_min_size_pct=25, fov_min_size_duration=1.0,
                  fov_recovery_duration_ms=50, fov_expand_delay_ms=0, fov_dynamic_safeguards=True),
}


def _still(el):
    return 330.0, 310.0


def _burst(el):
    """Still, a 200 px/s move, a reversal at 2.0 s, then a stop at 3.0 s."""
    if el < 0.6:
        return 330.0, 310.0
    if el < 2.0:
        return 330.0 + 200.0 * (el - 0.6), 310.0
    if el < 3.0:
        return 330.0 + 200.0 * 1.4 - 200.0 * (el - 2.0), 310.0
    return 330.0 + 200.0 * 1.4 - 200.0, 310.0


PATHS = {"still": _still, "burst": _burst}
ADAPTIVE_CONFIGS = {k: v for k, v in CONFIGS.items() if k != "safeguards"}   # Dynamic Safeguards is Dynamic only


def _digest(values):
    h = hashlib.sha256()
    for v in values:
        h.update((repr(v) + ",").encode())
    return h.hexdigest()


def _run(mode, variant, path, fps, noise, cfg_kw):
    c = fs.make_cfg(mode, fov_dynamic_variant=variant, **cfg_kw)
    return fs.simulate(mode, PATHS[path], fps=fps, secs=4.5, cfg=c, noise=noise, seed=7)


def _digest_run(mode, variant, path, fps, noise, cfg_kw):
    tr = _run(mode, variant, path, fps, noise, cfg_kw)
    flat = []
    for i in range(len(tr.t)):
        flat += [tr.w[i], tr.h[i]]
    return _digest(flat)


def record_all(variants=("old", "new")):
    out = {}
    for variant in variants:
        for mode, configs in (("dynamic", CONFIGS), ("adaptive", ADAPTIVE_CONFIGS)):
            for name, kw in configs.items():
                for path in PATHS:
                    for kind, sigma in NOISES:
                        for fps in FPS:
                            key = f"{variant}/{name}/{path}/{kind}/{fps}"
                            if mode != "dynamic":
                                key = f"{mode}/{key}"
                            out[key] = _digest_run(mode, variant, path, fps, (kind, sigma), kw)
    return out


def write_golden(variant, path=_GOLDEN):
    """Run against the reference checkout (PYTHONPATH=<ref>/src:tests) and merge that variant's digests."""
    data = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    data.update(record_all((variant,)))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=0, sort_keys=True)


GOLD = json.load(open(_GOLDEN, encoding="utf-8")) if os.path.exists(_GOLDEN) else {}


@pytest.mark.parametrize("key", sorted(GOLD))
def test_trajectory_matches_the_reference_bit_for_bit(key):
    parts = key.split("/")
    mode = parts.pop(0) if len(parts) == 6 else "dynamic"
    variant, name, path, kind, fps = parts
    configs = CONFIGS if mode == "dynamic" else ADAPTIVE_CONFIGS
    assert _digest_run(mode, variant, path, int(fps), (kind, dict(NOISES)[kind]), configs[name]) == GOLD[key]


def test_the_golden_covers_every_scenario():
    per = len(PATHS) * len(NOISES) * len(FPS)
    assert len(GOLD) == 2 * (len(CONFIGS) + len(ADAPTIVE_CONFIGS)) * per


def test_old_and_new_really_differ_on_a_still_jittery_target():
    kw = CONFIGS["tight"]
    new = _run("dynamic", "new", "still", 60, ("white", 1.5), kw)
    old = _run("dynamic", "old", "still", 60, ("white", 1.5), kw)
    k = new.idx(3.0)
    assert min(new.w[k:]) < 0.5 * 150                       # New converges toward the 25 % minimum
    mean = lambda v: sum(v) / len(v)                         # noqa: E731
    assert mean(old.w[k:]) > mean(new.w[k:]) + 15.0         # Old stays visibly wider on detector noise


def test_adaptive_old_and_new_really_differ_on_a_jittery_target():
    """Old keeps the raw edge ratio and the plain FOV filter, so detector jitter moves the Adaptive FOV differently."""
    kw = ADAPTIVE_CONFIGS["tight"]
    new = _run("adaptive", "new", "still", 60, ("white", 1.5), kw)
    old = _run("adaptive", "old", "still", 60, ("white", 1.5), kw)
    assert new.w != old.w


@pytest.mark.parametrize("mode", ["fixed", "anchor"])
def test_other_modes_ignore_the_setting(mode):
    a = _run(mode, "new", "burst", 60, ("white", 1.5), {})
    b = _run(mode, "old", "burst", 60, ("white", 1.5), {})
    assert (a.w, a.h, a.cx, a.cy) == (b.w, b.h, b.cx, b.cy)


def test_the_default_is_new_and_a_missing_or_unknown_value_means_new():
    a = fs.simulate("dynamic", _burst, fps=60, secs=3.0, cfg=fs.make_cfg("dynamic"))
    b = fs.simulate("dynamic", _burst, fps=60, secs=3.0, cfg=fs.make_cfg("dynamic", fov_dynamic_variant="new"))
    c = fs.simulate("dynamic", _burst, fps=60, secs=3.0, cfg=fs.make_cfg("dynamic", fov_dynamic_variant="bogus"))
    assert a.w == b.w == c.w


def test_hysteresis_is_off_only_for_old_in_adaptive_and_dynamic():
    cases = {
        ("dynamic", "old"): False, ("dynamic", "new"): True, ("adaptive", "old"): False, ("adaptive", "new"): True,
        ("fixed", "old"): False, ("fixed", "new"): False, ("anchor", "old"): False, ("off", "old"): False,
    }
    from core import config as core_config
    from unittest import mock
    for (mode, variant), expect in cases.items():
        with mock.patch.object(core_config, "_get_screen_size", return_value=(1920, 1080)):
            cfg = core_config.Config()
        from core import fov_mode
        fov_mode.apply_mode(cfg, mode)
        cfg.fov_dynamic_variant = variant
        assert U.boundary_hysteresis_active(cfg) is expect, (mode, variant)
        assert U.fov_old_active(cfg) is (mode in ("adaptive", "dynamic") and variant == "old")


def test_tracker_keeps_the_original_per_frame_signals():
    """speed_frame_ema / edge_ratio_raw follow the 1f774e0 formulas; speed_ema / turn_ema keep their meaning."""
    tr = TargetTracker()
    nz = fs.Noise("white", 1.5, 5)
    prev_speed = prev_edge = None
    for i in range(240):
        t = fs.T0 + (i + 1) / 60.0
        a, b = nz.sample()
        box = [330 + a - 20, 310 + b - 40, 330 + a + 20, 310 + b + 40]
        edge = 0.3 + 0.01 * math.sin(i / 9.0)
        before = (tr.last_center, tr.last_update_t)
        tr.on_match(t, box, 0.85, edge_ratio=edge, same_target=i > 0)
        if i == 0:
            prev_speed, prev_edge = 0.0, edge
            assert tr.speed_frame_ema == 0.0 and tr.edge_ratio_raw == edge
            continue
        dt = t - before[1]
        step = math.hypot((tr.last_center[0] - before[0][0]) / dt, (tr.last_center[1] - before[0][1]) / dt)
        alpha = 1.0 - math.exp(-dt / 0.25)
        prev_speed += (step - prev_speed) * alpha
        a_e = 1.0 - math.exp(-dt / 0.12)
        prev_edge += (edge - prev_edge) * a_e
        assert tr.speed_frame_ema == pytest.approx(prev_speed, rel=1e-9, abs=1e-9)
        assert tr.edge_ratio_raw == pytest.approx(prev_edge, rel=1e-9, abs=1e-9)
    assert tr.speed_ema < tr.speed_frame_ema        # the noise floor takes the jitter out of the new signal


# ── config ────────────────────────────────────────────────────────────────────────────────────

def _config():
    from unittest import mock
    from core import config as core_config
    with mock.patch.object(core_config, "_get_screen_size", return_value=(1920, 1080)):
        return core_config.Config()


def test_config_default_roundtrip_and_json_path():
    cfg = _config()
    assert cfg.fov_dynamic_variant == "new"
    cfg.fov_dynamic_variant = "old"
    d = cfg.to_dict()
    assert d["aim"]["fov_reduce"]["dynamic_variant"] == "old"
    again = _config()
    again.from_dict(d)
    assert again.fov_dynamic_variant == "old"


def test_an_old_file_without_the_key_and_a_bad_value_load_as_new():
    from core.config import validate_config as core_config_validate
    cfg = _config()
    cfg.from_dict({"aim": {"fov_reduce": {"mode": "dynamic"}}})
    assert cfg.fov_dynamic_variant == "new"
    cfg.fov_dynamic_variant = "Bogus"
    core_config_validate(cfg)
    assert cfg.fov_dynamic_variant == "new"
    cfg.fov_dynamic_variant = "OLD"
    core_config_validate(cfg)
    assert cfg.fov_dynamic_variant == "old"


def test_the_setting_travels_with_aim_presets():
    from core import config_manager
    assert "fov_dynamic_variant" in config_manager._AIM_PRESET_FIELDS
