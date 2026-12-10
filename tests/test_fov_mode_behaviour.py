"""The four FOV modes side by side (Fixed / Adaptive / Dynamic / Anchor, plus Off) on the same synthetic traces.

What each mode is, pinned: Fixed and Off never move the centre or react to noise; Adaptive and Dynamic stay
crosshair-centred and size the radius from *different* signals (boundary distance vs movement); only Anchor owns a
centre.  Detector noise must not make Adaptive/Dynamic pulse or depend on the frame rate.  Deterministic, pure Python.
"""
import math

import pytest

import fov_sim as fs
from core import anchor_fov as af
from core.ai_loop_state import LoopState
from core.ai_loop_utils import compute_effective_fov
from core.target_tracking import TargetTracker, edge_ratio

FULL = 200.0
MIN_W = 100.0            # fov_min_size_pct 50 of 200


def width_stats(mode, path, secs=8.0, skip=3.0, **kw):
    tr = fs.simulate(mode, path, secs=secs, **kw)
    w = tr.w[tr.idx(skip):]
    return sum(w) / len(w), min(w), max(w)


# ── what each mode is ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["off", "fixed", "adaptive", "dynamic"])
def test_every_non_anchor_mode_is_permanently_crosshair_centred(mode):
    tr = fs.simulate(mode, fs.constant_velocity(120.0, x0=200.0), secs=4.0)
    assert set(tr.cx) == {fs.CROSS[0]} and set(tr.cy) == {fs.CROSS[1]}
    c = fs.make_cfg(mode)
    assert af.fov_center(c) == fs.CROSS and not af.anchor_fov_active(c)


def test_only_anchor_owns_a_centre_and_it_follows_the_target():
    tr = fs.simulate("anchor", fs.still(390.0, 300.0), secs=4.0, noise=("none", 0.0))
    assert abs(tr.cx[-1] - 390.0) < 0.5 and abs(tr.cy[-1] - 300.0) < 0.5
    c = fs.make_cfg("anchor")
    assert af.anchor_fov_active(c)


def test_off_keeps_the_configured_size_and_fixed_goes_to_the_minimum_size():
    off = width_stats("off", fs.still(330.0, 320.0))
    fixed = width_stats("fixed", fs.still(330.0, 320.0))
    assert off == (FULL, FULL, FULL)
    assert fixed == (MIN_W, MIN_W, MIN_W)


@pytest.mark.parametrize("noise", [("none", 0.0), ("white", 3.0), ("ar1", 3.0)])
@pytest.mark.parametrize("fps", [30, 144])
def test_fixed_ignores_noise_and_frame_rate(noise, fps):
    assert width_stats("fixed", fs.still(380.0, 300.0), fps=fps, noise=noise) == (MIN_W, MIN_W, MIN_W)


# ── Adaptive and Dynamic are different controllers ─────────────────────────────────────────────

def test_a_still_target_near_the_edge_expands_adaptive_but_not_dynamic():
    adaptive = width_stats("adaptive", fs.still(405.0, 320.0))[0]      # 85 % of the half-width
    dynamic = width_stats("dynamic", fs.still(405.0, 320.0))[0]
    assert adaptive > 180.0 and dynamic <= MIN_W + 3.0


def test_fast_movement_through_the_centre_expands_dynamic_but_not_adaptive():
    sweep = lambda el: (320.0 + 30.0 * math.sin(2 * math.pi * 1.6 * el), 320.0)    # 300 px/s peak, always central
    adaptive = width_stats("adaptive", sweep)[0]
    dynamic = width_stats("dynamic", sweep)[0]
    assert adaptive <= MIN_W + 3.0 and dynamic >= MIN_W + 15.0


def test_faster_movement_opens_dynamic_further():
    slow = lambda el: (320.0 + 30.0 * math.sin(2 * math.pi * 1.6 * el), 320.0)
    fast = lambda el: (320.0 + 60.0 * math.sin(2 * math.pi * 1.6 * el), 320.0)
    assert width_stats("dynamic", fast)[0] > width_stats("dynamic", slow)[0] + 20.0


def test_adaptive_and_dynamic_never_give_the_same_radius_on_distinct_inputs():
    paths = [fs.still(405.0, 320.0), lambda el: (320.0 + 60.0 * math.sin(2 * math.pi * 1.6 * el), 320.0)]
    for p in paths:
        a = fs.simulate("adaptive", p, secs=6.0).w
        d = fs.simulate("dynamic", p, secs=6.0).w
        assert max(abs(x - y) for x, y in zip(a, d)) > 10.0


# ── radius calculations ───────────────────────────────────────────────────────────────────────

def test_anchor_radius_is_small_near_the_crosshair_and_full_far_from_it():
    near = width_stats("anchor", fs.still(330.0, 320.0), noise=("none", 0.0))[0]
    far = width_stats("anchor", fs.still(415.0, 320.0), noise=("none", 0.0))[0]
    assert near == pytest.approx(MIN_W, abs=2.0) and far == pytest.approx(FULL, abs=2.0)


@pytest.mark.parametrize("mode", ["fixed", "adaptive", "dynamic", "anchor"])
def test_radius_changes_are_rate_limited_under_noise(mode):
    tr = fs.simulate(mode, fs.still(370.0, 320.0), secs=8.0, noise=("white", 2.0))
    bound = (FULL - MIN_W) / 0.3 / 60.0 + 1.5       # span / recovery time * dt (+ rounding)
    assert max(abs(tr.w[i + 1] - tr.w[i]) for i in range(len(tr.w) - 1)) <= bound


@pytest.mark.parametrize("fps", [30, 60, 144])
@pytest.mark.parametrize("sigma", [1.0, 2.0, 3.0])
@pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
def test_detector_noise_does_not_pulse_or_bias_a_centred_target(mode, fps, sigma):
    """A still, centred target must give the minimum radius whatever the frame rate: before the noise-aware tracker
    a Dynamic FOV read 1.5 px of jitter as 100-250 px/s and stayed open (and the amount depended on the FPS)."""
    mean, lo, hi = width_stats(mode, fs.still(330.0, 320.0), fps=fps, noise=("white", sigma))
    assert hi - lo <= 3.0 and mean == pytest.approx(MIN_W, abs=3.0)


@pytest.mark.parametrize("mode", ["adaptive", "anchor"])
def test_a_mid_fov_target_does_not_make_the_radius_pulse(mode):
    _, lo, hi = width_stats(mode, fs.still(370.0, 320.0), noise=("white", 1.5))
    assert hi - lo <= 4.0                                  # baseline: Adaptive 4, Anchor 13


# ── mode switching ────────────────────────────────────────────────────────────────────────────

def test_switching_between_adaptive_and_dynamic_mid_lock_does_not_jump():
    c = fs.make_cfg("adaptive")
    s = LoopState()
    s.tracker = TargetTracker()
    eff, widths = (FULL, FULL), []
    for i in range(480):
        t = fs.T0 + (i + 1) / 60.0
        if i == 240:
            c.fov_shrink_mode = "dynamic"
        b = [330 - 20, 320 - 40, 330 + 20, 320 + 40]
        sz = compute_effective_fov(c, s, t)
        eff = (float(sz[0]), float(sz[1]))
        s.tracker.on_match(t, b, 0.9, edge_ratio=edge_ratio(b, 320, 320, eff[0], eff[1], False), same_target=i > 0)
        s.locked_box = b
        widths.append(sz[0])
    assert max(abs(widths[i + 1] - widths[i]) for i in range(len(widths) - 1)) <= 6.0


def test_leaving_anchor_clears_its_state_and_the_crosshair_takes_the_centre_back():
    c = fs.make_cfg("anchor")
    s = LoopState()
    s.tracker = TargetTracker()
    b = [350, 280, 390, 360]
    for i in range(60):
        af.update_anchor_fov(c, s, [b], 320.0, 320.0, fs.REGION, fs.T0 + i / 60.0)
        s.tracker.on_match(fs.T0 + i / 60.0, b, 0.9, same_target=i > 0)
        s.locked_box = b
    assert c.afov_active and c.afov_diag is not None
    c.fov_shrink_mode = "adaptive"
    af.clear_anchor_fov(c, s)
    assert c.afov_active is False and c.afov_diag is None and af.fov_center(c) == fs.CROSS
    assert not s.afov.initialised
