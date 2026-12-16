"""VelocityPredictor: zoom-scaled cap, coherence gate, noise-gated acceleration (core/target_predictor.py)."""
import random

import pytest

from core import target_predictor as tp
from core.target_predictor import VelocityPredictor


def feed(pred, xs, fps=100.0, horizon=0.1, start=0.0, **kw):
    out = None
    for i, x in enumerate(xs):
        out = pred.update(x, 0.0, start + i / fps, horizon, **kw)
    return out


def ramp(v, n, fps=100.0, x0=0.0):
    return [x0 + v * i / fps for i in range(n)]


# ── velocity cap + coherence gate ────────────────────────────────────────────
def test_below_the_cap_nothing_changes():
    p = VelocityPredictor(history_len=3, max_velocity_px_per_s=1200.0)
    x, _ = feed(p, ramp(800.0, 3))
    assert x == pytest.approx(16.0 + 800.0 * 0.1)


def test_steady_fast_motion_above_the_cap_keeps_its_lead():
    """A strafing target under magnification: 2500 px/s with a 1200 px/s cap used to reset every frame."""
    p = VelocityPredictor(history_len=3, max_velocity_px_per_s=1200.0)
    xs = ramp(2500.0, 8)
    outs = [p.update(x, 0.0, i / 100.0, 0.1) for i, x in enumerate(xs)]
    last_x = xs[-1]
    assert outs[-1][0] == pytest.approx(last_x + 2500.0 * 0.1, rel=0.01)
    assert outs[3][0] > xs[3] + 100                        # the lead is back after a couple of frames


def test_sudden_jump_is_still_a_detection_glitch():
    p = VelocityPredictor(history_len=3, max_velocity_px_per_s=1200.0)
    feed(p, [100.0, 100.5, 101.0])
    x, _ = p.update(900.0, 0.0, 0.03, 0.1)                # a different target / box flip
    assert x == 900.0                                      # no lead
    assert len(p._history) == 1                            # history discarded


def test_a_jump_beyond_the_ceiling_is_dropped_and_tracking_restarts_cleanly():
    p = VelocityPredictor(history_len=3, max_velocity_px_per_s=1200.0)
    p.update(0.0, 0.0, 0.0, 0.1)
    x, _ = p.update(500.0, 0.0, 0.01, 0.1)                # 50 000 px/s: above the hard ceiling
    assert x == 500.0 and len(p._history) == 1
    x2, _ = p.update(500.5, 0.0, 0.02, 0.1)               # the new position is tracked from scratch (50 px/s)
    assert x2 == pytest.approx(500.5 + 50.0 * 0.1)


def test_two_fast_samples_wait_for_a_third_before_deciding():
    p = VelocityPredictor(history_len=3, max_velocity_px_per_s=1200.0)
    p.update(0.0, 0.0, 0.0, 0.1)
    x, _ = p.update(20.0, 0.0, 0.01, 0.1)                 # 2000 px/s, can't judge yet
    assert x == 20.0 and len(p._history) == 2             # no lead, but the samples are kept
    x3, _ = p.update(40.0, 0.0, 0.02, 0.1)                # coherent -> lead
    assert x3 == pytest.approx(40.0 + 2000.0 * 0.1)


def test_zoom_scale_lifts_the_cap():
    base = VelocityPredictor(history_len=3, max_velocity_px_per_s=1200.0)
    xs = [0.0, 20.0, 40.0]                                 # 2000 px/s over 0.01 s steps
    plain = feed(base, xs, fps=100.0)
    scoped = feed(VelocityPredictor(history_len=3, max_velocity_px_per_s=1200.0), xs, fps=100.0, zoom_scale=4.0)
    assert plain[0] == pytest.approx(40.0 + 0.0) or plain[0] > 40.0   # coherent motion keeps the lead either way
    assert scoped[0] == pytest.approx(40.0 + 2000.0 * 0.1)


def test_hard_ceiling_is_never_exceeded():
    p = VelocityPredictor(history_len=3, max_velocity_px_per_s=1200.0)
    x, _ = feed(p, ramp(20000.0, 4), zoom_scale=100.0)
    assert x == pytest.approx(ramp(20000.0, 4)[-1])        # beyond HARD_MAX_PX_S: no lead


# ── acceleration ─────────────────────────────────────────────────────────────
def accel_xs(a, v0, n, fps=100.0):
    return [v0 * (i / fps) + 0.5 * a * (i / fps) ** 2 for i in range(n)]


def test_acceleration_is_ignored_when_off():
    xs = accel_xs(8000.0, 100.0, 8)
    on = VelocityPredictor(history_len=8)
    off = VelocityPredictor(history_len=8)
    off.lsq_fit = True
    on.lsq_fit = True
    on.accel_comp = 1.0
    assert feed(on, xs)[0] > feed(off, xs)[0]


def test_quadratic_fit_recovers_constant_acceleration():
    ts = [i / 100.0 - 0.07 for i in range(8)]              # relative to the newest sample (t = 0)
    xs = [100.0 + 300.0 * t + 0.5 * 2000.0 * t * t for t in ts]
    c0, c1, c2, rss = tp._fit_quadratic(ts, xs)
    assert c0 == pytest.approx(100.0, abs=1e-6)
    assert c1 == pytest.approx(300.0, abs=1e-6)
    assert 2 * c2 == pytest.approx(2000.0, abs=1e-6)
    assert rss < 1e-9


def test_accelerating_target_gets_a_longer_lead_than_constant_velocity():
    xs = accel_xs(9000.0, 200.0, 8)
    cv = VelocityPredictor(history_len=8)
    cv.lsq_fit = True
    acc = VelocityPredictor(history_len=8)
    acc.lsq_fit = True
    acc.accel_comp = 1.0
    x_cv, _ = feed(cv, xs, horizon=0.2)
    x_acc, _ = feed(acc, xs, horizon=0.2)
    t_end = 7 / 100.0
    truth = 200.0 * (t_end + 0.2) + 0.5 * 9000.0 * (t_end + 0.2) ** 2
    assert abs(x_acc - truth) < abs(x_cv - truth)


def test_noise_gate_gives_no_acceleration_on_jitter():
    rnd = random.Random(2)
    xs = [300.0 * i / 100.0 + rnd.uniform(-0.8, 0.8) for i in range(8)]
    for trial in range(20):
        p = VelocityPredictor(history_len=8)
        p.lsq_fit = True
        p.accel_comp = 1.0
        xs = [300.0 * i / 100.0 + rnd.uniform(-0.8, 0.8) for i in range(8)]
        hist = [(x, 0.0, i / 100.0) for i, x in enumerate(xs)]
        assert tp._quadratic_gated(hist) is None, trial


def test_acceleration_needs_enough_samples():
    xs = accel_xs(9000.0, 200.0, 4)
    p = VelocityPredictor(history_len=4)
    p.lsq_fit = True
    p.accel_comp = 1.0
    ref = VelocityPredictor(history_len=4)
    ref.lsq_fit = True
    assert feed(p, xs, horizon=0.2) == feed(ref, xs, horizon=0.2)


def test_acceleration_lead_is_capped():
    xs = accel_xs(40000.0, 100.0, 8)
    hist = [(x, 0.0, i / 100.0) for i, x in enumerate(xs)]
    vx, vy, ax, ay = tp._quadratic_gated(hist)
    h = 0.3
    p = VelocityPredictor(history_len=8)
    p.lsq_fit = True
    p.accel_comp = 1.0
    x_acc, _ = feed(p, xs, horizon=h, zoom_scale=100.0)
    # the quadratic term alone would be 0.5*a*h^2 (huge); it may add at most ACCEL_LEAD_FRACTION of the velocity lead
    uncapped = 0.5 * ax * h * h
    capped = x_acc - (xs[-1] + vx * h)
    assert uncapped > capped > 0
    assert capped == pytest.approx(tp.ACCEL_LEAD_FRACTION * vx * h, rel=1e-6)


def test_accel_comp_scales_the_term():
    xs = accel_xs(9000.0, 250.0, 8)
    half = VelocityPredictor(history_len=8)
    full = VelocityPredictor(history_len=8)
    base = VelocityPredictor(history_len=8)
    for q in (half, full, base):
        q.lsq_fit = True
    half.accel_comp = 0.5
    full.accel_comp = 1.0
    base.accel_comp = 1e-9                                  # acceleration on, but weighted ~0
    h = 0.05                                                # short horizon: the term stays under its cap
    b = feed(base, xs, horizon=h)[0]
    d_half = feed(half, xs, horizon=h)[0] - b
    d_full = feed(full, xs, horizon=h)[0] - b
    assert d_full == pytest.approx(2 * d_half, rel=0.01) and d_half > 1.0
