"""TargetTracker speed / direction / edge signals under detector noise (they feed the Dynamic and Adaptive FOV).

Per-frame finite differences of a jittery box scale with 1/dt, so a still target used to read ~100 px/s at 60 FPS and
~260 px/s at 144 FPS (and random directions); now the speed is a windowed displacement minus the estimated noise
floor, the direction change is gated against that floor, and the edge ratio goes through a scalar noise gate.
"""
import math
import random

import pytest

import fov_sim as fs
from core.target_tracking import TargetTracker


def feed(tr, path, fps, secs, noise=("white", 1.5), er=lambda el: 0.2, seed=3, t0=fs.T0):
    nz = fs.Noise(noise[0], noise[1], seed)
    t = t0
    for i in range(int(secs * fps)):
        t = t0 + (i + 1) / fps
        el = (i + 1) / fps
        x, y = path(el)
        a, b = nz.sample()
        tr.on_match(t, [x + a - 20, y + b - 40, x + a + 20, y + b + 40], 0.9, edge_ratio=er(el), same_target=i > 0)
    return t


@pytest.mark.parametrize("fps", [30, 60, 144, 240])
@pytest.mark.parametrize("sigma", [1.0, 2.0, 3.0])
def test_a_still_box_reads_as_still_at_any_frame_rate(fps, sigma):
    tr = TargetTracker()
    feed(tr, fs.still(380.0, 300.0), fps, 6.0, noise=("white", sigma))
    assert tr.speed_ema < 30.0 and tr.turn_w_ema < 0.05


def test_the_old_per_frame_speed_was_frame_rate_dependent_and_this_is_not():
    speeds = {}
    for fps in (30, 144):
        tr = TargetTracker()
        feed(tr, fs.still(380.0, 300.0), fps, 6.0, noise=("white", 1.5))
        speeds[fps] = tr.speed_ema
    assert abs(speeds[30] - speeds[144]) < 15.0
    # the per-frame EMA of |step| (what speed_ema used to be) differs by > 2x between these two rates
    raw = {}
    for fps in (30, 144):
        nz = fs.Noise("white", 1.5, 3)
        prev, e = None, 0.0
        for i in range(6 * fps):
            a, b = nz.sample()
            if prev is not None:
                e += (math.hypot(a - prev[0], b - prev[1]) * fps - e) * (1 - math.exp(-1 / fps / 0.25))
            prev = (a, b)
        raw[fps] = e
    assert raw[144] > 2.0 * raw[30]


@pytest.mark.parametrize("fps", [30, 60, 144])
@pytest.mark.parametrize("v", [100.0, 200.0, 400.0])
def test_real_speed_is_measured_within_a_few_percent_plus_the_noise_floor(fps, v):
    tr = TargetTracker()
    feed(tr, fs.constant_velocity(v, x0=100.0), fps, 1.6, noise=("white", 1.5))
    assert tr.speed_ema == pytest.approx(v, rel=0.12, abs=30.0)


def test_noise_free_motion_is_measured_exactly():
    tr = TargetTracker()
    feed(tr, fs.constant_velocity(200.0, x0=100.0), 60, 2.5, noise=("none", 0.0))
    assert tr.speed_ema == pytest.approx(200.0, rel=0.03)


@pytest.mark.parametrize("fps", [30, 60, 144])
def test_a_reversal_raises_the_direction_signal_but_noise_does_not(fps):
    """Peak direction-change signal after a 250 px/s reversal: 0.38-0.50 with the per-frame code, ~0.2-0.36 now
    (the window lags a reversal by ~50 ms) but the same at every frame rate."""
    tr = TargetTracker()
    peak = 0.0
    nz = fs.Noise("white", 1.0, 3)
    path = fs.reversal(250.0, x0=250.0, t_turn=1.5)
    for i in range(int(2.6 * fps)):
        el = (i + 1) / fps
        x, y = path(el)
        a, b = nz.sample()
        tr.on_match(fs.T0 + el, [x + a - 20, y + b - 40, x + a + 20, y + b + 40], 0.9, edge_ratio=0.2, same_target=i > 0)
        if el > 1.5:
            peak = max(peak, tr.turn_w_ema)
    assert peak > 0.15
    quiet = TargetTracker()
    feed(quiet, fs.constant_velocity(250.0, x0=100.0), fps, 2.0, noise=("white", 1.0))
    assert quiet.turn_w_ema < 0.05


def test_a_steady_move_has_no_turn_even_with_noise_at_high_frame_rate():
    tr = TargetTracker()
    feed(tr, fs.constant_velocity(150.0, x0=100.0), 144, 3.0, noise=("white", 2.0))
    assert tr.turn_w_ema < 0.08


@pytest.mark.parametrize("sigma", [1.0, 2.0])
def test_the_edge_ratio_stops_following_detector_jitter_but_follows_real_approach(sigma):
    rnd = random.Random(2)
    tr = TargetTracker()
    nz_sigma = 0.015 * sigma
    vals = []
    t = fs.T0
    for i in range(480):
        t = fs.T0 + (i + 1) / 60.0
        tr.on_match(t, [350, 280, 390, 360], 0.9, edge_ratio=0.4 + rnd.gauss(0.0, nz_sigma), same_target=i > 0)
        vals.append(tr.edge_ratio)
    tail = vals[180:]
    assert max(tail) - min(tail) < 2.0 * nz_sigma          # raw EMA of the same input swings by ~2.5 sigma
    # a real approach 0.2 -> 0.8 over 2 s is followed with a small lag
    tr2 = TargetTracker()
    for i in range(240):
        el = (i + 1) / 60.0
        er = 0.2 + 0.3 * min(el, 2.0)
        tr2.on_match(fs.T0 + el, [350, 280, 390, 360], 0.9, edge_ratio=er + rnd.gauss(0.0, nz_sigma), same_target=i > 0)
    assert tr2.edge_ratio == pytest.approx(0.8, abs=0.08)


def test_pos_sigma_converges_to_the_detector_noise():
    tr = TargetTracker()
    feed(tr, fs.still(380.0, 300.0), 60, 10.0, noise=("white", 2.5))
    assert tr.pos_sigma == pytest.approx(2.5, rel=0.4)


def test_a_new_lock_forgets_the_old_window_and_noise_state():
    tr = TargetTracker()
    feed(tr, fs.constant_velocity(300.0, x0=100.0), 60, 1.5)
    assert tr.speed_ema > 150.0
    tr.on_match(fs.T0 + 5.0, [600, 100, 640, 180], 0.9, edge_ratio=0.5, same_target=False)
    assert tr.speed_ema == 0.0 and tr.turn_w_ema == 0.0
    t = fs.T0 + 5.0
    for i in range(60):                                    # the new target stands still: no speed carried over
        t += 1 / 60.0
        tr.on_match(t, [600, 100, 640, 180], 0.9, edge_ratio=0.5, same_target=True)
    assert tr.speed_ema < 5.0


def test_a_gap_does_not_leave_a_window_spanning_the_lost_time():
    tr = TargetTracker()
    t = feed(tr, fs.still(300.0, 300.0), 60, 2.0, noise=("none", 0.0))
    for _ in range(30):
        t += 1 / 60.0
        tr.on_miss(t)
    t += 1 / 60.0
    tr.on_match(t, [480, 280, 520, 360], 0.9, edge_ratio=0.3, same_target=True)     # reappears 200 px away
    assert tr.speed_ema < 60.0                             # not a 200 px jump over a 0.1 s window
