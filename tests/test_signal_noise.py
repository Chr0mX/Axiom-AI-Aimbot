"""NoiseGate (core/signal_noise.py): robust noise scale, soft dead-zone, STILL/MOVING hysteresis."""
import math
import statistics as st

import pytest

import fov_sim as fs
from core import signal_noise as sn


def drive(gate, kind, sigma, fps, secs, v=0.0, seed=3, x0=300.0):
    nz = fs.Noise(kind, sigma, seed)
    dt = 1.0 / fps
    out = []
    for i in range(int(secs * fps)):
        tx = x0 + v * i * dt
        a, b = nz.sample()
        gate.update(tx + a, 300.0 + b, dt)
        out.append((gate.x - tx, gate.y - 300.0, gate.moving, gate.sigma))
    return out


def tail(out, secs, fps):
    return out[int(secs * fps):]


@pytest.mark.parametrize("fps", [30, 60, 144])
@pytest.mark.parametrize("kind", ["white", "quant"])
def test_stationary_noise_is_removed(fps, kind):
    out = tail(drive(sn.NoiseGate(), kind, 1.5, fps, 8.0), 2.5, fps)
    assert st.pstdev(o[0] for o in out) < 0.6            # raw input std 1.5 px
    assert st.pstdev(o[1] for o in out) < 0.6


def test_sigma_converges_to_the_detector_noise():
    for sigma in (0.8, 1.5, 3.0):
        out = drive(sn.NoiseGate(), "white", sigma, 60, 10.0)
        assert out[-1][3] == pytest.approx(sigma, rel=0.35)


def test_sigma_is_not_inflated_by_motion():
    g = sn.NoiseGate()
    drive(g, "white", 1.5, 60, 4.0)                      # learn on a still target
    before = g.sigma
    drive(g, "white", 1.5, 60, 3.0, v=250.0)             # then a fast move: never learned from
    assert g.sigma == pytest.approx(before, rel=0.1)       # only the few frames before MOVING is detected count


@pytest.mark.parametrize("v", [20.0, 50.0, 250.0])
def test_genuine_motion_has_no_bias_and_is_passed_through(v):
    out = tail(drive(sn.NoiseGate(), "white", 1.5, 60, 6.0, v=v), 3.0, 60)
    assert abs(st.mean(o[0] for o in out)) < 0.5         # no lag / bias once moving
    assert sum(o[2] for o in out) / len(out) > 0.95      # classified MOVING


@pytest.mark.parametrize("v", [5.0, 10.0])
def test_slow_drift_lags_by_at_most_a_couple_of_noise_sigmas(v):
    out = tail(drive(sn.NoiseGate(), "white", 1.5, 60, 8.0, v=v), 3.0, 60)
    worst = max(abs(o[0]) for o in out)
    assert worst < 4.0 * 1.5                             # bounded by the dead-zone + persistence limit


def test_onset_lag_from_rest_is_bounded():
    g = sn.NoiseGate()
    nz = fs.Noise("white", 1.5, 3)
    dt = 1 / 60
    for _ in range(240):
        a, b = nz.sample()
        g.update(300 + a, 300 + b, dt)
    worst = 0.0
    for i in range(120):
        tx = 300 + 20.0 * i * dt
        a, b = nz.sample()
        g.update(tx + a, 300 + b, dt)
        worst = max(worst, tx - g.x)
    assert worst < 6.5


def test_flick_or_new_target_passes_at_once():
    g = sn.NoiseGate()
    drive(g, "white", 1.0, 60, 3.0)
    g.update(300.0 + 80.0, 300.0, 1 / 60)                # 80 px jump
    assert g.moving and abs(g.x - 380.0) < 1.0


def test_output_is_continuous_when_motion_stops():
    g = sn.NoiseGate()
    nz = fs.Noise("white", 1.0, 5)
    dt = 1 / 60
    xs = []
    for i in range(240):                                 # move, then stand still
        tx = 300 + (250.0 * i * dt if i < 90 else 250.0 * 90 * dt)
        a, b = nz.sample()
        g.update(tx + a, 300 + b, dt)
        xs.append(g.x)
    steps = [abs(xs[i + 1] - xs[i]) for i in range(len(xs) - 1)]
    assert max(steps[100:]) < 3.0                        # no snap when it falls back to the hold value
    assert not g.moving                                  # and it did return to STILL


def test_no_chatter_on_steady_slow_drift():
    g = sn.NoiseGate()
    out = drive(g, "white", 1.5, 60, 12.0, v=8.0)
    flips = sum(1 for a, b in zip(out, out[1:]) if a[2] != b[2])
    assert flips <= 12                                   # not a state flip every few frames


def test_hold_never_deviates_more_than_the_persistence_limit_for_long():
    g = sn.NoiseGate()
    nz = fs.Noise("ar1", 1.5, 7)
    dt = 1 / 60
    run_dev = 0.0
    for i in range(1200):
        a, b = nz.sample()
        g.update(300 + a, 300 + b, dt)
        dev = math.hypot(g.x - (300 + a), g.y - (300 + b))
        run_dev = run_dev + dt if dev > sn.K_PERSIST * g.sigma * 2.2 + 1.0 else 0.0
        assert run_dev < 0.5


def test_reset_reseeds_at_the_next_sample():
    g = sn.NoiseGate()
    drive(g, "white", 1.5, 60, 2.0)
    g.reset()
    g.update(500.0, 400.0, 1 / 60)
    assert (g.x, g.y) == (500.0, 400.0) and not g.moving and g.sigma == g.sigma_init


@pytest.mark.parametrize("bad_dt", [0.0, -1.0, float("nan"), float("inf"), 5.0])
def test_bad_or_stalled_dt_never_corrupts(bad_dt):
    g = sn.NoiseGate()
    drive(g, "white", 1.5, 60, 2.0)
    g.update(310.0, 300.0, bad_dt)
    assert math.isfinite(g.x) and math.isfinite(g.y) and math.isfinite(g.sigma)
    drive(g, "white", 1.5, 60, 1.0)
    assert math.isfinite(g.x)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None])
def test_non_finite_samples_are_ignored(bad):
    g = sn.NoiseGate()
    drive(g, "white", 1.5, 60, 2.0)
    x, y = g.x, g.y
    g.update(bad, 300.0, 1 / 60)
    g.update(300.0, bad, 1 / 60)
    assert (g.x, g.y) == (x, y)


def test_scalar_gate_uses_only_the_first_component():
    g = sn.NoiseGate(dims=1, sigma_init=0.02, sigma_min=0.004, sigma_max=0.15, big_min=0.05)
    import random
    rnd = random.Random(1)
    out = []
    for _ in range(600):
        g.update(0.5 + rnd.gauss(0, 0.02), 123.0, 1 / 60)
        out.append(g.x)
    assert st.pstdev(out[120:]) < 0.008 and g.y == 0.0


def test_velocity_noise_floor_grows_with_frame_rate_and_sigma():
    f60 = sn.velocity_noise_floor(1.5, 1 / 60, 0.25)
    f144 = sn.velocity_noise_floor(1.5, 1 / 144, 0.25)
    assert f144 > f60 > 0.0
    assert sn.velocity_noise_floor(3.0, 1 / 60, 0.25) == pytest.approx(2 * f60)
    assert sn.velocity_noise_floor(0.0, 1 / 60, 0.25) == 0.0 and sn.velocity_noise_floor(1.0, 0.0, 0.25) == 0.0


def test_constants_keep_the_hysteresis_consistent():
    # the slowest speed that may leave MOVING must still be re-detected as motion by the still state's own
    # persistence rule only if it is well above it: exit speed < the speed whose hold lag reaches K_PERSIST
    v_exit = sn.K_OFF / sn.T_HOLD                         # px/s per px of sigma
    lag_at_exit = sn.K_HOLD + v_exit * sn.TAU_STILL       # in sigma
    assert sn.K_OFF < sn.K_PERSIST and sn.K_HOLD < sn.K_PERSIST
    assert lag_at_exit < sn.K_BIG
