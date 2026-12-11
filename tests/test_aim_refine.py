"""core/aim_refine.py: aim refinements for the Adaptive and Dynamic FOV modes.

Everything here is synthetic (seeded noise, an injected clock, a pure-delay plant) -- no gameplay data.  The
properties pinned are the ones the design relies on:

* every switch off, or any FOV mode other than Adaptive/Dynamic (Fixed, Off, Anchor), reaches none of it;
* each estimator does what it claims on a trace where the answer is known (jitter removed, motion not lagged);
* the overshoot guard removes ringing in a delayed loop without a lag penalty in the no-delay case;
* through ``process_aiming`` the moves are bit-identical to the old code with the switches off and in Fixed/Anchor.
"""
import math
import random
import sys
import types
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import pytest

import core.aim_refine as R
from core.inference import PIDController
from core.target_predictor import VelocityPredictor


def _cfg(mode="adaptive", enabled=True, **kw):
    base = dict(fov_reduce_on_target_enabled=enabled, fov_shrink_mode=mode)
    base.update(kw)
    return NS(**base)


def _params(**kw):
    c = NS(refine_guard_enabled=False, refine_point_enabled=False, refine_stabilise_mode='off',
           refine_vlead_mode='off', refine_band_enabled=False, refine_diag_enabled=False)
    for k, v in kw.items():
        setattr(c, k, v)
    return R.Params(c)


# ===========================================================================================================
# Gating: Fixed / Off / Anchor never enter, defaults are inert
# ===========================================================================================================
class TestGating:
    def test_nothing_on_is_inactive_in_every_mode(self):
        for mode in ("fixed", "adaptive", "dynamic", "anchor"):
            assert R.active_params(_cfg(mode)) is None

    @pytest.mark.parametrize("mode", ["fixed", "anchor"])
    def test_switches_on_but_wrong_mode_is_inactive(self, mode):
        c = _cfg(mode, refine_guard_enabled=True, refine_band_enabled=True, refine_point_enabled=True,
                 refine_stabilise_mode='gate', refine_vlead_mode='kalman', refine_diag_enabled=True)
        assert R.active_params(c) is None
        assert R.mode_allows(c) is False

    def test_off_mode_is_inactive(self):
        c = _cfg("adaptive", enabled=False, refine_guard_enabled=True)
        assert R.active_params(c) is None

    @pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
    def test_adaptive_and_dynamic_are_active(self, mode):
        c = _cfg(mode, refine_band_enabled=True)
        p = R.active_params(c)
        assert p is not None and p.band is True and p.guard is False

    def test_a_mock_config_switches_nothing_on(self):
        # MagicMock attributes are truthy; strict `is True` / string-whitelist reads must ignore them
        assert R.active_params(MagicMock()) is None

    def test_odd_values_fall_back_to_defaults(self):
        p = _params(refine_stabilise_mode=7, refine_vlead_mode="nope", refine_guard_comp_pct="x",
                    refine_guard_latency_ms=float("nan"))
        assert p.stab == 'off' and p.vlead == 'off'
        assert p.comp == pytest.approx(0.6) and p.latency_s == 0.0
        assert p.any() is False

    def test_knobs_are_clamped(self):
        p = _params(refine_guard_comp_pct=500, refine_guard_latency_ms=-3)
        assert p.comp == 1.0 and p.latency_s == 0.0
        p = _params(refine_guard_comp_pct=-5, refine_guard_latency_ms=9999)
        assert p.comp == 0.0 and p.latency_s == pytest.approx(0.2)

    def test_a_string_flag_does_not_count_as_true(self):
        assert _params(refine_band_enabled="yes").band is False
        assert _params(refine_band_enabled=1).band is False

    def test_activate_creates_and_drops_the_state(self):
        st = NS(am=None)
        c = _cfg("adaptive", refine_band_enabled=True)
        am = R.activate(c, st)
        assert am is st.am and isinstance(am, R.AimRefineState) and am.p.band
        assert R.activate(c, st) is am                     # same object while it stays active
        c.refine_band_enabled = False
        assert R.activate(c, st) is None and st.am is None
        c.refine_band_enabled = True
        c.fov_shrink_mode = "fixed"
        assert R.activate(c, st) is None and st.am is None  # a mode change drops the state at once

    def test_activate_with_a_state_that_has_no_slot(self):
        assert R.activate(_cfg("adaptive"), object()) is None


# ===========================================================================================================
# Config: defaults, persistence, validation
# ===========================================================================================================
def _real_config():
    with patch("core.config._get_screen_size", return_value=(1920, 1080)):
        from core.config import Config
        return Config()


class TestConfig:
    def test_defaults_are_all_off(self):
        c = _real_config()
        assert (c.refine_guard_enabled, c.refine_point_enabled, c.refine_band_enabled, c.refine_diag_enabled) \
            == (False, False, False, False)
        assert (c.refine_stabilise_mode, c.refine_vlead_mode) == ('off', 'off')
        assert (c.refine_guard_comp_pct, c.refine_guard_latency_ms) == (60, 0)
        assert c.aim_refine_stats == {} and c.aim_refine_stats_t == 0.0
        assert R.active_params(c) is None

    def test_round_trip(self):
        c = _real_config()
        c.refine_guard_enabled = True
        c.refine_guard_comp_pct = 75
        c.refine_guard_latency_ms = 40
        c.refine_point_enabled = True
        c.refine_stabilise_mode = 'one_euro'
        c.refine_vlead_mode = 'kalman'
        c.refine_band_enabled = True
        c.refine_diag_enabled = True
        d = c.to_dict()
        assert d['tracking']['refine']['guard']['comp_pct'] == 75
        assert d['tracking']['refine']['stabilise_mode'] == 'one_euro'
        c2 = _real_config()
        c2.from_dict(d)
        for k in ('refine_guard_enabled', 'refine_guard_comp_pct', 'refine_guard_latency_ms',
                  'refine_point_enabled', 'refine_stabilise_mode', 'refine_vlead_mode',
                  'refine_band_enabled', 'refine_diag_enabled'):
            assert getattr(c2, k) == getattr(c, k), k

    def test_an_old_file_without_the_keys_keeps_the_defaults(self):
        c = _real_config()
        c.from_dict({"config_version": 3, "aim": {"fov_size": 300}})
        assert c.refine_guard_enabled is False and c.refine_stabilise_mode == 'off'

    def test_validator_clamps_and_whitelists(self):
        from core.config import _validate_refine
        c = _real_config()
        c.refine_guard_comp_pct = 900
        c.refine_guard_latency_ms = -4
        c.refine_stabilise_mode = 'banana'
        c.refine_vlead_mode = 3
        c.refine_band_enabled = 1
        _validate_refine(c)
        assert (c.refine_guard_comp_pct, c.refine_guard_latency_ms) == (100, 0)
        assert (c.refine_stabilise_mode, c.refine_vlead_mode) == ('off', 'off')
        assert c.refine_band_enabled is True

    def test_validator_survives_non_finite_numbers(self):
        from core.config import _validate_refine
        c = _real_config()
        c.refine_guard_comp_pct = float("nan")
        c.refine_guard_latency_ms = float("inf")
        _validate_refine(c)
        assert 0 <= c.refine_guard_comp_pct <= 100 and 0 <= c.refine_guard_latency_ms <= 200

    def test_fields_travel_in_an_aim_preset(self):
        # tracking.* is aim-preset eligible: the whole refine block moves with a preset
        from core.config_manager import _AIM_PRESET_FIELDS
        for k in ('refine_guard_enabled', 'refine_stabilise_mode', 'refine_vlead_mode', 'refine_band_enabled'):
            assert k in _AIM_PRESET_FIELDS


# ===========================================================================================================
# Item 1: aim-point noise and stabilisation
# ===========================================================================================================
def _rms(xs):
    return math.sqrt(sum(v * v for v in xs) / len(xs))


class TestStabilise:
    def _run(self, mode, trace, sigma=1.3, seed=3, dt=1 / 60):
        rnd = random.Random(seed)
        st = R.AimRefineState()
        st.p = _params(refine_stabilise_mode=mode)
        st.frame_dt = dt
        out = []
        for i, (x, y) in enumerate(trace):
            st.frame_dt = dt if i else 0.0
            out.append(st.stabilise(x + rnd.gauss(0, sigma), y + rnd.gauss(0, sigma)))
        return out

    def test_off_is_the_identity(self):
        st = R.AimRefineState()
        st.p = _params()
        assert st.stabilise(10.5, -3.25) == (10.5, -3.25)

    def test_gate_removes_still_jitter(self):
        out = self._run('gate', [(500.0, 300.0)] * 400)
        tail = out[100:]
        assert _rms([x - 500.0 for x, _ in tail]) < 0.6 * 1.3
        assert _rms([y - 300.0 for _, y in tail]) < 0.6 * 1.3

    def test_gate_does_not_lag_a_ramp(self):
        trace = [(500.0 + 3.0 * i, 300.0 - 2.0 * i) for i in range(300)]
        out = self._run('gate', trace, sigma=0.8)
        bias = sum((o[0] - t[0]) for o, t in zip(out[120:], trace[120:])) / len(out[120:])
        assert abs(bias) < 0.5

    def test_gate_follows_a_reversal(self):
        trace = [(500.0 + 4.0 * i, 300.0) for i in range(120)] + [(500.0 + 4.0 * 120 - 4.0 * i, 300.0) for i in range(120)]
        out = self._run('gate', trace, sigma=0.8)
        err = [abs(o[0] - t[0]) for o, t in zip(out[160:], trace[160:])]
        assert max(err) < 6.0

    def test_one_euro_reduces_still_jitter_and_converges(self):
        out = self._run('one_euro', [(500.0, 300.0)] * 400)
        tail = out[100:]
        assert _rms([x - 500.0 for x, _ in tail]) < 1.3

    def test_one_euro_ignores_non_finite_input(self):
        e = R.OneEuro()
        e.update(10.0, 10.0, 0.016, 1.0, 1.0)
        assert e.update(float("nan"), 3.0, 0.016, 1.0, 1.0) == (10.0, 10.0)

    def test_a_stalled_dt_reseeds_instead_of_integrating(self):
        e = R.OneEuro()
        e.update(0.0, 0.0, 0.016, 1.0, 1.0)
        assert e.update(100.0, 100.0, 5.0, 1.0, 1.0) == (100.0, 100.0)

    def test_noise_scale_tracks_the_jitter_and_not_the_motion(self):
        rnd = random.Random(1)
        n = R.AimNoise()
        for i in range(600):
            n.update(500.0 + rnd.gauss(0, 2.0), 300.0 + rnd.gauss(0, 1.0), 1 / 60)
        assert 1.2 < n.sx < 3.2 and 0.5 < n.sy < 1.8
        sx_before = n.sx
        for i in range(60):                                   # a flick: moving, must not inflate sigma
            n.update(500.0 + 25.0 * i, 300.0, 1 / 60)
        assert n.sx < 1.6 * sx_before + 0.5

    def test_noise_reset_takes_the_tracker_hint(self):
        n = R.AimNoise()
        n.reset(3.0)
        assert n.sx == pytest.approx(3.0)
        n.reset(float("nan"))
        assert n.sx == pytest.approx(1.5)

    def test_floor_keeps_the_scale_positive(self):
        n = R.AimNoise()
        n.reset()
        for _ in range(500):
            n.update(10.0, 10.0, 1 / 60)                       # a perfectly still point
        assert n.sx >= 0.3 and n.sy >= 0.3


# ===========================================================================================================
# Item 4: target-point consistency
# ===========================================================================================================
class TestPoint:
    BOX = [100.0, 200.0, 140.0, 300.0]                         # 40 x 100

    def _pt(self, box, aim_part='head', ratio=0.26, cfg=None, conf=0.9, now=1.0, dt=1 / 60, new=True, st=None):
        st = st or R.PointState()
        c = cfg or NS()
        return st, R.refine_point(st, box, aim_part, ratio, c, conf, now, dt, new)

    def test_aim_fraction_matches_the_documented_parts(self):
        assert R.aim_fraction('head', 0.26, 30) == pytest.approx(0.13)
        assert R.aim_fraction('body', 0.26, 30) == pytest.approx(0.63)
        assert R.aim_fraction('custom', 0.26, 30) == pytest.approx(0.30)
        assert R.aim_fraction('center', 0.26, 50) == pytest.approx(0.50)

    @pytest.mark.parametrize("part,ratio,pct", [("head", 0.26, 30), ("body", 0.26, 30), ("custom", 0.26, 35)])
    def test_neutral_equivalence_with_the_unrefined_target(self, part, ratio, pct):
        cfg = NS(aim_custom_y_pct=pct)
        _, (x, y) = self._pt(self.BOX, part, ratio, cfg)
        h = self.BOX[3] - self.BOX[1]
        assert x == pytest.approx(120.0)
        assert y == pytest.approx(self.BOX[1] + h * R.aim_fraction(part, ratio, pct), abs=1e-9)

    def test_offsets_are_applied_like_the_raw_code(self):
        cfg = NS(aim_custom_y_pct=50, aim_x_offset_frac=0.1, aim_y_offset_frac=0.05)
        _, (x, y) = self._pt(self.BOX, 'custom', 0.26, cfg)
        assert x == pytest.approx(120.0 + 4.0)
        assert y == pytest.approx(250.0 + 5.0)

    def test_unusable_boxes_return_none(self):
        for bad in ([0, 0, 0, 10], [0, 10, 10, 10], [1, 2, 3], None, [float("nan"), 0, 5, 5]):
            assert self._pt(bad)[1] is None

    def test_head_with_the_adaptive_ratio_is_height_invariant_like_the_raw_code(self):
        # ratio ~ 1/h in the unclamped band, so y = y1 + const: the refinement must not add height jitter to it
        rnd = random.Random(5)
        cfg = NS(aim_adaptive_ratio_enabled=True, aim_adaptive_ratio_ref_h=80.0)
        st = R.PointState()
        ys = []
        for i in range(300):
            h = 100.0 + rnd.gauss(0, 6.0)
            box = [100.0, 200.0, 140.0, 200.0 + h]
            ys.append(R.refine_point(st, box, 'head', 0.26, cfg, 0.9, 1.0 + i / 60, 1 / 60, i == 0)[1])
        assert max(ys) - min(ys) < 1e-9
        assert ys[0] == pytest.approx(200.0 + 0.26 * 80.0 * 0.5)

    def test_steady_confident_upright_boxes_give_exactly_the_raw_point(self, sent_moves):
        from core.ai_aiming import calculate_aim_target
        rnd = random.Random(7)
        for part in ("head", "body", "custom"):
            for adaptive in (False, True):
                cfg = NS(aim_adaptive_ratio_enabled=adaptive, aim_adaptive_ratio_ref_h=80.0, aim_custom_y_pct=35,
                         aim_posture_aware_enabled=True, aim_crouch_aspect_threshold=1.2,
                         aim_x_offset_frac=0.02, aim_y_offset_frac=-0.03)
                st = R.PointState()
                for i in range(120):
                    h = max(20.0, 100.0 + rnd.gauss(0, 8.0))
                    box = [100.0 + rnd.gauss(0, 1.0), 200.0 + rnd.gauss(0, 1.0), 140.0, 200.0 + h]
                    box[2] = box[0] + 40.0
                    got = R.refine_point(st, box, part, 0.26, cfg, 0.9, 1.0 + i / 60, 1 / 60, i == 0)
                    assert got == pytest.approx(calculate_aim_target(box, part, 0.26, cfg), abs=1e-9), (part, adaptive, i)

    def test_posture_does_not_flip_on_threshold_jitter(self):
        cfg = NS(aim_posture_aware_enabled=True, aim_crouch_aspect_threshold=1.2, aim_custom_y_pct=30)
        st = R.PointState()
        rnd = random.Random(2)
        flips, last = 0, None
        for i in range(400):
            aspect = 1.2 + rnd.uniform(-0.04, 0.04)                 # inside the +-6 % band
            box = [100.0, 200.0, 100.0 + 100.0 * aspect, 300.0]
            R.refine_point(st, box, 'custom', 0.26, cfg, 0.9, 1.0 + i / 60, 1 / 60, i == 0)
            if last is not None and st.crouched != last:
                flips += 1
            last = st.crouched
        assert flips == 0

    def test_posture_follows_a_real_change_after_the_dwell(self):
        cfg = NS(aim_posture_aware_enabled=True, aim_crouch_aspect_threshold=1.2, aim_custom_y_pct=30)
        st = R.PointState()
        t = 1.0
        R.refine_point(st, [100, 200, 140, 300], 'custom', 0.26, cfg, 0.9, t, 1 / 60, True)
        assert st.crouched is False
        wide = [100, 200, 100 + 100 * 1.5, 300]                     # well past the band
        for i in range(60):
            t += 1 / 60
            R.refine_point(st, wide, 'custom', 0.26, cfg, 0.9, t, 1 / 60, False)
        assert st.crouched is True and st.w > 0.9

    def test_dwell_ignores_a_single_frame_excursion(self):
        cfg = NS(aim_posture_aware_enabled=True, aim_crouch_aspect_threshold=1.2, aim_custom_y_pct=30)
        st = R.PointState()
        t = 1.0
        R.refine_point(st, [100, 200, 140, 300], 'custom', 0.26, cfg, 0.9, t, 1 / 60, True)
        t += 1 / 60
        R.refine_point(st, [100, 200, 250, 300], 'custom', 0.26, cfg, 0.9, t, 1 / 60, False)
        for _ in range(30):
            t += 1 / 60
            R.refine_point(st, [100, 200, 140, 300], 'custom', 0.26, cfg, 0.9, t, 1 / 60, False)
        assert st.crouched is False

    def test_low_confidence_pulls_toward_centre_mass_but_not_past_the_cap(self):
        cfg = NS(aim_custom_y_pct=20)
        _, hi = self._pt(self.BOX, 'custom', 0.26, cfg, conf=0.9)
        _, lo = self._pt(self.BOX, 'custom', 0.26, cfg, conf=0.05)
        centre = 250.0
        assert hi[1] < lo[1] <= centre
        assert lo[1] - hi[1] <= R.LOWCONF_MAX * (centre - hi[1]) + 1e-9

    def test_a_stalled_dt_takes_the_raw_posture_rule(self):
        cfg = NS(aim_posture_aware_enabled=True, aim_crouch_aspect_threshold=1.2, aim_custom_y_pct=30)
        st = R.PointState()
        R.refine_point(st, [100, 200, 140, 300], 'custom', 0.26, cfg, 0.9, 1.0, 1 / 60, True)
        assert st.crouched is False
        R.refine_point(st, [100, 200, 250, 300], 'custom', 0.26, cfg, 0.9, 9.0, 8.0, False)
        assert st.crouched is True and st.w == 1.0


# ===========================================================================================================
# Item 3: vertical band
# ===========================================================================================================
class TestBand:
    def test_passes_everything_while_the_target_moves(self):
        b = R.VerticalBand()
        for e in (12.0, -7.0, 3.0, -0.2):
            out = b.apply(e, 1.3, 100.0, True, 1 / 60)
        assert out == pytest.approx(-0.2)

    def test_holds_small_still_errors_and_passes_large_ones_with_the_band_removed(self):
        b = R.VerticalBand()
        for _ in range(60):
            out = b.apply(1.0, 1.3, 100.0, False, 1 / 60)
        assert out == 0.0 and b.inside is True
        out = b.apply(20.0, 1.3, 100.0, False, 1 / 60)
        assert 20.0 - 2.0 * 1.3 - 1.0 < out < 20.0                      # continuous: |e| - delta, no jump to e

    def test_is_continuous_at_the_edge(self):
        b = R.VerticalBand()
        for _ in range(120):
            b.apply(0.0, 1.3, 100.0, False, 1 / 60)
        d = b.delta
        # crossing d_hi switches the hold level to d_lo, but delta only glides there (BAND_TAU_S): the output steps
        # by at most that first glide, never by the width of the band
        step = R._alpha(1 / 60, R.BAND_TAU_S) * (R.BAND_K_HI - R.BAND_K_LO) * 1.3
        assert b.apply(d + 0.01, 1.3, 100.0, False, 1 / 60) <= step + 0.02

    def test_never_wider_than_a_share_of_the_box(self):
        b = R.VerticalBand()
        for _ in range(120):
            out = b.apply(50.0, 6.0, 40.0, False, 1 / 60)                # sigma 6 would give 12 px; the cap is 2.4
        assert b.delta <= R.BAND_MAX_BOX_FRAC * 40.0 + 1e-6
        assert out > 40.0

    def test_hysteresis_between_hi_and_lo(self):
        b = R.VerticalBand()
        for _ in range(120):
            b.apply(0.0, 1.0, 100.0, False, 1 / 60)
        b.apply(R.BAND_K_HI * 1.0 + 0.5, 1.0, 100.0, False, 1 / 60)      # leaves the band -> engaged
        assert b.engaged is True
        b.apply(R.BAND_K_LO * 1.0 + 0.1, 1.0, 100.0, False, 1 / 60)      # still above the (lower) release level
        assert b.engaged is True
        b.apply(0.2, 1.0, 100.0, False, 1 / 60)
        assert b.engaged is False

    def test_sign_is_preserved(self):
        b = R.VerticalBand()
        for _ in range(60):
            b.apply(0.0, 1.0, 100.0, False, 1 / 60)
        assert b.apply(-9.0, 1.0, 100.0, False, 1 / 60) < 0.0

    def test_non_finite_error_is_returned_untouched(self):
        b = R.VerticalBand()
        assert math.isnan(b.apply(float("nan"), 1.0, 100.0, False, 1 / 60))

    def test_reduces_the_rms_of_a_still_error(self):
        rnd = random.Random(9)
        b = R.VerticalBand()
        raw, out = [], []
        for i in range(600):
            e = rnd.gauss(0, 1.3)
            raw.append(e)
            out.append(b.apply(e, 1.3, 100.0, False, 1 / 60))
        assert _rms(out[100:]) < 0.6 * _rms(raw[100:])
        assert b.inside_ema > 0.4


# ===========================================================================================================
# Item 2: vertical lead
# ===========================================================================================================
def _history(vy, n=6, noise=0.0, seed=0, dt=1 / 60):
    rnd = random.Random(seed)
    return [(0.0, 100.0 + vy * i * dt + rnd.gauss(0, noise), i * dt) for i in range(n)]


class TestVerticalLead:
    def test_velocity_se_endpoint_and_lsq(self):
        h = _history(0.0, n=6)
        se_end = R.velocity_se(h, 1.3, lsq=False)
        se_lsq = R.velocity_se(h, 1.3, lsq=True)
        assert se_end == pytest.approx(math.sqrt(2.0) * 1.3 / (5 / 60))
        assert se_lsq < se_end                                      # the full fit is the tighter estimator
        assert R.velocity_se(h[:1], 1.3, True) == 0.0
        assert R.velocity_se(h, 0.0, True) == 0.0

    def test_shrink_removes_noise_lead_and_keeps_real_lead(self):
        se = 1.5 * R.velocity_se(_history(0.0), 1.3, lsq=True)
        horizon = 0.1
        noise_lead = 0.4 * se * horizon
        real_lead = 600.0 * horizon
        assert R.shrink_factor(noise_lead, horizon, se) == 0.0
        assert R.shrink_factor(real_lead, horizon, se) > 0.99
        assert R.shrink_factor(-real_lead, horizon, se) == pytest.approx(R.shrink_factor(real_lead, horizon, se))

    def test_shrink_is_monotone_in_the_lead(self):
        se = 80.0
        fs = [R.shrink_factor(v * 0.1, 0.1, se) for v in (0, 50, 100, 200, 400, 800)]
        assert fs == sorted(fs)
        assert fs[0] == 0.0 and fs[-1] < 1.0

    def test_shrink_edge_cases_are_neutral(self):
        assert R.shrink_factor(5.0, 0.0, 10.0) == 1.0
        assert R.shrink_factor(5.0, 0.1, 0.0) == 1.0
        assert R.shrink_factor(float("nan"), 0.1, 10.0) == 1.0

    def test_kalman_tracks_a_constant_velocity(self):
        kf = R.VerticalKalman()
        rnd = random.Random(4)
        v = 300.0
        for i in range(120):
            t = i / 60
            kf.update(100.0 + v * t + rnd.gauss(0, 1.3), 1.3, t)
        assert kf.v == pytest.approx(v, rel=0.12)
        _, lead = kf.predict(0.1)
        assert lead == pytest.approx(v * 0.1, rel=0.2)

    def test_kalman_gives_no_lead_to_a_still_noisy_target(self):
        kf = R.VerticalKalman()
        rnd = random.Random(8)
        leads = []
        for i in range(400):
            t = i / 60
            kf.update(100.0 + rnd.gauss(0, 1.3), 1.3, t)
            if i > 60:
                leads.append(abs(kf.predict(0.1)[1]))
        assert sum(leads) / len(leads) < 1.5

    def test_kalman_adapts_its_process_noise_to_a_manoeuvre(self):
        kf = R.VerticalKalman()
        for i in range(120):
            kf.update(100.0, 1.0, i / 60)
        lam0 = kf.lam
        for i in range(120, 150):                                     # a hard jump in position
            kf.update(100.0 + 40.0 * (i - 119), 1.0, i / 60)
        assert kf.lam > lam0

    def test_kalman_reseeds_after_a_gap_and_ignores_stale_stamps(self):
        kf = R.VerticalKalman()
        for i in range(30):
            kf.update(50.0 + i, 1.0, i / 60)
        t_last = kf.t
        kf.update(999.0, 1.0, t_last)                                  # same stamp: nothing to integrate
        assert kf.p != 999.0
        kf.update(10.0, 1.0, t_last + 5.0)                             # a long gap reseeds
        assert kf.p == 10.0 and kf.v == 0.0

    def test_kalman_ignores_non_finite_input(self):
        kf = R.VerticalKalman()
        kf.update(float("nan"), 1.0, 0.0)
        assert kf.init is False
        assert kf.predict(0.1) == (0.0, 0.0)

    def test_kalman_acceleration_lead_is_capped(self):
        kf = R.VerticalKalman()
        kf.init = True
        kf.p, kf.v, kf.a = 0.0, 100.0, 5000.0
        kf.P = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
        _, lead = kf.predict(0.1)
        assert lead <= 100.0 * 0.1 * (1.0 + R.VK_ACCEL_FRACTION) + 1e-9

    def test_lead_shrink_through_the_state_object(self):
        st = R.AimRefineState()
        st.p = _params(refine_vlead_mode='shrink')
        st.noise.reset(1.3)
        pred = VelocityPredictor(history_len=6)
        pred.lsq_fit = True
        pred._history.extend([(0.0, 100.0 + 0.3 * (i % 2), i / 60.0) for i in range(6)])
        x, y = st.lead(0.0, 100.0, 0.0, 103.0, 0.1, pred, 1.0, 1.0)     # 3 px of "lead" from pure jitter
        assert x == 0.0 and abs(y - 100.0) < 1.0

    def test_off_returns_the_predictors_own_point(self):
        st = R.AimRefineState()
        st.p = _params()
        assert st.lead(10.0, 20.0, 14.0, 26.0, 0.1, VelocityPredictor(history_len=3), 1.0, 1.0) == (14.0, 26.0)

    def test_kalman_mode_replaces_only_the_vertical_lead(self):
        st = R.AimRefineState()
        st.p = _params(refine_vlead_mode='kalman')
        st.noise.reset(1.3)
        pred = VelocityPredictor(history_len=3)
        for i in range(60):
            st.vkf.update(100.0 + 200.0 * i / 60, 1.3, i / 60)
        out = st.lead(7.0, 100.0 + 200.0, 12.0, 230.0, 0.1, pred, 2.0, 61 / 60)
        assert out[0] == pytest.approx(12.0)                            # x lead untouched


# ===========================================================================================================
# Item 5: overshoot guard
# ===========================================================================================================
class TestGuardParts:
    def test_kp_bound_table(self):
        assert R.kp_bound(0) == pytest.approx(0.85 * 2 * math.sin(math.pi / 2))
        vals = [R.kp_bound(d) for d in (0, 1, 2, 3, 4, 6, 10)]
        assert vals == sorted(vals, reverse=True)
        assert R.kp_bound(4) == pytest.approx(0.85 * 2 * math.sin(math.pi / 18))
        assert R.kp_bound(-3) == R.kp_bound(0)
        assert R.kp_bound(float("nan")) == R.kp_bound(0)

    def test_the_bound_really_is_the_stability_limit(self):
        # x[k+1] = x[k] + Kp * e[k-d]: just inside the limit it settles, 1.25x past it it diverges
        def peak(kp, d, n):
            xs = [0.0] * (d + 1)
            for _ in range(n):
                e = 100.0 - xs[-1 - d]
                xs.append(xs[-1] + kp * e)
            return max(abs(v - 100.0) for v in xs[-60:])
        for d in (1, 3, 5):
            limit = 2.0 * math.sin(math.pi / (4 * d + 2))
            assert R.kp_bound(d) == pytest.approx(R.KP_MARGIN * limit)
            assert peak(0.95 * limit, d, 6000) < 1.0
            assert peak(1.25 * limit, d, 400) > 1e3

    def test_inflight_sums_moves_after_the_cutoff(self):
        g = R.Guard()
        g.record_move(1.00, 3, 1)
        g.record_move(1.02, 4, 2)
        g.record_move(1.04, 5, 3)
        assert g.inflight(1.015) == (9.0, 5.0)
        assert g.inflight(1.04) == (0.0, 0.0)
        assert g.inflight(0.0) == (12.0, 6.0)

    def test_record_move_ignores_zero_moves_and_prunes_old_ones(self):
        g = R.Guard()
        g.record_move(1.0, 0, 0)
        assert len(g.moves) == 0
        g.record_move(1.0, 1, 1)
        g.record_move(2.0, 1, 1)
        assert len(g.moves) == 1

    def test_brake_relaxes_back_to_one(self):
        g = R.Guard()
        assert g.brake(5.0) == 1.0
        g.brake_t0 = 5.0
        assert g.brake(5.0) == pytest.approx(R.BRAKE_K0)
        assert R.BRAKE_K0 < g.brake(5.1) < g.brake(5.3) < 1.0
        assert g.brake(5.0 + R.BRAKE_SPAN_S + 0.01) == 1.0
        assert g.brake(4.0) == 1.0                                        # a clock that went backwards

    def test_detect_flags_a_self_caused_zero_crossing(self):
        g = R.Guard()
        g.detect(40.0, 0.0, 1.00, 1.0, 1.0)
        g.record_move(1.00, 38, 0)                                      # we drove the error to zero ...
        assert g.detect(-12.0, 0.0, 1.016, 1.0, 1.0) is True            # ... and past it
        assert g.events == 1 and g.brake(1.016) == pytest.approx(R.BRAKE_K0)

    def test_detect_ignores_a_crossing_caused_by_the_target(self):
        g = R.Guard()
        g.detect(40.0, 0.0, 1.00, 1.0, 1.0)
        g.record_move(1.00, 38, 0)
        g.tdx = -52.0                                                     # the target itself jumped the other way
        assert g.detect(-12.0, 0.0, 1.016, 1.0, 1.0) is False

    def test_detect_ignores_noise_sized_crossings(self):
        g = R.Guard()
        g.detect(1.0, 0.0, 1.00, 1.3, 1.3)
        g.record_move(1.00, 1, 0)
        assert g.detect(-1.0, 0.0, 1.016, 1.3, 1.3) is False

    def test_detect_needs_a_command_that_caused_it(self):
        g = R.Guard()
        g.detect(40.0, 0.0, 1.00, 1.0, 1.0)
        assert g.detect(-12.0, 0.0, 1.016, 1.0, 1.0) is False            # we sent nothing

    def test_reset_keeps_the_move_ring(self):
        g = R.Guard()
        g.record_move(1.0, 5, 5)
        g.events = 3
        g.reset()
        assert len(g.moves) == 1 and g.events == 3 and g.prev_valid is False

    def test_stop_collapse_attacks_fast_and_releases_slowly(self):
        sc = R.StopCollapse()
        # lead of 100 px over 0.1 s (1000 px/s) while the newest step shows the target stopped
        c1 = sc.factor(0.0, 100.0, 0.1, 0.0, 0.0, 20.0, 1 / 60)
        assert c1 < 0.2
        c2 = sc.factor(0.0, 100.0, 0.1, 0.0, 1000.0, 20.0, 1 / 60)         # it moves again: slow release
        assert c1 < c2 < 1.0
        for _ in range(240):
            c = sc.factor(0.0, 100.0, 0.1, 0.0, 1000.0, 20.0, 1 / 60)
        assert c > 0.95

    def test_stop_collapse_leaves_a_steady_lead_alone(self):
        sc = R.StopCollapse()
        assert sc.factor(0.0, 100.0, 0.1, 0.0, 1000.0, 20.0, 1 / 60) == 1.0

    def test_stop_collapse_ignores_noise_scale_deceleration(self):
        sc = R.StopCollapse()
        assert sc.factor(0.0, 3.0, 0.1, 0.0, 20.0, 20.0, 1 / 60) == 1.0     # speed under 3 standard errors
        assert sc.factor(0.0, 100.0, 0.1, 0.0, 990.0, 20.0, 1 / 60) == 1.0   # slowed by less than 2.5 SE

    def test_stop_collapse_bad_horizon_is_neutral(self):
        assert R.StopCollapse().factor(1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.016) == 1.0


def _plant_run(delay_frames, guard, comp=1.0, lat_frames=0.0, step=100.0, steps=360, kp=0.26, noise=0.0, seed=1):
    """Pure-delay plant on x: the loop measures the error `delay_frames` after the camera moved and the camera
    lags the command by `max(0, delay-1.5)` frames.  Time is injected (`pc`), nothing sleeps."""
    T = 1 / 60
    rnd = random.Random(seed)
    A = 1.5 * T                                       # the provable part: capture age at the time of the decision
    Lx = max(0.0, delay_frames * T - A)
    pid_x, pid_y = PIDController(kp, 0, 0.12), PIDController(kp, 0, 0.08)
    cfg = NS(refine_guard_enabled=guard, refine_guard_comp_pct=comp * 100, refine_guard_latency_ms=1000 * lat_frames * T,
             refine_point_enabled=False, refine_stabilise_mode='off', refine_vlead_mode='off',
             refine_band_enabled=False, refine_diag_enabled=False)
    am = R.AimRefineState()
    am.p = R.Params(cfg)
    am.frame_dt = T
    state = NS(frame_capture_t=0.0, last_aim_dt=T, aim_carry_y=0.0)
    sent, xs = [], []
    for j in range(steps):
        tc = j * T
        x = sum(dx for tv, dx in sent if tv <= tc + 1e-12)
        e = step - x + rnd.gauss(0, noise)
        xs.append(x)
        now = tc + A
        state.frame_capture_t = tc
        if guard:
            dx_, _ = am.pid_step(cfg, state, pid_x, pid_y, e, 0.0, None, 100.0, j == 0, pc=now)
        else:
            dx_, _ = pid_x.update(e), pid_y.update(0.0)
        mv = int(round(dx_))
        sent.append((now + Lx, mv))
        if guard:
            am.after_move(cfg, pid_x, pid_y, mv, 0, mv, 0, pc=now)
    overshoot = max(0.0, (max(xs) - step) / step * 100.0)
    t5 = next((k * T for k, v in enumerate(xs) if abs(v - step) <= 5), float("nan"))
    tail = xs[-120:]
    return overshoot, t5, math.sqrt(sum((v - step) ** 2 for v in tail) / len(tail))


class TestClosedLoopGuard:
    """A loop whose feedback arrives late rings; the guard must remove that without a penalty when it does not."""

    def test_baseline_rings_in_a_delayed_loop(self):
        over, _, _ = _plant_run(4, guard=False)
        assert over > 15.0

    @pytest.mark.parametrize("delay", [3, 4, 5])
    def test_guard_removes_the_overshoot(self, delay):
        base, _, base_tail = _plant_run(delay, guard=False)
        over, t5, tail = _plant_run(delay, guard=True, comp=1.0, lat_frames=max(0.0, delay - 1.5))
        assert base > over
        assert over < 3.0
        assert tail <= base_tail + 0.5
        assert not math.isnan(t5)

    @pytest.mark.parametrize("delay", [3, 4])
    def test_default_strength_with_the_true_latency_is_also_clean(self, delay):
        over, _, _ = _plant_run(delay, guard=True, comp=0.6, lat_frames=max(0.0, delay - 1.5))
        assert over < 6.0

    def test_the_provable_part_alone_still_helps(self):
        base, _, _ = _plant_run(4, guard=False)
        over, _, _ = _plant_run(4, guard=True, comp=1.0, lat_frames=0.0)
        assert over < base

    def test_a_wrong_latency_setting_degrades_gracefully(self):
        over, _, _ = _plant_run(4, guard=True, comp=1.0, lat_frames=2 * 2.5)
        base, _, _ = _plant_run(4, guard=False)
        assert over < base

    def test_noise_does_not_hurt_the_guard(self):
        over, _, tail = _plant_run(4, guard=True, comp=0.6, lat_frames=2.5, noise=1.3)
        base, _, btail = _plant_run(4, guard=False, noise=1.3)
        assert over < base and tail < btail * 1.1


class TestPidStep:
    def _state(self, **p):
        am = R.AimRefineState()
        am.p = _params(**p)
        am.frame_dt = 1 / 60
        return am, NS(frame_capture_t=0.0, last_aim_dt=1 / 60, aim_carry_y=0.4)

    def test_everything_off_matches_the_plain_pid(self):
        am, st = self._state()
        a, b = PIDController(0.3, 0.01, 0.1), PIDController(0.3, 0.01, 0.1)
        c, d = PIDController(0.3, 0.01, 0.1), PIDController(0.3, 0.01, 0.1)
        for ex, ey in ((12.0, -5.0), (7.0, -2.0), (-1.0, 0.5)):
            got = am.pid_step(NS(), st, a, b, ex, ey, None, 100.0, False)
            want = (c.update(ex), d.update(ey))
            assert got == pytest.approx(want)

    def test_kp_is_restored_after_the_step(self):
        am, st = self._state(refine_guard_enabled=True)
        st.frame_capture_t = 0.9                                          # a 100 ms old frame: ~6 samples late
        px, py = PIDController(0.9, 0, 0), PIDController(0.8, 0, 0)
        am.pid_step(NS(), st, px, py, 10.0, 10.0, None, 100.0, True, pc=1.0)
        assert px.Kp == 0.9 and py.Kp == 0.8
        d_res = (0.1 / (1 / 60)) * (1.0 - 0.6)
        assert am.guard.kp_eff == pytest.approx(R.kp_bound(d_res)) and am.guard.kp_eff < 0.9

    def test_kp_is_restored_even_when_the_pid_raises(self):
        am, st = self._state(refine_guard_enabled=True)
        st.frame_capture_t = 0.99

        class Boom(PIDController):
            def update(self, error, now=None):
                raise RuntimeError("x")
        px, py = Boom(0.9, 0, 0), PIDController(0.8, 0, 0)
        with pytest.raises(RuntimeError):
            am.pid_step(NS(), st, px, py, 10.0, 10.0, None, 100.0, True, pc=1.0)
        assert px.Kp == 0.9 and py.Kp == 0.8

    def test_anti_kick_on_a_new_lock(self):
        am, st = self._state(refine_guard_enabled=True)
        px, py = PIDController(0.3, 0, 0.5), PIDController(0.3, 0, 0.5)
        px.previous_error = -400.0                                         # the old target's last error
        dx_new, _ = am.pid_step(NS(), st, px, py, 50.0, 0.0, None, 100.0, True, pc=1.0)
        px2, py2 = PIDController(0.3, 0, 0.5), PIDController(0.3, 0, 0.5)
        px2.previous_error = -400.0
        am2, st2 = self._state()
        dx_raw, _ = am2.pid_step(NS(), st2, px2, py2, 50.0, 0.0, None, 100.0, True, pc=1.0)
        assert abs(dx_new) < abs(dx_raw)

    def test_band_conditional_integration_and_carry(self):
        am, st = self._state(refine_band_enabled=True)
        for _ in range(60):
            am.noise.update(0.0, 0.0, 1 / 60)
        px, py = PIDController(0.3, 0.05, 0.0), PIDController(0.3, 0.05, 0.0)
        py.integral = 7.0
        am.pid_step(NS(), st, px, py, 0.0, 0.3, None, 100.0, False, pc=1.0)
        assert am.band.inside is True
        assert py.integral == 7.0 and st.aim_carry_y == 0.0

    def test_integral_resets_on_a_detected_overshoot(self):
        am, st = self._state(refine_guard_enabled=True)
        px, py = PIDController(0.3, 0.05, 0.0), PIDController(0.3, 0.05, 0.0)
        am.pid_step(NS(), st, px, py, 40.0, 0.0, None, 100.0, False, pc=1.00)
        am.guard.record_move(1.00, 38, 0)
        px.integral = 25.0
        am.pid_step(NS(), st, px, py, -12.0, 0.0, None, 100.0, False, pc=1.016)
        assert am.guard.events == 1
        assert abs(px.integral) < 25.0

    def test_after_move_back_calculates_the_integral_for_a_clipped_move(self):
        am, st = self._state(refine_guard_enabled=True)
        px, py = PIDController(0.3, 0.1, 0.0), PIDController(0.3, 0.1, 0.0)
        px.integral = 50.0
        am.after_move(NS(), px, py, 10, 0, 40, 0, pc=1.0)                   # 30 px were clipped by the cap
        assert px.integral == pytest.approx(50.0 - R.WINDUP_BETA * 30.0 / 0.1)
        assert len(am.guard.moves) == 1

    def test_after_move_does_nothing_with_ki_zero(self):
        am, st = self._state(refine_guard_enabled=True)
        px, py = PIDController(0.3, 0.0, 0.0), PIDController(0.3, 0.0, 0.0)
        px.integral = 5.0
        am.after_move(NS(), px, py, 10, 0, 40, 0, pc=1.0)
        assert px.integral == 5.0

    def test_inflight_compensation_subtracts_moves_the_frame_cannot_contain(self):
        am, st = self._state(refine_guard_enabled=True, refine_guard_comp_pct=100)
        am.p = _params(refine_guard_enabled=True, refine_guard_comp_pct=100)
        am.frame_dt = 1 / 60
        am.guard.record_move(1.005, 20, 0)                                   # sent after the frame was captured
        st.frame_capture_t = 1.0
        px, py = PIDController(1.0, 0, 0), PIDController(1.0, 0, 0)
        dx, _ = am.pid_step(NS(), st, px, py, 30.0, 0.0, None, 100.0, False, pc=1.01)
        assert am.guard.comp_x == pytest.approx(20.0)
        assert dx < 30.0

    def test_a_stale_frame_is_not_compensated(self):
        am, st = self._state(refine_guard_enabled=True, refine_guard_comp_pct=100)
        am.p = _params(refine_guard_enabled=True, refine_guard_comp_pct=100)
        am.guard.record_move(1.005, 20, 0)
        st.frame_capture_t = 1.0
        px, py = PIDController(1.0, 0, 0), PIDController(1.0, 0, 0)
        am.pid_step(NS(), st, px, py, 30.0, 0.0, None, 100.0, False, pc=1.0 + R.MAX_AGE_S + 0.2)
        assert am.guard.comp_x == 0.0


# ===========================================================================================================
# Lifecycle and diagnostics
# ===========================================================================================================
class TestLifecycle:
    def test_begin_frame_dt_and_stall_handling(self):
        st = R.AimRefineState()
        assert st.begin_frame(10.0) == 0.0
        assert st.begin_frame(10.016) == pytest.approx(0.016)
        assert st.begin_frame(15.0) == 0.0                                  # a stall is not a frame time
        assert st.begin_frame(15.01) == pytest.approx(0.01)

    def test_reset_drops_the_per_lock_estimates_but_not_the_moves(self):
        st = R.AimRefineState()
        st.p = _params(refine_guard_enabled=True)
        st.guard.record_move(1.0, 3, 4)
        st.pt.f = 0.3
        st.band.engaged = True
        st.vkf.update(5.0, 1.0, 0.0)
        st.reset()
        assert st.pt.f is None and st.band.engaged is False and st.vkf.init is False
        assert len(st.guard.moves) == 1 and st.last_t == 0.0

    def test_on_new_lock_seeds_the_noise_scale(self):
        st = R.AimRefineState()
        st.on_new_lock(2.5)
        assert st.noise.sx == pytest.approx(2.5)

    def test_observe_target_gives_world_frame_steps(self):
        st = R.AimRefineState()
        st.observe_target(10.0, 20.0)
        assert (st.guard.tdx, st.guard.tdy) == (0.0, 0.0)
        st.observe_target(13.0, 18.0)
        assert (st.guard.tdx, st.guard.tdy) == (3.0, -2.0)
        st.on_new_lock(1.0)
        st.observe_target(100.0, 100.0)
        assert (st.guard.tdx, st.guard.tdy) == (0.0, 0.0)


class TestDiag:
    def test_publish_is_rate_limited_and_complete(self):
        st = R.AimRefineState()
        st.p = _params(refine_diag_enabled=True)
        cfg = NS()
        for i in range(120):
            st.diag.update(3.0, -4.0, 1 / 60)
        st.publish(cfg, 10.0)
        keys = {'rms_x_px', 'rms_y_px', 'noise_x_px', 'noise_y_px', 'overshoots', 'last_overshoot_px',
                'band_inside_pct', 'inflight_comp_px', 'kp_effective', 'brake', 'lead_collapse'}
        assert keys <= set(cfg.aim_refine_stats)
        assert cfg.aim_refine_stats['rms_x_px'] == pytest.approx(3.0, abs=0.05)
        assert cfg.aim_refine_stats['rms_y_px'] == pytest.approx(4.0, abs=0.05)
        assert cfg.aim_refine_stats_t == 10.0
        first = dict(cfg.aim_refine_stats)
        st.diag.update(50.0, 50.0, 1 / 60)
        st.publish(cfg, 10.1)                                               # inside the 0.5 s window: unchanged
        assert cfg.aim_refine_stats == first
        st.publish(cfg, 10.7)
        assert cfg.aim_refine_stats != first

    def test_publish_tolerates_a_config_that_rejects_attributes(self):
        class Locked:
            __slots__ = ()
        R.AimRefineState().publish(Locked(), 99.0)                          # must not raise

    def test_fresh_stats_expire_and_ignore_junk(self):
        cfg = NS(aim_refine_stats={'rms_x_px': 1.0}, aim_refine_stats_t=100.0)
        assert R.fresh_stats(cfg, now=101.0) == {'rms_x_px': 1.0}
        assert R.fresh_stats(cfg, now=100.0 + R.STATS_MAX_AGE_S + 0.1) == {}
        assert R.fresh_stats(cfg, now=99.0) == {}                            # a clock that went backwards
        assert R.fresh_stats(NS(), now=1.0) == {}
        assert R.fresh_stats(NS(aim_refine_stats={}, aim_refine_stats_t=5.0), now=6.0) == {}
        assert R.fresh_stats(NS(aim_refine_stats="x", aim_refine_stats_t=5.0), now=6.0) == {}
        assert R.fresh_stats(NS(aim_refine_stats={'a': 1}, aim_refine_stats_t=float("nan")), now=6.0) == {}

    def test_stats_text(self):
        assert R.stats_text({}) == '' and R.stats_text(None) == ''
        txt = R.stats_text({'rms_x_px': 3.14, 'rms_y_px': 2.0, 'noise_x_px': 1.3, 'noise_y_px': 1.1, 'overshoots': 2,
                            'last_overshoot_px': 14.2, 'band_inside_pct': 63.4, 'inflight_comp_px': 11.6, 'kp_effective': 0.256})
        for part in ('3.1 / 2.0 px', '1.3 / 1.1 px', 'Overshoots 2 (last 14 px)', 'In dead-zone 63 %', 'In flight 12 px', 'P gain 0.26'):
            assert part in txt, part
        assert 'last' not in R.stats_text({'overshoots': 0, 'last_overshoot_px': 9.0})
        R.stats_text({'rms_x_px': float("nan"), 'overshoots': "x"})            # junk values must not raise

    def test_diag_ignores_non_finite_errors(self):
        d = R.Diag()
        d.update(float("nan"), 1.0, 0.016)
        assert d.n == 0


# ===========================================================================================================
# Web Control: schema, the refine_active extra and the /api/status readout
# ===========================================================================================================
class TestWebControl:
    KEYS = ("refine_stabilise_mode", "refine_point_enabled", "refine_band_enabled", "refine_vlead_mode",
            "refine_guard_enabled", "refine_guard_comp_pct", "refine_guard_latency_ms", "refine_diag_enabled")

    @staticmethod
    def _fov(mode, on=True):
        return NS(fov_reduce_on_target_enabled=on, fov_shrink_mode=mode)

    def test_every_key_is_an_aim_tab_field_backed_by_a_persisted_config_attribute(self):
        from core import web_control_settings as wcs
        from core.config import _FIELD_MAP
        cfg = _real_config()
        for k in self.KEYS:
            assert k in wcs._SCHEMA["aim"], k
            assert k in _FIELD_MAP and hasattr(cfg, k), k            # a typo'd setattr would silently create it

    def test_values_round_trip_and_junk_is_refused_without_writing(self):
        from core import web_control_settings as wcs
        cfg = NS(refine_stabilise_mode="off", refine_vlead_mode="off", refine_guard_enabled=False,
                 refine_guard_comp_pct=60, refine_guard_latency_ms=0)
        res = wcs.apply_tab_settings(cfg, "aim", {"refine_stabilise_mode": "one_euro", "refine_vlead_mode": "kalman",
                                                  "refine_guard_enabled": True, "refine_guard_comp_pct": 80,
                                                  "refine_guard_latency_ms": 40})
        assert res["ok"] is True
        assert (cfg.refine_stabilise_mode, cfg.refine_vlead_mode, cfg.refine_guard_enabled) == ("one_euro", "kalman", True)
        assert (cfg.refine_guard_comp_pct, cfg.refine_guard_latency_ms) == (80, 40)
        before = dict(vars(cfg))
        bad = wcs.apply_tab_settings(cfg, "aim", {"refine_guard_comp_pct": 50, "refine_stabilise_mode": "nope"})
        assert bad["ok"] is False and bad["reason"] == "invalid_choice"
        assert vars(cfg) == before                                   # all-or-nothing: the valid half was not applied
        assert wcs.apply_tab_settings(cfg, "aim", {"refine_guard_comp_pct": float("nan")})["reason"] == "invalid_value"

    def test_the_refine_active_extra_follows_the_fov_mode(self):
        from core import web_control_settings as wcs
        for mode, expect in (("adaptive", True), ("dynamic", True), ("fixed", False), ("anchor", False)):
            got = wcs.get_tab_settings(self._fov(mode), "aim")["refine_active"]
            assert got is expect, mode
        assert wcs.get_tab_settings(self._fov("adaptive", on=False), "aim")["refine_active"] is False     # FOV Mode Off
        assert wcs.get_tab_settings(NS(), "aim")["refine_active"] is False                                # bare config

    def test_status_carries_the_readout_only_while_diagnostics_are_on_and_fresh(self):
        import time
        import core.web_control_server as srv
        stats = {"rms_x_px": 3.0, "rms_y_px": 2.0, "overshoots": 1, "last_overshoot_px": 9.0}
        on = NS(refine_diag_enabled=True, aim_refine_stats=stats, aim_refine_stats_t=time.perf_counter())
        assert "Error RMS X/Y 3.0 / 2.0 px" in srv._build_status(on)["aim_refine"]
        stale = NS(refine_diag_enabled=True, aim_refine_stats=stats, aim_refine_stats_t=time.perf_counter() - 60.0)
        assert srv._build_status(stale)["aim_refine"] == ""
        off = NS(refine_diag_enabled=False, aim_refine_stats=stats, aim_refine_stats_t=time.perf_counter())
        assert "aim_refine" not in srv._build_status(off)
        assert "aim_refine" not in srv._build_status(NS())

    def test_the_web_page_declares_every_control_the_server_accepts(self):
        import os
        html = open(os.path.join(os.path.dirname(R.__file__), "..", "web_control_client", "index.html"),
                    encoding="utf-8").read()
        for k in self.KEYS:
            assert f'id="aim-{k}"' in html and f'data-key="{k}"' in html, k
        for ident in ("aim-refine-sec", "aim-refine-vlead-card", "aim-refine-comp-card", "aim-refine-latency-card",
                      "aim-refine-stats-card", "aim-refine-stats-text"):
            assert f'id="{ident}"' in html, ident


# ===========================================================================================================
# Through process_aiming: bit-identical when off, untouched in Fixed / Anchor, active in Adaptive / Dynamic
# ===========================================================================================================
@pytest.fixture
def sent_moves(monkeypatch):
    moves = []

    def _fake(dx, dy, method=None):
        moves.append((dx, dy, method))

    stub = types.ModuleType("win_utils")
    stub.send_mouse_move = _fake
    monkeypatch.setitem(sys.modules, "win_utils", stub)
    import core.ai_aiming as _mod
    monkeypatch.setattr(_mod, "send_mouse_move", _fake)
    return moves


def _aim_cfg(**over):
    cfg = NS(
        aim_part="center", head_height_ratio=0.26, aim_custom_y_pct=50.0,
        aim_adaptive_ratio_enabled=False, aim_posture_aware_enabled=False,
        sticky_lock_enabled=False, lock_iou_threshold=0.3, lock_decay_frames=15,
        target_priority_mode="distance", target_priority_confidence_weight=0.5,
        kalman_enabled=False, prediction_enabled=False,
        prediction_horizon_ms=10.0, prediction_max_velocity=1200.0, prediction_history_len=3,
        cam_motion_comp_enabled=False,
        aim_y_reduce_enabled=False, aim_y_reduce_delay=0.0,
        aim_y_reduce_settle_px=0.0, aim_y_reduce_floor=0.1, aim_y_reduce_ramp=0.0,
        aim_y_vel_restore_px_s=0.0, humanization=None, max_move_per_frame_px=0.0,
        mouse_move_method="sendinput",
        fov_reduce_on_target_enabled=True, fov_shrink_mode="adaptive",
    )
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def _drive(config, frames=90, seed=11, noise=1.2, moving=True):
    """Run process_aiming over a jittery, drifting box; returns the list of sent moves and the final state."""
    from core.ai_aiming import process_aiming
    from core.ai_loop_state import LoopState
    rnd = random.Random(seed)
    state = LoopState()
    state.aiming_start_time = 1000.0 - 10.0
    pid_x, pid_y = PIDController(0.3, 0.0, 0.05), PIDController(0.3, 0.0, 0.05)
    t = 1000.0
    for i in range(frames):
        t += 1 / 60
        cx = 520.0 + (2.0 * i if moving else 0.0) + rnd.gauss(0, noise)
        cy = 470.0 + (1.0 * i if moving else 0.0) + rnd.gauss(0, noise)
        h = 100.0 + rnd.gauss(0, noise)
        box = [cx - 20.0, cy - h / 2, cx + 20.0, cy + h / 2]
        process_aiming(config, [box], 500, 500, pid_x, pid_y, "sendinput", state, current_time=t, confidences=[0.9])
    return state


class TestProcessAimingIntegration:
    def test_switches_off_leave_no_state_and_identical_moves(self, sent_moves):
        base = _aim_cfg(fov_shrink_mode="fixed")
        st0 = _drive(base)
        moves_off = list(sent_moves)
        sent_moves.clear()
        st1 = _drive(_aim_cfg(fov_shrink_mode="adaptive"))
        assert st0.am is None and st1.am is None
        assert list(sent_moves) == moves_off
        assert len(moves_off) > 10

    @pytest.mark.parametrize("mode", ["fixed", "anchor"])
    def test_every_switch_on_in_fixed_or_anchor_is_bit_identical_to_off(self, sent_moves, mode):
        ref = _aim_cfg(fov_shrink_mode=mode, prediction_enabled=True)
        st_ref = _drive(ref)
        moves_ref = list(sent_moves)
        sent_moves.clear()
        on = _aim_cfg(fov_shrink_mode=mode, prediction_enabled=True, refine_guard_enabled=True,
                      refine_point_enabled=True, refine_stabilise_mode='gate', refine_vlead_mode='kalman',
                      refine_band_enabled=True, refine_diag_enabled=True)
        st_on = _drive(on)
        assert st_on.am is None and st_ref.am is None
        assert list(sent_moves) == moves_ref and len(moves_ref) > 10
        assert not hasattr(on, 'aim_refine_stats')             # nothing was published either

    def test_adaptive_with_the_band_changes_the_vertical_moves_only_where_it_holds(self, sent_moves):
        plain = _aim_cfg()
        _drive(plain, moving=False)
        raw = list(sent_moves)
        sent_moves.clear()
        banded = _aim_cfg(refine_band_enabled=True)
        st = _drive(banded, moving=False)
        out = list(sent_moves)
        assert st.am is not None and st.am.p.band
        # jitter around a still box: the band removes small vertical corrections
        assert sum(abs(m[1]) for m in out) < sum(abs(m[1]) for m in raw)

    @pytest.mark.parametrize("mode", ["adaptive", "dynamic"])
    def test_each_item_runs_without_error_and_keeps_moves_finite(self, sent_moves, mode):
        for kw in (dict(refine_guard_enabled=True), dict(refine_point_enabled=True),
                   dict(refine_stabilise_mode='gate'), dict(refine_stabilise_mode='one_euro'),
                   dict(refine_vlead_mode='shrink', prediction_enabled=True),
                   dict(refine_vlead_mode='kalman', prediction_enabled=True),
                   dict(refine_band_enabled=True, refine_diag_enabled=True)):
            sent_moves.clear()
            cfg = _aim_cfg(fov_shrink_mode=mode, **kw)
            st = _drive(cfg)
            assert st.am is not None, kw
            assert sent_moves, kw
            assert all(math.isfinite(m[0]) and math.isfinite(m[1]) for m in sent_moves), kw

    def test_diag_publishes_through_process_aiming(self, sent_moves):
        cfg = _aim_cfg(refine_diag_enabled=True)
        _drive(cfg, frames=60)
        assert cfg.aim_refine_stats and 'rms_x_px' in cfg.aim_refine_stats

    def test_a_new_lock_resets_the_per_lock_state(self, sent_moves):
        from core.ai_aiming import process_aiming
        from core.ai_loop_state import LoopState
        cfg = _aim_cfg(refine_point_enabled=True, refine_band_enabled=True, aim_part="custom", aim_custom_y_pct=20.0)
        state = LoopState()
        state.aiming_start_time = 990.0
        px, py = PIDController(0.3, 0, 0), PIDController(0.3, 0, 0)
        t = 1000.0
        box_a = [480.0, 450.0, 520.0, 550.0]
        for _ in range(30):
            t += 1 / 60
            process_aiming(cfg, [box_a], 500, 500, px, py, "sendinput", state, current_time=t, confidences=[0.9])
        assert state.am.pt.f == pytest.approx(0.2)
        assert state.am.band.delta > 0.0
        box_b = [200.0, 200.0, 240.0, 280.0]                                # a different target (IoU 0)
        t += 1 / 60
        process_aiming(cfg, [box_b], 500, 500, px, py, "sendinput", state, current_time=t, confidences=[0.9])
        # the band was re-seeded for the new target (engaged: held at the release level), not glided from the old one
        assert state.am.band.engaged is True
        assert state.am.band.delta == pytest.approx(R.BAND_K_LO * state.am.noise.sy)

    def test_state_reset_on_lock_loss_keeps_the_object(self, sent_moves):
        cfg = _aim_cfg(refine_band_enabled=True)
        st = _drive(cfg, frames=20)
        am = st.am
        am.reset()
        assert st.am is am and am.last_t == 0.0

    def test_switching_the_mode_away_drops_the_state_on_the_next_frame(self, sent_moves):
        cfg = _aim_cfg(refine_band_enabled=True)
        st = _drive(cfg, frames=20)
        assert st.am is not None
        from core.ai_aiming import process_aiming
        cfg.fov_shrink_mode = "fixed"
        px, py = PIDController(0.3, 0, 0), PIDController(0.3, 0, 0)
        process_aiming(cfg, [[480.0, 450.0, 520.0, 550.0]], 500, 500, px, py, "sendinput", st,
                       current_time=1100.0, confidences=[0.9])
        assert st.am is None

    def test_calculate_aim_target_equivalence_for_the_point_item(self, sent_moves):
        from core.ai_aiming import calculate_aim_target
        box = [100.0, 200.0, 140.0, 300.0]
        for part, pct in (("head", 30), ("body", 30), ("custom", 35)):
            cfg = NS(aim_custom_y_pct=pct, aim_adaptive_ratio_enabled=False, aim_posture_aware_enabled=False,
                     aim_x_offset_frac=0.0, aim_y_offset_frac=0.0)
            want = calculate_aim_target(box, part, 0.26, cfg)
            st = R.PointState()
            got = R.refine_point(st, box, part, 0.26, cfg, 0.9, 1.0, 1 / 60, True)
            assert got == pytest.approx(want, abs=1e-9), part
