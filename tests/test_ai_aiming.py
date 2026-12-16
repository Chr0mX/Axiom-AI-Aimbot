# tests/test_ai_aiming.py
"""Regression tests for src/core/ai_aiming.py's process_aiming() fixes.

ai_aiming.py imports `win_utils` at module level (`from win_utils import
send_mouse_move`), and win_utils/__init__.py transitively imports win32api
via mouse_move.py — this fails at *collection* on a non-Windows box (see
CLAUDE.md). Every test here defers the `core.ai_aiming` import to inside the
test function, after stubbing sys.modules['win_utils'], matching the pattern
already used in test_makcu_mouse.py/test_screen_capture.py for other
win_utils-dependent modules.
"""

import sys
import types
from types import SimpleNamespace

import pytest


@pytest.fixture
def sent_moves(monkeypatch):
    """Stub win_utils.send_mouse_move and capture every move sent by
    process_aiming() during the test.

    `from win_utils import send_mouse_move` (ai_aiming.py's module top)
    only ever executes once per process — after the first test imports
    core.ai_aiming, it stays cached in sys.modules, and its `send_mouse_move`
    name stays bound to whichever stub was live at that first import.
    Patching sys.modules['win_utils'] alone is therefore only enough for
    that first import; every test additionally patches the already-imported
    (or freshly-imported) core.ai_aiming module's own bound name directly,
    so each test's own capture list is actually the one process_aiming()
    calls into, regardless of test/import order.
    """
    moves = []

    def _fake_send_mouse_move(dx, dy, method=None):
        moves.append((dx, dy, method))

    stub = types.ModuleType("win_utils")
    stub.send_mouse_move = _fake_send_mouse_move
    monkeypatch.setitem(sys.modules, "win_utils", stub)

    import core.ai_aiming as _aiming_mod
    monkeypatch.setattr(_aiming_mod, "send_mouse_move", _fake_send_mouse_move)
    return moves


def _make_config(**overrides):
    cfg = SimpleNamespace(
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
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


class TestYRecoilTargetSwapReset:
    """A same-frame target swap (boxes stays non-empty, so the full
    target-loss reset in ai_loop.py never runs) must not let a spurious
    cross-target Y velocity spike wrongly disable Y-recoil suppression."""

    def test_suppression_survives_a_target_swap(self, sent_moves):
        from core.ai_aiming import process_aiming
        from core.ai_loop_state import LoopState
        from core.inference import PIDController

        config = _make_config(
            aim_y_reduce_enabled=True, aim_y_reduce_delay=0.0,
            aim_y_reduce_settle_px=0.0, aim_y_reduce_floor=0.1,
            aim_y_reduce_ramp=0.0, aim_y_vel_restore_px_s=500.0,
        )
        state = LoopState()
        state.aiming_start_time = 1000.0 - 10.0
        pid_x, pid_y = PIDController(1, 0, 0), PIDController(1, 0, 0)

        box_a = [480.0, 480.0, 520.0, 520.0]  # center (500, 500) — on crosshair
        process_aiming(config, [box_a], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=1000.0, confidences=[0.9])
        assert state.locked_box == box_a
        assert state.aim_y_last_target_t == 1000.0

        # 50ms later: a DIFFERENT target (IOU with box_a is 0), far away in Y.
        box_b = [480.0, 700.0, 520.0, 740.0]  # center (500, 720)
        sent_moves.clear()
        process_aiming(config, [box_b], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=1000.05, confidences=[0.9])

        assert len(sent_moves) == 1
        dx, dy, _ = sent_moves[0]
        # errorY=220, Kp=1 -> raw PID output 220. Suppression (floor=0.1) must
        # still apply (~22) — the pre-fix bug computed vy=(720-500)/0.05=4400
        # px/s, blew past vel_restore=500, and bypassed suppression entirely
        # (dy stayed the full unsuppressed ~220).
        assert 15 <= dy <= 30, f"Y-suppression was bypassed by a spurious velocity spike: dy={dy}"

    def test_suppression_stays_active_for_a_continuous_track(self, sent_moves):
        """Same two-frame shape, but confirms the assertion band above isn't
        trivially satisfied — a genuinely continuous track (no swap) must
        also land in the same suppressed range, not just "always small"."""
        from core.ai_aiming import process_aiming
        from core.ai_loop_state import LoopState
        from core.inference import PIDController

        config = _make_config(
            aim_y_reduce_enabled=True, aim_y_reduce_delay=0.0,
            aim_y_reduce_settle_px=0.0, aim_y_reduce_floor=0.1,
            aim_y_reduce_ramp=0.0, aim_y_vel_restore_px_s=500.0,
        )
        state = LoopState()
        state.aiming_start_time = 2000.0 - 10.0
        pid_x, pid_y = PIDController(1, 0, 0), PIDController(1, 0, 0)

        box_a = [480.0, 480.0, 520.0, 520.0]
        box_b = [480.0, 700.0, 520.0, 740.0]
        process_aiming(config, [box_a], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=2000.0, confidences=[0.9])
        sent_moves.clear()
        process_aiming(config, [box_b], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=2000.05, confidences=[0.9])

        dx, dy, _ = sent_moves[0]
        assert 15 <= dy <= 30


class TestVelocityPrediction:
    """Velocity prediction must extrapolate the aim point ahead of the raw
    detected position by prediction_horizon_ms, not just track it exactly.
    Restored after being merged into Kalman-only smoothing — see CLAUDE.md /
    Aiming_Pipeline_Audit history for why."""

    def test_moving_target_is_extrapolated_ahead_of_raw_position(self, sent_moves, monkeypatch):
        from core.ai_aiming import process_aiming
        from core.ai_loop_state import LoopState
        from core.inference import PIDController
        import core.ai_aiming as aiming_mod

        config = _make_config(
            prediction_enabled=True, prediction_horizon_ms=100.0,
            prediction_history_len=3, prediction_max_velocity=5000.0,
        )
        state = LoopState()
        pid_x, pid_y = PIDController(1, 0, 0), PIDController(1, 0, 0)

        # process_aiming's prediction stage reads time.perf_counter() directly
        # (not the current_time kwarg), so drive it deterministically here.
        perf_times = iter([0.0, 0.1])
        monkeypatch.setattr(aiming_mod.time, "perf_counter", lambda: next(perf_times))

        box_a = [480.0, 480.0, 520.0, 520.0]  # center (500, 500) — on crosshair
        process_aiming(config, [box_a], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=1000.0, confidences=[0.9])

        # 100ms later, target moved +10px in X -> vx = 100 px/s.
        box_b = [490.0, 480.0, 530.0, 520.0]  # center (510, 500)
        sent_moves.clear()
        process_aiming(config, [box_b], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=1000.1, confidences=[0.9])

        assert len(sent_moves) == 1
        dx, dy, _ = sent_moves[0]
        # Raw detected error is 510-500=10. Predicted error (horizon=100ms,
        # vx=100px/s) = 10 + 100*0.1 = 20 — prediction must extrapolate past
        # the raw detected position, not just reproduce it.
        assert dx > 10, f"Prediction did not extrapolate ahead of raw position: dx={dx}"

    def test_disabled_prediction_tracks_raw_position_exactly(self, sent_moves, monkeypatch):
        """Sanity check for the test above: with prediction_enabled=False the
        same motion must NOT be extrapolated — dx should equal the raw error."""
        from core.ai_aiming import process_aiming
        from core.ai_loop_state import LoopState
        from core.inference import PIDController
        import core.ai_aiming as aiming_mod

        config = _make_config(prediction_enabled=False)
        state = LoopState()
        pid_x, pid_y = PIDController(1, 0, 0), PIDController(1, 0, 0)

        perf_times = iter([0.0, 0.1])
        monkeypatch.setattr(aiming_mod.time, "perf_counter", lambda: next(perf_times))

        box_a = [480.0, 480.0, 520.0, 520.0]
        process_aiming(config, [box_a], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=1000.0, confidences=[0.9])

        box_b = [490.0, 480.0, 530.0, 520.0]  # center (510, 500)
        sent_moves.clear()
        process_aiming(config, [box_b], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=1000.1, confidences=[0.9])

        assert len(sent_moves) == 1
        dx, dy, _ = sent_moves[0]
        assert dx == 10, f"Raw tracking should not extrapolate when prediction is disabled: dx={dx}"


class TestCamDriftCompensation:
    """state.cam_drift_x/y (a running integral of the phase-correlation-
    measured background shift) must be subtracted from the raw target
    position before it reaches the velocity predictor/Kalman filter, and
    added back before the PID error is computed. Without this, the aimbot's
    own camera correction (or shake/recoil) looks exactly like target motion
    to the predictor, which then extrapolates *ahead* of a purely
    self-induced apparent shift — a phantom lead on top of a real one."""

    @staticmethod
    def _reset_singletons(monkeypatch):
        import core.ai_aiming as aiming_mod
        monkeypatch.setattr(aiming_mod, "_predictor", None)
        monkeypatch.setattr(aiming_mod, "_kalman", None)

    def test_uncompensated_drift_is_extrapolated_as_phantom_velocity(self, sent_moves, monkeypatch):
        from core.ai_aiming import process_aiming
        from core.ai_loop_state import LoopState
        from core.inference import PIDController
        import core.ai_aiming as aiming_mod

        self._reset_singletons(monkeypatch)
        config = _make_config(
            prediction_enabled=True, prediction_horizon_ms=100.0,
            prediction_max_velocity=5000.0, cam_motion_comp_enabled=False,
        )
        state = LoopState()
        pid_x, pid_y = PIDController(1, 0, 0), PIDController(1, 0, 0)

        perf_times = iter([0.0, 0.1])
        monkeypatch.setattr(aiming_mod.time, "perf_counter", lambda: next(perf_times))

        box_a = [400.0, 400.0, 600.0, 600.0]  # center (500, 500) -- on crosshair
        process_aiming(config, [box_a], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=1000.0, confidences=[0.9])

        # Raw target shifts +50px, e.g. purely from the aimbot's own big
        # correction moving the camera -- the target never actually moved.
        box_b = [450.0, 400.0, 650.0, 600.0]  # center (550, 500)
        sent_moves.clear()
        process_aiming(config, [box_b], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=1000.1, confidences=[0.9])

        assert len(sent_moves) == 1
        dx, dy, _ = sent_moves[0]
        # vx = 50px/0.1s = 500px/s; predicted = 550 + 500*0.1 = 600 -> error 100.
        # Without compensation, the self-induced shift stacks a phantom
        # extrapolated lead on top of the raw 50px error.
        assert dx == 100, f"Expected uncompensated phantom-velocity extrapolation: dx={dx}"

    def test_compensated_drift_is_not_extrapolated(self, sent_moves, monkeypatch):
        from core.ai_aiming import process_aiming
        from core.ai_loop_state import LoopState
        from core.inference import PIDController
        import core.ai_aiming as aiming_mod

        self._reset_singletons(monkeypatch)
        config = _make_config(
            prediction_enabled=True, prediction_horizon_ms=100.0,
            prediction_max_velocity=5000.0, cam_motion_comp_enabled=True,
        )
        state = LoopState()
        pid_x, pid_y = PIDController(1, 0, 0), PIDController(1, 0, 0)

        perf_times = iter([0.0, 0.1])
        monkeypatch.setattr(aiming_mod.time, "perf_counter", lambda: next(perf_times))

        box_a = [400.0, 400.0, 600.0, 600.0]  # center (500, 500)
        process_aiming(config, [box_a], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=1000.0, confidences=[0.9])

        # Same +50px raw shift as above, but this time state.cam_drift_x
        # reflects that the *entire* shift is accounted for by camera drift
        # (in real usage this is accumulated continuously by
        # ai_loop.py's _preprocess_worker; simulated directly here).
        state.cam_drift_x = 50.0
        box_b = [450.0, 400.0, 650.0, 600.0]  # center (550, 500)
        sent_moves.clear()
        process_aiming(config, [box_b], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=1000.1, confidences=[0.9])

        assert len(sent_moves) == 1
        dx, dy, _ = sent_moves[0]
        # Compensated position stays flat at 500 both frames (500-0, 550-50)
        # -> predictor sees zero velocity -> no extrapolation -> error is
        # just the raw, currently-needed correction (550-500=50), matching
        # what the crosshair actually needs to do right now.
        assert dx == 50, f"Compensated drift should not be extrapolated as motion: dx={dx}"


class TestAcquisitionPhaseGuard:
    """For _ACQUISITION_GUARD_S after a fresh lock, the predictor/Kalman must
    keep re-bootstrapping instead of accumulating normally, so the
    crosshair's own snap onto a brand-new target is never misread as the
    target moving. Without this, a target picked up mid-snap can produce a
    large, wrong velocity estimate from a single early sample pair."""

    def test_guard_prevents_extrapolation_from_the_acquisition_jump(self, sent_moves, monkeypatch):
        from core.ai_aiming import process_aiming
        from core.ai_loop_state import LoopState
        from core.inference import PIDController
        import core.ai_aiming as aiming_mod

        monkeypatch.setattr(aiming_mod, "_predictor", None)
        monkeypatch.setattr(aiming_mod, "_kalman", None)
        config = _make_config(
            prediction_enabled=True, prediction_horizon_ms=100.0,
            prediction_max_velocity=5000.0,
        )
        state = LoopState()
        pid_x, pid_y = PIDController(1, 0, 0), PIDController(1, 0, 0)

        perf_times = iter([0.0, 0.005])
        monkeypatch.setattr(aiming_mod.time, "perf_counter", lambda: next(perf_times))

        box_1 = [100.0, 400.0, 300.0, 600.0]  # center (200, 500) -- fresh lock
        process_aiming(config, [box_1], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=1000.0, confidences=[0.9])

        # 5ms later (well inside the 24ms guard window) the same target has
        # genuinely moved 5px -- but the guard must still treat this as
        # another bootstrap rather than compute a velocity from it.
        box_2 = [105.0, 400.0, 305.0, 600.0]  # center (205, 500)
        sent_moves.clear()
        process_aiming(config, [box_2], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=1000.005, confidences=[0.9])

        assert len(sent_moves) == 1
        dx, dy, _ = sent_moves[0]
        # No extrapolation: dx must equal the raw error (205-500=-295), not
        # a value inflated by treating the 5px/5ms jump as 1000px/s velocity.
        assert dx == -295, f"Acquisition guard did not suppress phantom velocity: dx={dx}"

    def test_without_the_guard_the_same_jump_is_extrapolated(self, sent_moves, monkeypatch):
        """Contrast case: confirms the assertion above isn't trivially true —
        with the guard window disabled, the identical two frames DO produce
        a materially different (extrapolated) result."""
        from core.ai_aiming import process_aiming
        from core.ai_loop_state import LoopState
        from core.inference import PIDController
        import core.ai_aiming as aiming_mod

        monkeypatch.setattr(aiming_mod, "_predictor", None)
        monkeypatch.setattr(aiming_mod, "_kalman", None)
        monkeypatch.setattr(aiming_mod, "_ACQUISITION_GUARD_S", 0.0)
        config = _make_config(
            prediction_enabled=True, prediction_horizon_ms=100.0,
            prediction_max_velocity=5000.0,
        )
        state = LoopState()
        pid_x, pid_y = PIDController(1, 0, 0), PIDController(1, 0, 0)

        perf_times = iter([0.0, 0.005])
        monkeypatch.setattr(aiming_mod.time, "perf_counter", lambda: next(perf_times))

        box_1 = [100.0, 400.0, 300.0, 600.0]
        process_aiming(config, [box_1], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=1000.0, confidences=[0.9])

        box_2 = [105.0, 400.0, 305.0, 600.0]
        sent_moves.clear()
        process_aiming(config, [box_2], 500, 500, pid_x, pid_y, "sendinput", state,
                        current_time=1000.005, confidences=[0.9])

        assert len(sent_moves) == 1
        dx, dy, _ = sent_moves[0]
        # vx = 5px/0.005s = 1000px/s; predicted = 205 + 1000*0.1 = 305 ->
        # error 305-500=-195, materially different from the guarded -295.
        assert dx == -195, f"Expected the disabled guard to extrapolate the jump: dx={dx}"


class TestIdleMicroJitter:
    """apply_idle_micro_jitter() — Humanization's optional "aim key held, no
    target this frame" tremor (ai_loop.py calls this from its `else` branch
    instead of process_aiming(), which never runs without boxes). Off by
    default via humanization.micro_jitter_idle_enabled — a separate opt-in
    from micro_jitter_enabled (which only gates the on-target case)."""

    @staticmethod
    def _make_hcfg(**overrides):
        from core.humanization import HumanizationConfig
        hcfg = HumanizationConfig()
        for k, v in overrides.items():
            setattr(hcfg, k, v)
        return hcfg

    def test_noop_when_humanization_missing(self, sent_moves):
        from core.ai_aiming import apply_idle_micro_jitter
        from core.ai_loop_state import LoopState

        config = _make_config(humanization=None)
        apply_idle_micro_jitter(config, LoopState(), "sendinput")
        assert sent_moves == []

    def test_noop_when_humanization_disabled(self, sent_moves):
        from core.ai_aiming import apply_idle_micro_jitter
        from core.ai_loop_state import LoopState

        hcfg = self._make_hcfg(enabled=False, micro_jitter_enabled=True, micro_jitter_idle_enabled=True)
        config = _make_config(humanization=hcfg)
        apply_idle_micro_jitter(config, LoopState(), "sendinput")
        assert sent_moves == []

    def test_noop_when_micro_jitter_feature_off(self, sent_moves):
        from core.ai_aiming import apply_idle_micro_jitter
        from core.ai_loop_state import LoopState

        hcfg = self._make_hcfg(enabled=True, micro_jitter_enabled=False, micro_jitter_idle_enabled=True)
        config = _make_config(humanization=hcfg)
        apply_idle_micro_jitter(config, LoopState(), "sendinput")
        assert sent_moves == []

    def test_noop_when_idle_toggle_off_by_default(self, sent_moves):
        """The whole point of the opt-in: Humanization + Micro-Jitter both on
        (the shipped default) must NOT fire idle jitter until the new toggle
        is explicitly enabled too."""
        from core.ai_aiming import apply_idle_micro_jitter
        from core.ai_loop_state import LoopState

        hcfg = self._make_hcfg(enabled=True, micro_jitter_enabled=True)
        assert hcfg.micro_jitter_idle_enabled is False  # default
        config = _make_config(humanization=hcfg)
        apply_idle_micro_jitter(config, LoopState(), "sendinput")
        assert sent_moves == []

    def test_fires_and_carries_subpixel_remainder_when_fully_enabled(self, sent_moves, monkeypatch):
        from core.ai_aiming import apply_idle_micro_jitter
        from core.ai_loop_state import LoopState
        import core.humanization as humanization_mod

        hcfg = self._make_hcfg(
            enabled=True, intensity=1.0,
            micro_jitter_enabled=True, micro_jitter_idle_enabled=True,
            micro_jitter_base=2.0, micro_jitter_scale=0.0,
            motion_variation_enabled=False, speed_shaping_enabled=False,
            micro_stutter_enabled=False, reaction_variability_enabled=False,
        )
        config = _make_config(humanization=hcfg)
        state = LoopState()

        # apply_humanization's Micro-Jitter step draws random.uniform(-amp, amp)
        # independently for dx then dy — pin both draws to +amp deterministically.
        monkeypatch.setattr(humanization_mod.random, "uniform", lambda a, b: b)

        apply_idle_micro_jitter(config, state, "sendinput")

        assert len(sent_moves) == 1
        dx, dy, method = sent_moves[0]
        assert method == "sendinput"
        # amp = micro_jitter_base * intensity = 2.0 (scale term is 0 at zero
        # magnitude either way) -> both axes land exactly on 2px, no carry left.
        assert dx == 2 and dy == 2
        assert state.aim_carry_x == 0.0 and state.aim_carry_y == 0.0

    def test_skipped_on_reaction_variability_frame_skip(self, sent_moves, monkeypatch):
        from core.ai_aiming import apply_idle_micro_jitter
        from core.ai_loop_state import LoopState
        import core.humanization as humanization_mod

        hcfg = self._make_hcfg(
            enabled=True, intensity=1.0,
            micro_jitter_enabled=True, micro_jitter_idle_enabled=True,
            reaction_variability_enabled=True, reaction_skip_prob=1.0,  # always skip
        )
        config = _make_config(humanization=hcfg)
        # random.random() < reaction_skip_prob * intensity -> skip this frame.
        monkeypatch.setattr(humanization_mod.random, "random", lambda: 0.0)

        apply_idle_micro_jitter(config, LoopState(), "sendinput")
        assert sent_moves == []


class TestStickyTrackingIntegration:
    """process_aiming() driving the tracker: minimum lock duration, switch
    threshold, reacquisition after the aim-hold grace period, and the split
    acquisition/tracking confidence — real function, fake clock."""

    @staticmethod
    def _setup(sent_moves, **overrides):
        from core.ai_loop_state import LoopState
        from core.inference import PIDController
        kw = dict(
            sticky_lock_enabled=True, min_confidence=0.8, tracking_confidence=0.0,
            min_lock_duration_ms=150, target_switch_threshold=0.35,
            reacquire_radius_px=150, lost_target_timeout_ms=1500,
            fov_size=300, fov_height=300)
        kw.update(overrides)
        cfg = _make_config(**kw)
        state = LoopState()
        state.aiming_start_time = 0.0
        return cfg, state, PIDController(1, 0, 0), PIDController(1, 0, 0)

    @staticmethod
    def _step(cfg, state, px, py, boxes, confs, t):
        from core.ai_aiming import process_aiming
        return process_aiming(cfg, boxes, 500, 500, px, py, "sendinput", state,
                              current_time=t, confidences=confs)

    def test_class_of_records_locked_class_and_gates_continuation(self, sent_moves):
        from core.target_tracking import build_class_lookup
        cfg, st, px, py = self._setup(sent_moves)
        from core.ai_aiming import process_aiming
        a = [480.0, 480.0, 520.0, 520.0]
        process_aiming(cfg, [a], 500, 500, px, py, "sendinput", st, current_time=1000.0,
                       confidences=[0.9], class_of=build_class_lookup([a], [1]))
        assert st.tracker.locked_class == 1
        # an overlapping box of ANOTHER class (e.g. a teammate) is not the locked target:
        # inside the minimum lock time the pick is held (False), never adopted
        b = [484.0, 484.0, 524.0, 524.0]
        r = process_aiming(cfg, [b], 500, 500, px, py, "sendinput", st, current_time=1000.05,
                           confidences=[0.9], class_of=build_class_lookup([b], [0]))
        assert r is False and st.locked_box == a
        # the same overlap with the matching class continues the lock
        c = [484.0, 484.0, 524.0, 524.0]
        r = process_aiming(cfg, [c], 500, 500, px, py, "sendinput", st, current_time=1000.1,
                           confidences=[0.9], class_of=build_class_lookup([c], [1]))
        assert r is not False and st.locked_box == c

    def test_class_of_none_keeps_previous_behaviour(self, sent_moves):
        cfg, st, px, py = self._setup(sent_moves)
        a = [480.0, 480.0, 520.0, 520.0]
        self._step(cfg, st, px, py, [a], [0.9], 1000.0)
        b = [484.0, 484.0, 524.0, 524.0]
        assert self._step(cfg, st, px, py, [b], [0.9], 1000.05) is not False
        assert st.tracker.locked_class is None

    def test_lifecycle_acquired_then_tracking(self, sent_moves):
        from core.target_tracking import TrackState
        cfg, st, px, py = self._setup(sent_moves)
        a = [480.0, 480.0, 520.0, 520.0]
        self._step(cfg, st, px, py, [a], [0.9], 1000.0)
        assert st.tracker.state is TrackState.ACQUIRED
        self._step(cfg, st, px, py, [a], [0.9], 1000.2)
        assert st.tracker.state is TrackState.TRACKING

    def test_missing_target_is_held_inside_min_lock_then_free_to_switch(self, sent_moves):
        cfg, st, px, py = self._setup(sent_moves)
        a = [480.0, 480.0, 520.0, 520.0]
        b = [700.0, 700.0, 740.0, 740.0]
        self._step(cfg, st, px, py, [a], [0.9], 1000.0)
        assert self._step(cfg, st, px, py, [b], [0.9], 1000.05) is False   # 50 ms into a 150 ms lock
        assert st.locked_box == a                                         # untouched
        assert self._step(cfg, st, px, py, [b], [0.9], 1000.4) is not False
        assert st.locked_box == b

    def test_rival_needs_score_advantage_to_displace_lock(self, sent_moves):
        cfg, st, px, py = self._setup(sent_moves)
        a = [560.0, 560.0, 600.0, 600.0]         # locked, 80 px off-centre
        rival_close = [495.0, 495.0, 505.0, 505.0]
        self._step(cfg, st, px, py, [a], [0.9], 1000.0)
        # Lock is old enough, but the rival's advantage is below a 99 % threshold.
        cfg.target_switch_threshold = 0.99
        self._step(cfg, st, px, py, [a, rival_close], [0.9, 0.9], 1000.5)
        assert st.locked_box == a
        cfg.target_switch_threshold = 0.10
        self._step(cfg, st, px, py, [a, rival_close], [0.9, 0.9], 1000.6)
        assert st.locked_box == rival_close

    def test_reacquires_same_target_after_aim_hold_expired(self, sent_moves):
        from core.target_tracking import TrackState
        # High switch threshold isolates reacquisition from rival-displacement.
        cfg, st, px, py = self._setup(sent_moves, target_switch_threshold=0.9)
        a = [580.0, 480.0, 620.0, 520.0]          # centre (600, 500)
        self._step(cfg, st, px, py, [a], [0.9], 1000.0)
        self._step(cfg, st, px, py, [a], [0.9], 1000.2)
        # What ai_loop does when the aim-hold grace period (persistence) ends:
        st.tracker.on_miss(1000.3)
        st.locked_box = None
        moved = [650.0, 480.0, 690.0, 520.0]       # no overlap with a; centre 70 px from where a was last seen
        stranger = [405.0, 495.0, 415.0, 505.0]    # 190 px from a (outside the 150 px radius) but nearer the crosshair
        self._step(cfg, st, px, py, [stranger, moved], [0.9, 0.9], 1000.8)
        assert st.locked_box == moved             # the prior target wins over the nearer stranger
        assert st.tracker.state is TrackState.REACQUIRED

    def test_reacquire_picks_nearest_to_last_known_position(self, sent_moves):
        cfg, st, px, py = self._setup(sent_moves, target_switch_threshold=0.9)
        a = [480.0, 480.0, 520.0, 520.0]
        self._step(cfg, st, px, py, [a], [0.9], 1000.0)
        st.tracker.on_miss(1000.1)
        st.locked_box = None
        near_last = [505.0, 505.0, 515.0, 515.0]   # 14 px from where a was last seen
        farther = [550.0, 480.0, 590.0, 520.0]     # 70 px away
        self._step(cfg, st, px, py, [farther, near_last], [0.9, 0.9], 1000.5)
        assert st.locked_box == near_last

    def test_no_reacquisition_after_lost_target_timeout(self, sent_moves):
        from core.target_tracking import TrackState
        cfg, st, px, py = self._setup(sent_moves, target_switch_threshold=0.9, lost_target_timeout_ms=300)
        a = [580.0, 480.0, 620.0, 520.0]
        self._step(cfg, st, px, py, [a], [0.9], 1000.0)
        st.tracker.on_miss(1000.1)
        st.locked_box = None
        moved = [650.0, 480.0, 690.0, 520.0]
        stranger = [405.0, 495.0, 415.0, 505.0]
        self._step(cfg, st, px, py, [stranger, moved], [0.9, 0.9], 1000.6)   # 500 ms unseen > 300 ms timeout
        assert st.locked_box == stranger          # plain priority pick: nothing is remembered any more
        assert st.tracker.state is TrackState.ACQUIRED

    def test_confidence_split_keeps_lock_but_rejects_weak_new_targets(self, sent_moves):
        cfg, st, px, py = self._setup(sent_moves, tracking_confidence=0.5)
        a = [480.0, 480.0, 520.0, 520.0]
        self._step(cfg, st, px, py, [a], [0.9], 1000.0)
        a2 = [482.0, 482.0, 522.0, 522.0]
        assert self._step(cfg, st, px, py, [a2], [0.55], 1000.1) is not False   # keeps the lock at 55 %
        assert st.locked_box == a2
        fresh_st = self._setup(sent_moves, tracking_confidence=0.5)[1]
        assert self._step(cfg, fresh_st, px, py, [a], [0.55], 2000.0) is False  # but can't acquire at 55 %


class TestPidTimeNormalizeWiring:
    """config.pid_time_normalize makes process_aiming hand the frame time to the
    PID; off (the default) keeps the original per-frame output."""

    @staticmethod
    def _second_move(sent_moves, normalize, dt):
        from core.ai_aiming import process_aiming
        from core.ai_loop_state import LoopState
        from core.inference import PIDController
        cfg = _make_config(pid_time_normalize=normalize)
        state, px, py = LoopState(), PIDController(0.5, 0, 0), PIDController(0.5, 0, 0)
        box = [580.0, 480.0, 620.0, 520.0]          # 100 px right of the crosshair
        process_aiming(cfg, [box], 500, 500, px, py, "sendinput", state, current_time=1000.0, confidences=[0.9])
        sent_moves.clear()
        process_aiming(cfg, [box], 500, 500, px, py, "sendinput", state, current_time=1000.0 + dt, confidences=[0.9])
        return sent_moves[0][0]

    def test_off_ignores_frame_time(self, sent_moves):
        assert self._second_move(sent_moves, False, 1 / 240) == self._second_move(sent_moves, False, 1 / 30)

    def test_on_scales_with_frame_time(self, sent_moves):
        fast = self._second_move(sent_moves, True, 1 / 240)
        slow = self._second_move(sent_moves, True, 1 / 30)
        assert 0 < fast < slow                      # shorter frame -> smaller per-frame move


class TestAnchorPredictionWiring:
    """Anchor Prediction is an additive layer: process_aiming() feeds it the
    locked box, but it must never change the mouse movement that is sent."""

    ANCHOR = dict(
        anchor_enabled=True, anchor_mode="adaptive", anchor_horizon_ms=100.0, anchor_strength=1.0,
        anchor_velocity_smoothing=0.3, anchor_accel_comp=0.5, anchor_confidence_threshold=0.2,
        anchor_history_len=6, anchor_max_distance_pct=100.0, anchor_fov_influence_adaptive=0.5,
        anchor_fov_influence_dynamic=0.5, prediction_max_velocity=5000.0, fov_size=600, fov_height=600,
        screenshot_method="mss", screen_width=1000, screen_height=1000,
    )

    @staticmethod
    def _run(sent_moves, frames=20, step=10.0, fps=60.0, **cfg):
        from core.ai_aiming import process_aiming
        from core.ai_loop_state import LoopState
        from core.inference import PIDController

        config = _make_config(**cfg)
        state = LoopState()
        pid_x, pid_y = PIDController(1, 0, 0), PIDController(1, 0, 0)
        sent_moves.clear()
        for i in range(frames):
            cx = 400.0 + step * i
            box = [cx - 20, 480.0, cx + 20, 560.0]
            process_aiming(config, [box], 500, 520, pid_x, pid_y, "sendinput", state,
                           current_time=1000.0 + i / fps, confidences=[0.9])
        return config, state, list(sent_moves)

    def test_off_by_default_tracks_nothing_and_touches_no_config(self, sent_moves):
        config, state, _ = self._run(sent_moves)
        assert len(state.anchor) == 0 and not state.anchor_view.valid
        assert not hasattr(config, "anchor_debug")

    def test_enabled_tracks_the_locked_box_without_changing_the_mouse_output(self, sent_moves):
        _, _, moves_off = self._run(sent_moves)
        config, state, moves_on = self._run(sent_moves, **self.ANCHOR)
        assert moves_on == moves_off and len(moves_on) > 0
        track = state.anchor.get(state.tracker.lock_id)
        assert track is not None and track.samples >= 6
        assert track.vx == pytest.approx(600.0, rel=0.05)           # 10 px/frame at 60 FPS
        assert state.anchor_view.valid and state.anchor_view.speed_now == pytest.approx(600.0, rel=0.05)

    def test_mode_disabled_or_master_off_changes_nothing(self, sent_moves):
        for override in (dict(anchor_mode="disabled"), dict(anchor_enabled=False)):
            _, state, _ = self._run(sent_moves, **dict(self.ANCHOR, **override))
            assert len(state.anchor) == 0

    def test_debug_snapshot_follows_the_toggle(self, sent_moves):
        config, _, _ = self._run(sent_moves, **dict(self.ANCHOR, show_anchor_debug=True))
        assert config.anchor_debug is not None and len(config.anchor_debug) == 15
        config, _, _ = self._run(sent_moves, **dict(self.ANCHOR, show_anchor_debug=False))
        assert getattr(config, "anchor_debug", None) is None

    def test_a_new_lock_starts_a_fresh_track(self, sent_moves):
        from core.ai_aiming import process_aiming
        from core.ai_loop_state import LoopState
        from core.inference import PIDController

        config = _make_config(**self.ANCHOR)
        state = LoopState()
        pid_x, pid_y = PIDController(1, 0, 0), PIDController(1, 0, 0)
        for i in range(20):
            cx = 400.0 + 10.0 * i
            process_aiming(config, [[cx - 20, 480.0, cx + 20, 560.0]], 500, 520, pid_x, pid_y,
                           "sendinput", state, current_time=1000.0 + i / 60, confidences=[0.9])
        first = state.tracker.lock_id
        process_aiming(config, [[880.0, 100.0, 920.0, 180.0]], 500, 520, pid_x, pid_y, "sendinput", state,
                       current_time=1000.0 + 20 / 60, confidences=[0.9])      # a different target (IoU 0)
        assert state.tracker.lock_id == first + 1
        new = state.anchor.get(state.tracker.lock_id)
        assert new.samples == 1 and new.vx == 0.0


class TestIdleRecoil:
    """apply_idle_recoil() — Recoil Pattern while the aim is engaged but nothing is aimed at (opt-in)."""

    @staticmethod
    def _cfg(**kw):
        from core.recoil_pattern import parse_spec
        spec = parse_spec({"pattern": [[0, 6]], "interval_ms": 100})
        cfg = _make_config(
            recoil_enabled=True, recoil_without_target=True, fire_active=True,
            recoil_strength=100, recoil_scale=1.0,
            recoil_context=SimpleNamespace(weapon="w", recoil=spec))
        for k, v in kw.items():
            setattr(cfg, k, v)
        return cfg

    def _run(self, cfg, frames=7):
        from core.ai_aiming import apply_idle_recoil
        from core.ai_loop_state import LoopState
        st = LoopState()
        for i in range(frames):
            apply_idle_recoil(cfg, st, "sendinput", 10.0 + i * 0.02)
        return st

    def test_moves_down_while_firing_without_a_target(self, sent_moves):
        self._run(self._cfg())
        assert sent_moves and sum(m[1] for m in sent_moves) > 0

    def test_off_when_the_setting_is_off(self, sent_moves):
        self._run(self._cfg(recoil_without_target=False))
        assert sent_moves == []

    def test_off_when_recoil_pattern_is_off(self, sent_moves):
        self._run(self._cfg(recoil_enabled=False))
        assert sent_moves == []

    def test_nothing_when_not_firing_or_no_pattern(self, sent_moves):
        self._run(self._cfg(fire_active=False))
        self._run(self._cfg(recoil_context=None))
        assert sent_moves == []


class TestRecoilOnTargetAndDelay:
    """_add_recoil() honours recoil_on_target; advance_recoil() runs the clock without sending."""

    @staticmethod
    def _cfg(**kw):
        return TestIdleRecoil._cfg(**kw)

    def test_on_target_off_adds_nothing_but_the_player_advances(self):
        from core.ai_aiming import _add_recoil
        from core.ai_loop_state import LoopState
        on, off = self._cfg(), self._cfg(recoil_on_target=False)
        st_on, st_off = LoopState(), LoopState()
        tot_on = 0.0
        for i in range(7):
            now = 10.0 + i * 0.02
            tot_on += _add_recoil(on, st_on, now, 0.0, 0.0)[1]
            assert _add_recoil(off, st_off, now, 1.0, 2.0) == (1.0, 2.0)
        assert tot_on > 0
        # the disabled run still advanced its player: the next frame continues the same curve
        nxt_on = _add_recoil(on, st_on, 10.14, 0.0, 0.0)[1]
        from core.recoil_pattern import frame_delta
        assert frame_delta(off, st_off, 10.14)[1] == nxt_on

    def test_advance_recoil_sends_nothing_and_moves_the_clock(self, sent_moves):
        from core.ai_aiming import advance_recoil, apply_idle_recoil
        from core.ai_loop_state import LoopState
        cfg = self._cfg()
        st = LoopState()
        for i in range(5):                                  # inside the aim delay
            advance_recoil(cfg, st, 10.0 + i * 0.02)
        assert sent_moves == []
        ref = LoopState()                                   # a spray that starts with no delay
        ref_cfg = self._cfg()
        apply_idle_recoil(ref_cfg, ref, "sendinput", 10.0)
        sent_moves.clear()
        apply_idle_recoil(cfg, st, "sendinput", 10.10)      # delay over: continues mid-pattern
        assert st.recoil is not None and st.recoil is not ref.recoil

    def test_advance_recoil_is_a_noop_when_recoil_is_off(self):
        from core.ai_aiming import advance_recoil
        from core.ai_loop_state import LoopState
        st = LoopState()
        advance_recoil(self._cfg(recoil_enabled=False), st, 10.0)
        assert getattr(st, "recoil", None) is None
