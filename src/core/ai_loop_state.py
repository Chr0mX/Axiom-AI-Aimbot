from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

from .aim_arc import ArcState
from .aim_snap import SnapState
from .anchor_prediction import AnchorBank, AnchorView, FovAdjuster
from .target_tracking import TargetTracker


@dataclass
class LoopState:
    """Status management for AI loop"""

    last_pid_update: float = 0.0

    last_method_check_time: float = 0.0
    cached_mouse_move_method: str = 'mouse_event'

    pid_check_interval: float = 1.0
    method_check_interval: float = 2.0

    aiming_start_time: float = 0.0

    # Sticky target lock — hold the selected target across short detection gaps.
    # locked_box/locked_confidence are updated on every successful selection
    # (regardless of sticky_lock_enabled) so callers can read back what aiming
    # actually picked this frame; only *acting* on a hold across a gap is
    # gated by sticky_lock_enabled elsewhere.
    locked_box: Optional[List[float]] = field(default=None)
    locked_confidence: float = 0.0
    no_detection_frames: int = 0

    # FOV-reduce-on-target — the timestamp the current lock's shrink ramp
    # started at; 0.0 means "no ramp running right now." Set once, on the
    # None→non-None edge of locked_box, not every frame the target stays
    # locked — see ai_loop.py's fov filtering call site for why that
    # distinction matters (same class of continuous-reset bug already fixed
    # once for the MAKCU disengage delay: setting it every frame would pin
    # elapsed-time-since-acquisition near zero forever and the ramp could
    # never progress). Left non-zero for the entire lock once armed — the
    # FOV ramps from full size down to fov_min_size_pct% over
    # fov_min_size_duration seconds, then simply stays at the minimum
    # (compute_effective_fov() clamps ramp progress at 1.0) for the rest of
    # the lock; only losing the lock resets this back to 0.0 so the next
    # acquisition starts its own fresh ramp from full size.
    fov_reduce_since: float = 0.0

    # Smoothed FOV scale (1.0 = full configured size, fov_min_size_pct/100 =
    # fully shrunk), slewed toward a per-mode target at a rate derived from
    # elapsed time — see compute_effective_fov(). fov_last_t is the previous
    # call's timestamp (0.0 = none yet); fov_lost_since is when the lock was
    # released, so the expansion delay can be measured (0.0 = not releasing).
    fov_scale: float = 1.0
    fov_last_t: float = 0.0
    fov_lost_since: float = 0.0
    fov_dist: Optional[float] = None   # FOV: Radius = Distance Adaptive — jitter-filtered crosshair distance (None = no lock)
    retained_last_t: float = 0.0  # last time that stretch was evaluated (stale-gap detection)
    retained_since: float = 0.0   # start of the current track-only (outside control FOV) stretch; 0 = not retained

    # Lock lifecycle (SEARCHING/ACQUIRED/TRACKING/TEMPORARILY_LOST/REACQUIRED/
    # RELEASED) and the smoothed confidence/stability/motion signals the
    # adaptive and dynamic FOV modes read. See core/target_tracking.py.
    tracker: TargetTracker = field(default_factory=TargetTracker)

    # Anchor prediction (core/anchor_prediction.py) — only touched while
    # anchor_active(config); `anchor` holds one track per lock id, `anchor_view`
    # the FOV-relevant numbers derived from the newest prediction, and
    # `anchor_fov` the smoothed Adaptive/Dynamic FOV corrections.
    anchor: AnchorBank = field(default_factory=AnchorBank)
    anchor_view: AnchorView = field(default_factory=AnchorView)
    anchor_fov: FovAdjuster = field(default_factory=FovAdjuster)
    anchor_params_t: float = 0.0
    # Anchor FOV controller (core/anchor_fov.py), created lazily, only used in that mode.
    afov: Any = None
    # Target relationship analysis (core/target_relations.py), created lazily, only used while
    # proximity_enabled.
    relations: Any = None
    # Weapon/optic context for the recoil pattern (core/weapon_context.py): tracker + last poll time.
    weapon_ctx: Any = None
    weapon_ctx_t: float = 0.0
    # Recoil pattern playback (core/recoil_pattern.py), created lazily.
    recoil: Any = None

    # Y-reduce velocity gate — track target Y position across frames to estimate vy.
    aim_y_last_target_y: float = 0.0
    aim_y_last_target_t: float = 0.0

    # Camera motion compensation — global scene shift estimated by phase correlation in
    # _preprocess_worker; written there, read in process_aiming to cancel shake-induced error.
    cam_shift_x: float = 0.0
    cam_shift_y: float = 0.0

    # Running integral of cam_shift_x/y — a free-running "camera position
    # relative to an arbitrary reference frame," accumulated once per
    # _preprocess_worker tick alongside cam_shift_x/y itself. process_aiming
    # subtracts this from the raw detected target position before handing it
    # to the velocity predictor/Kalman filter, so their frame-to-frame deltas
    # reflect true target motion rather than apparent motion caused by the
    # aimbot's own correction or camera shake/recoil; the same drift is added
    # back before the PID error is computed (which must stay in real, current
    # screen coordinates). Its absolute value is meaningless — only frame-to-
    # frame consistency matters — so no reset is needed on target loss, only
    # when cam_motion_comp_enabled itself is off (mirrors cam_shift_x/y).
    cam_drift_x: float = 0.0
    cam_drift_y: float = 0.0

    # When the frame now being aimed at was captured (time.perf_counter()),
    # carried from the capture worker through the tensor queue. 0.0 = unknown.
    frame_capture_t: float = 0.0

    # Timestamp the current lock was acquired — set once on a genuinely new
    # target (the same "is this a continuation of the previous pick"
    # _box_iou() check already used for aim_y_last_target_t below), not every
    # frame the target stays locked. Drives process_aiming()'s brief
    # acquisition-phase guard: for _ACQUISITION_GUARD_S after this timestamp,
    # the predictor/Kalman are kept re-bootstrapping instead of accumulating
    # normally, so the crosshair's own snap onto a fresh target is never
    # misread as the target moving. Unconditional (not gated by any feature
    # flag) — unlike fov_reduce_since, which resets to 0 whenever its own
    # feature is off, this always tracks the true lock-acquisition time.
    lock_acquired_t: float = 0.0

    # Custom aim part "Snap First" (core/aim_snap.py): per-lock phase machine, reset on every fresh lock / target loss.
    snap: SnapState = field(default_factory=SnapState)

    # Experimental Lateral Arc (core/aim_arc.py): per-lock state, reset with the snap state.
    arc: ArcState = field(default_factory=ArcState)

    # Sub-pixel carry — accumulates the fractional remainder that integer truncation
    # discards each frame so micro-corrections are never silently lost and the
    # crosshair converges exactly onto the aim point. Applies to all mouse backends.
    aim_carry_x: float = 0.0
    aim_carry_y: float = 0.0
    aim_ema_x: float = 0.0
    aim_ema_y: float = 0.0
    last_mouse_speed_px_s: float = 0.0
    last_aim_dt: float = 0.0
    sticky_last_t: float = 0.0
