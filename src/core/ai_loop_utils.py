from __future__ import annotations

import math
import queue
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from .anchor_fov import anchor_fov_active
from .anchor_prediction import anchor_active
from .config import EXTERNAL_CAPTURE_METHODS
from .target_tracking import box_iou, clamp, clamp01, edge_ratio as _edge_ratio, find_continuation, lost_timeout_s

if TYPE_CHECKING:
    from .config import Config
    from .ai_loop_state import LoopState


def get_capture_dimensions(config: Config) -> Tuple[int, int]:
    """Get active capture dimensions based on screenshot backend."""

    screenshot_method = str(getattr(config, 'screenshot_method', 'mss')).lower()

    if screenshot_method == 'uvc':
        # "Fixed" crop mode freezes a centered detect_range_size square as
        # the capture size, for every uvc_capture_method:
        #   - ffmpeg: the subprocess itself crops+outputs only that square,
        #     so far less data crosses the subprocess pipe.
        #   - dshow/msmf: UVCCapture freezes which region grab() slices out
        #     of the in-process frame instead of recomputing it live.
        # Either way, reporting the frozen size here (same trick already
        # used for a pre-cropped UDP stream) makes calculate_detection_
        # region()'s region math naturally resolve to a full-frame no-op
        # crop against the already-cropped frame, with no special-casing
        # needed in grab().
        if str(getattr(config, 'uvc_crop_mode', 'dynamic')).lower() == 'fixed':
            crop_size = int(getattr(config, 'detect_range_size', 0) or 0) & ~1
            if crop_size > 0:
                return crop_size, crop_size
        # Prefer the actual negotiated resolution over the user-configured
        # request. Most UVC/webcam drivers only support a fixed set of
        # standard modes and silently negotiate to the nearest one if the
        # exact requested uvc_width/uvc_height isn't available, so the real
        # captured frame can differ from what was asked for. Using the
        # requested size here desyncs every downstream consumer of these
        # dimensions from the actual frame — most visibly the Web ESP web
        # overlay, whose "screen" w/h the browser client scales every drawn
        # box/FOV/crosshair against (esp_server.py's _build_snapshot() /
        # app.js's scale calc), but also update_crosshair_position()'s
        # crosshair-center assumption and calculate_detection_region()'s
        # actual model-input crop. Same "actual over requested" pattern the
        # udp branch below already uses for udp_width/udp_height. 0 means
        # not yet negotiated (no frame received yet); fall back to the
        # requested value only in that case.
        cap_w = int(getattr(config, 'uvc_actual_width', 0) or 0)
        cap_h = int(getattr(config, 'uvc_actual_height', 0) or 0)
        if cap_w > 0 and cap_h > 0:
            return cap_w, cap_h
        cap_w = int(getattr(config, 'uvc_width', 0) or 0)
        cap_h = int(getattr(config, 'uvc_height', 0) or 0)
        if cap_w > 0 and cap_h > 0:
            return cap_w, cap_h
    elif screenshot_method == 'ndi':
        cap_w = int(getattr(config, 'ndi_width', 0) or 0)
        cap_h = int(getattr(config, 'ndi_height', 0) or 0)
        if cap_w > 0 and cap_h > 0:
            return cap_w, cap_h
    elif screenshot_method == 'udp':
        # Unlike uvc_width/ndi_width (user-configured), udp_width/udp_height
        # track the actual live stream resolution — the sender (e.g. an OBS
        # udp_stream_filter crop) can change it at any time. Falling back to
        # the full desktop resolution here (as if unconditionally reached)
        # would size the detection region against a canvas the stream no
        # longer matches, e.g. a stream cropped to 640x640: the region would
        # land outside the actual frame, UdpCapture.grab() would return None
        # every frame, and inference FPS would drop to 0.
        cap_w = int(getattr(config, 'udp_width', 0) or 0)
        cap_h = int(getattr(config, 'udp_height', 0) or 0)
        if cap_w > 0 and cap_h > 0:
            return cap_w, cap_h
    # getattr (not direct attribute access) so this stays safe against
    # partial/stub config objects — e.g. esp_server.py's test suite
    # deliberately calls this against a bare `class Empty: pass` to prove
    # the snapshot builder never crashes on a missing/incomplete config.
    return int(getattr(config, 'width', 1920)), int(getattr(config, 'height', 1080))


def apply_cam_shift_deadzone(value: float, threshold: float) -> float:
    """Zero out `value` if its magnitude is below `threshold`; otherwise
    return it unchanged.

    Used by ai_loop.py's _preprocess_worker to gate what accumulates into
    state.cam_drift_x/y (the running integral of the phase-correlation-
    measured per-frame shift that ai_aiming.py's camera-drift-compensated
    prediction subtracts from the raw target position before it reaches the
    velocity predictor/Kalman filter). That integral feeds a
    frame-to-frame-differenced, then horizon-extrapolated, signal, so
    phase correlation's own measurement noise floor (quantization from the
    the capture downsample, sensor/compression noise) gets
    amplified in a way the existing one-frame PID-error use of
    state.cam_shift_x/y itself (unfiltered, not differenced or
    extrapolated) never showed. Deadzoning here — only accumulating a
    shift big enough to plausibly be real motion — fixed a reported wobble
    without touching that unrelated, unfiltered PID-error path.
    """
    return value if abs(value) >= threshold else 0.0


def aim_start_delay_elapsed(config: Config, aiming_start_time: float, current_time: float) -> bool:
    """Whether aim_start_delay_ms has passed since aiming engaged.

    aiming_start_time is LoopState.aiming_start_time — set on the frame aim
    engages and cleared to 0.0 when it disengages, so every fresh press
    restarts the delay.
    """
    delay_s = float(getattr(config, 'aim_start_delay_ms', 0) or 0) / 1000.0
    if delay_s <= 0.0:
        return True
    if aiming_start_time <= 0.0:
        return False
    return current_time - aiming_start_time >= delay_s


def fov_follow_effective(config: Config) -> bool:
    """Whether the FOV actually follows the mouse: the setting, unless the capture is an
    external feed. The saved setting is never rewritten (the GUI only hides its card), so
    switching back to mss/dxcam restores the user's choice."""
    return bool(getattr(config, 'fov_follow_mouse', False)) and \
        str(getattr(config, 'screenshot_method', 'mss')).lower() not in EXTERNAL_CAPTURE_METHODS


def cuda_io_binding_effective(config: Config, providers=()) -> bool:
    """Whether a session running on ``providers`` uses CUDA IO binding: always on CUDA and TensorRT, never
    elsewhere. It used to be a user switch (off by default for plain CUDA, forced on under TensorRT); the
    runtime already falls back to ``model.run`` when binding fails, so there is nothing left to choose.
    ``config`` is kept for the call signature."""
    return any('Tensorrt' in str(p) or 'CUDA' in str(p) for p in providers)


def update_crosshair_position(config: Config, half_width: int, half_height: int) -> None:
    """Update crosshair position"""

    if fov_follow_effective(config):
        try:
            import win32api
            x, y = win32api.GetCursorPos()
            config.crosshairX, config.crosshairY = x, y
        except (OSError, RuntimeError):
            config.crosshairX, config.crosshairY = half_width, half_height
    else:
        config.crosshairX, config.crosshairY = half_width, half_height


def _replace_queue_contents(q: queue.Queue, item) -> None:
    try:
        while True:
            q.get_nowait()
    except queue.Empty:
        pass
    try:
        q.put_nowait(item)
    except queue.Full:
        pass


def clear_queues(
    boxes_queue: queue.Queue,
    confidences_queue: queue.Queue,
    auto_fire_queue: queue.Queue | None = None,
) -> None:
    """Replace everything queued for the overlay (and auto-fire, if given)
    with a single empty result, so no consumer can act on a stale one."""

    _replace_queue_contents(boxes_queue, [])
    _replace_queue_contents(confidences_queue, [])
    if auto_fire_queue is not None:
        _replace_queue_contents(auto_fire_queue, [])


def put_latest(q: queue.Queue, item, timeout: float = 0.0) -> None:
    """Put *item*, waiting up to *timeout* for room; if the consumer still
    hasn't made room, evict whatever is queued instead of dropping *item*.

    The wait keeps the producer paced to the consumer. Evicting the old entry
    rather than the new one is what keeps a real-time consumer from being
    handed a frame that sat in the queue while it wasn't reading — e.g. the
    whole time the aim key was released.
    """
    try:
        if timeout > 0:
            q.put(item, timeout=timeout)
        else:
            q.put_nowait(item)
        return
    except queue.Full:
        pass
    try:
        q.get_nowait()
    except queue.Empty:
        pass
    try:
        q.put_nowait(item)
    except queue.Full:
        pass


def get_effective_detect_range_size(
    config: Config, capture_dims: Tuple[int, int] | None = None,
) -> int:
    """detect_range_size actually usable for detection, clamped to the
    active capture method's own live dimensions.

    config.detect_range_size is only validated (config.py's
    _validate_detect_range_size) against config.height — the full desktop
    height. For 'uvc'/'ndi'/'udp', where the live capture frame can be far
    smaller than the desktop (e.g. a small UDP crop), that leaves the raw
    field free to hold a value the actual capture frame can't satisfy.
    calculate_detection_region() has always clamped it down further, per
    frame, against get_capture_dimensions() — this factors that same
    clamp out so any other consumer (e.g. the Web ESP snapshot) reports
    the same effective size instead of the raw, potentially-too-large one.

    capture_dims lets a caller that already has (capture_width,
    capture_height) pass them through instead of triggering a second
    get_capture_dimensions() call for the same frame.
    """
    capture_width, capture_height = (
        capture_dims if capture_dims is not None else get_capture_dimensions(config)
    )
    detection_size = int(getattr(config, 'detect_range_size', capture_height))
    # getattr (not direct attribute access) — unlike calculate_detection_region()'s
    # original inline version of this formula (only ever called with a real,
    # fully-populated Config from ai_loop.py), this helper is also called from
    # esp_server.py's snapshot builder, which must tolerate a bare/incomplete
    # config object (see test_snapshot_handles_empty_and_missing).
    fov_size = int(getattr(config, 'fov_size', 0) or 0)
    # fov_height defaults to fov_size (not 0) so a config that predates
    # fov_height, or a bare stub missing it, still behaves like the square
    # FOV this clamp originally assumed.
    fov_height = int(getattr(config, 'fov_height', fov_size) or fov_size)
    # Clamp against both dimensions, not just height — a capture source
    # narrower than tall (portrait UVC/NDI/UDP feed) would otherwise let
    # detection_size exceed capture_width, and region_width below would then
    # get clamped smaller than region_height, silently producing a
    # non-square region and defeating the square fast-preprocess path.
    # The lower bound is max(fov_size, fov_height) — the square detection
    # region must contain the whole FOV rectangle, not just its width.
    return max(fov_size, fov_height, min(int(capture_height), int(capture_width), detection_size))


# A gap longer than this between calls (idle branch, app pause) means the clock
# is stale: treat it as "no time passed" instead of letting the FOV jump its
# whole travel in one call.
_MAX_FOV_DT_S = 1.0


def _slew(scale: float, target: float, down_s: float, up_s: float, span: float, dt: float) -> float:
    """Move ``scale`` toward ``target`` no faster than the configured times.

    ``down_s``/``up_s`` are the seconds a full ``span`` of travel takes when
    shrinking/growing (<= 0 means instant). Rate-limiting on elapsed time is
    what keeps the FOV from jumping or oscillating whatever the inference FPS.
    """
    if not math.isfinite(dt) or dt < 0.0 or dt > _MAX_FOV_DT_S:
        dt = 0.0
    if target < scale:
        if down_s <= 0.0:
            return target
        return max(target, scale - span / down_s * dt)
    if up_s <= 0.0:
        return target
    return min(target, scale + span / up_s * dt)


# Dynamic safeguards: speed/turn EMAs start at 0 on a fresh lock, which reads as
# "perfectly steady". Until the lock is this old their quality terms are blended
# from a neutral prior (0.5) to the measured value. ~2 speed time-constants.
_DYN_SETTLE_S = 0.5
_DYN_PRIOR_Q = 0.5


def _fov_tightness(mode: str, config: Config, state: LoopState, now: Optional[float] = None) -> float:
    """0..1 — how far toward the minimum FOV the current tracking quality
    justifies (1 = fully shrunk). Reads only smoothed tracker signals."""
    tr = state.tracker
    floor = float(getattr(config, 'tracking_confidence', 0.0) or 0.0) or float(
        getattr(config, 'min_confidence', 0.8))
    conf_q = clamp01(0.5 + (tr.conf_ema - floor) * 5.0)   # at the keep-bar: 0.5, 0.1 above: 1.0
    stab_q = clamp01((tr.stab_ema - 0.3) / 0.5)            # frame-to-frame box overlap
    quality = 0.4 * conf_q + 0.3 * stab_q + 0.3 * tr.hit_ema
    # The tracker's smoothed edge/speed/turn signals. With Anchor Prediction on,
    # they are nudged by what the predicted box says is about to happen
    # (core/anchor_prediction.py FovAdjuster); off, they are the raw values.
    if fov_old_active(config):
        # "FOV Behaviour: Old" (Adaptive / Dynamic) - the original 1f774e0 signals: per-frame speed/turn (Dynamic
        # only reads those) and the edge ratio without the noise gate.
        sig_edge, sig_speed, sig_turn = tr.edge_ratio_raw, tr.speed_frame_ema, tr.turn_ema
    else:
        sig_edge, sig_speed, sig_turn = tr.edge_ratio, tr.speed_ema, tr.turn_w_ema
    edge_r, speed_e, turn_e = sig_edge, sig_speed, sig_turn
    if now is not None and anchor_active(config):
        fov_ref_a = max(1.0, float(getattr(config, 'fov_size', 0) or 1))
        adj = state.anchor_fov
        adj.update(state.anchor_view, sig_edge, sig_speed, sig_turn, fov_ref_a,
                   float(getattr(config, 'anchor_fov_influence_adaptive', 0.5)),
                   float(getattr(config, 'anchor_fov_influence_dynamic', 0.5)), now)
        edge_r += adj.edge_adj                  # Adaptive influence (also the Dynamic Safeguards edge cap)
        if mode == 'dynamic':
            speed_e += adj.speed_adj            # Dynamic influence
            turn_e += adj.turn_adj
    if mode == 'dynamic':
        fov_ref = max(1.0, float(getattr(config, 'fov_size', 0) or 1))
        motion_q = clamp01(1.0 - (speed_e / fov_ref) / 1.5)  # >1.5 FOV widths/s = rapid
        turn_q = clamp01(1.0 - turn_e * 2.0)                 # sudden direction change
        safe = bool(getattr(config, 'fov_dynamic_safeguards', False))
        if safe and now is not None:
            w = clamp01(tr.lock_age(now) / _DYN_SETTLE_S)      # 0 = brand new, 1 = settled
            motion_q = _DYN_PRIOR_Q + w * (motion_q - _DYN_PRIOR_Q)
            turn_q = _DYN_PRIOR_Q + w * (turn_q - _DYN_PRIOR_Q)
        quality = 0.30 * motion_q + 0.25 * turn_q + 0.15 * conf_q + 0.15 * tr.hit_ema + 0.15 * stab_q
        tight = clamp01((quality - 0.5) / 0.4)
        if safe:       # boundary safety is a hard limit, not another weighted term
            tight = min(tight, clamp01((0.9 - edge_r) / 0.45))
        return tight
    edge_q = clamp01((0.9 - edge_r) / 0.45)      # near the FOV boundary -> expand
    return min(edge_q, clamp01((quality - 0.5) / 0.4))


def compute_effective_fov(config: Config, state: LoopState, current_time: float) -> Tuple[int, int]:
    """FOV width/height actually in effect this frame, applying "Reduce FOV
    on Active Target" (fov_reduce_on_target_enabled) on top of the
    configured fov_size/fov_height.

    ``fov_shrink_mode`` selects what the shrink target is while a lock is held:

    * ``fixed``    — always fov_min_size_pct%.
    * ``adaptive`` — between full and minimum, from the target's distance to
      the FOV centre plus smoothed confidence/stability (stable + central
      contracts; near the edge or shaky expands).
    * ``dynamic``  — from target speed and direction changes plus smoothed
      confidence, detection consistency and stability.

    Every mode moves ``state.fov_scale`` toward its target at a rate fixed by
    elapsed time: shrinking takes ``fov_min_size_duration`` s for the full
    travel, growing takes ``fov_recovery_duration_ms``. After the lock is
    released the FOV waits ``fov_expand_delay_ms`` before recovering. A zero
    duration means instant. The getattr fallbacks below are the original
    behaviour (fixed mode, instant recovery) so configs/stubs that predate the
    modes are unchanged.

    ``state.fov_reduce_since`` is still armed exactly once on the None ->
    non-None edge of ``state.locked_box`` (and zeroed when the lock is lost or
    the feature is off) — see LoopState.fov_reduce_since.
    """
    full_size = int(getattr(config, 'fov_size', 0) or 0)
    full_height = int(getattr(config, 'fov_height', full_size) or full_size)

    if not getattr(config, 'fov_reduce_on_target_enabled', False):
        state.fov_reduce_since = 0.0
        state.fov_scale = 1.0
        state.fov_last_t = 0.0
        state.fov_lost_since = 0.0
        return full_size, full_height

    dt = max(0.0, current_time - state.fov_last_t) if state.fov_last_t > 0.0 else 0.0
    if not math.isfinite(dt) or dt > _MAX_FOV_DT_S:
        dt = 0.0
    state.fov_last_t = current_time

    pct = getattr(config, 'fov_min_size_pct', 100.0)
    pct = float(pct) if isinstance(pct, (int, float)) and math.isfinite(pct) else 100.0
    min_scale = max(0.01, min(1.0, pct / 100.0))
    span = 1.0 - min_scale
    shrink_s = float(getattr(config, 'fov_min_size_duration', 0.0) or 0.0)
    recovery_s = float(getattr(config, 'fov_recovery_duration_ms', 0) or 0) / 1000.0
    scale = state.fov_scale

    if getattr(state, 'locked_box', None) is not None:
        if state.fov_reduce_since == 0.0:
            state.fov_reduce_since = current_time
        state.fov_lost_since = 0.0
        mode = str(getattr(config, 'fov_shrink_mode', 'fixed'))
        if mode in ('adaptive', 'dynamic'):
            target = 1.0 - span * _fov_tightness(mode, config, state, current_time)
        else:
            target = min_scale
        scale = _slew(scale, target, shrink_s, recovery_s, span, dt)
    else:
        state.fov_reduce_since = 0.0
        if scale < 1.0:
            if state.fov_lost_since == 0.0:
                state.fov_lost_since = current_time
            delay_s = float(getattr(config, 'fov_expand_delay_ms', 0) or 0) / 1000.0
            # Only the time past the delay counts toward recovery, however
            # sparsely this is called.
            past_delay = current_time - state.fov_lost_since - delay_s
            if past_delay >= 0.0:
                scale = _slew(scale, 1.0, 0.0, recovery_s, span, min(dt, past_delay))
        else:
            state.fov_lost_since = 0.0

    state.fov_scale = scale
    # +1e-6 absorbs float error (0.29 * 100 -> 28.999999999999996) before truncating.
    return max(1, int(full_size * scale + 1e-6)), max(1, int(full_height * scale + 1e-6))


def calculate_detection_region(config: Config, crosshair_x: int, crosshair_y: int) -> Dict[str, int]:
    """Calculate detection region"""

    capture_width, capture_height = get_capture_dimensions(config)
    detection_size = get_effective_detect_range_size(config, (capture_width, capture_height))
    half_detection_size = detection_size // 2

    region_left = max(0, crosshair_x - half_detection_size)
    region_top = max(0, crosshair_y - half_detection_size)
    region_width = max(0, min(detection_size, capture_width - region_left))
    region_height = max(0, min(detection_size, capture_height - region_top))

    return {
        'left': region_left,
        'top': region_top,
        'width': region_width,
        'height': region_height,
    }


def _ellipse_intersects_bbox(
    cx: float, cy: float, a: float, b: float,
    x1: float, y1: float, x2: float, y2: float,
) -> bool:
    # True ellipse/AABB intersection test (semi-axes a, b — a == b is a
    # circle of radius a, the original Someone_idea/fov_filter.py case).
    # Scales both the ellipse centre and the box corners by (1/a, 1/b),
    # which turns the ellipse into a unit circle while keeping the box
    # axis-aligned (a per-axis scale can't tilt it) — then runs the same
    # closest-point-on-box-to-centre test the plain circle case always used,
    # just in the transformed space. That equivalence is exact: a point
    # (x,y) satisfies ((x-cx)/a)^2 + ((y-cy)/b)^2 <= 1 iff its scaled image
    # (x/a, y/b) lies within a unit circle centred at (cx/a, cy/b).
    if a <= 0 or b <= 0:
        return False
    lx, rx = (x1, x2) if x1 <= x2 else (x2, x1)
    ty, by = (y1, y2) if y1 <= y2 else (y2, y1)
    tcx, tcy = cx / a, cy / b
    tlx, trx = lx / a, rx / a
    tty, tby = ty / b, by / b
    nx = min(max(tcx, tlx), trx)
    ny = min(max(tcy, tty), tby)
    return (nx - tcx) ** 2 + (ny - tcy) ** 2 <= 1.0


def filter_boxes_by_fov(
    boxes: List[List[float]],
    confidences: List[float],
    crosshair_x: int,
    crosshair_y: int,
    fov_size: int,
    config=None,
    fov_height: Optional[float] = None,
) -> Tuple[List[List[float]], List[float]]:
    """FOV 過濾：只保留與 FOV 框有交集的人物框

    fov_size is the FOV's width; its height comes from config.fov_height,
    defaulting to fov_size (a square) if config doesn't have it — every
    existing caller that only ever set a square FOV keeps behaving exactly
    as before. Extended to support an optional elliptical FOV test
    (Someone_idea/fov_filter.py's original circle, generalized to an
    ellipse — a circle when fov_height == fov_size, same as it always was).
    fov_circle_filter_enabled=False (default) keeps the rectangular test.

    fov_height (the parameter, not config.fov_height) lets a caller override
    the height for just this call without touching config — used by "Reduce
    FOV on Active Target" (ai_loop.py) to shrink both dimensions together
    while a target is locked, since config.fov_height must stay the user's
    real configured value. Omit it (the default) to read config.fov_height
    exactly as before; every other caller is unaffected.
    """

    if not boxes:
        return [], []

    use_circle = bool(getattr(config, 'fov_circle_filter_enabled', False))
    if fov_height is None:
        fov_height = int(getattr(config, 'fov_height', fov_size) or fov_size)
    fov_half_x = fov_size / 2.0
    fov_half_y = fov_height / 2.0
    fov_left   = crosshair_x - fov_half_x
    fov_top    = crosshair_y - fov_half_y
    fov_right  = crosshair_x + fov_half_x
    fov_bottom = crosshair_y + fov_half_y

    filtered_boxes = []
    filtered_confidences = []

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        if use_circle:
            keep = _ellipse_intersects_bbox(
                float(crosshair_x), float(crosshair_y), fov_half_x, fov_half_y, x1, y1, x2, y2)
        else:
            keep = x1 < fov_right and x2 > fov_left and y1 < fov_bottom and y2 > fov_top
        if keep:
            filtered_boxes.append(box)
            if i < len(confidences):
                filtered_confidences.append(confidences[i])

    return filtered_boxes, filtered_confidences


# --- Boundary hysteresis (Adaptive / Dynamic FOV only) -------------------------------------------
# filter_boxes_by_fov() is a hard geometric test: a detection whose box edge sits within detector jitter
# of the FOV boundary toggles in and out of the candidate list every few frames (~28 flips/s at 1.5 px
# of jitter), whatever the radius does. A Schmitt trigger fixes that without enlarging the FOV: a box
# that was inside is kept for up to BOUNDARY_BAND_HOLD_S while it is within a small margin outside the
# boundary; a box that was never inside is never admitted by the margin.
BOUNDARY_BAND_HOLD_S = 0.3      # longest a box may stay in the band without being inside again
BOUNDARY_ENTRY_TTL_S = 0.5      # a remembered inclusion expires this long after the box was last inside
BOUNDARY_MATCH_IOU = 0.3        # overlap with last frame's kept box that counts as 'the same detection'
BOUNDARY_MARGIN_MIN_PX = 3.0
BOUNDARY_MARGIN_MAX_PX = 10.0
_BOUNDARY_MAX_ENTRIES = 32


def boundary_hysteresis_active(config) -> bool:
    """True only for FOV Mode Adaptive or Dynamic. Fixed, Off and Anchor never use the band, so they
    run exactly the plain filter_boxes_by_fov() call."""
    from .fov_mode import ADAPTIVE, DYNAMIC, mode_from_config
    mode = mode_from_config(config)
    if fov_old_active(config):
        return False                      # "FOV Behaviour: Old" is the original Adaptive/Dynamic, with no boundary hold
    return mode in (ADAPTIVE, DYNAMIC)


def fov_old_active(config) -> bool:
    """True while FOV Mode is Adaptive or Dynamic and "FOV Behaviour" is set to Old: the 1f774e0 behaviour, i.e.
    the tracker's original un-gated edge ratio (and, for Dynamic, its per-frame speed/turn that read detector
    jitter as motion) and the plain FOV filter with no boundary hold. Fixed, Off and Anchor never use it."""
    from .fov_mode import ADAPTIVE, DYNAMIC, mode_from_config
    return (str(getattr(config, 'fov_dynamic_variant', 'new')) == 'old'
            and mode_from_config(config) in (ADAPTIVE, DYNAMIC))


dynamic_old_active = fov_old_active      # earlier name (it used to be Dynamic only); kept for old callers


def boundary_margin_px(pos_sigma: float, fov_w: float, fov_h: float) -> float:
    """Width of the hysteresis band: four times the tracker's learned position noise plus 4 % of the
    smaller FOV half-axis, clamped to 3..10 px. A Schmitt trigger only suppresses jitter when the band
    is several sigma wide (measured: ~2 sigma still flickers at the outer edge; 4x the centre sigma
    covers independent per-corner jitter too), and the cap keeps it from ever becoming a visible
    enlargement of the FOV."""
    sigma = pos_sigma if isinstance(pos_sigma, (int, float)) and math.isfinite(pos_sigma) else 0.0
    half = 0.5 * min(float(fov_w), float(fov_h))
    return clamp(4.0 * max(0.0, sigma) + 0.04 * half, BOUNDARY_MARGIN_MIN_PX, BOUNDARY_MARGIN_MAX_PX)


def _box_in_fov(box, cx: float, cy: float, half_x: float, half_y: float, use_circle: bool) -> bool:
    # The same test filter_boxes_by_fov() applies (rectangle overlap, or ellipse/box intersection).
    x1, y1, x2, y2 = box
    if use_circle:
        return _ellipse_intersects_bbox(cx, cy, half_x, half_y, x1, y1, x2, y2)
    return x1 < cx + half_x and x2 > cx - half_x and y1 < cy + half_y and y2 > cy - half_y


def _take_match(entries, used, box) -> int:
    """Index of the unused remembered box that overlaps ``box`` most (>= BOUNDARY_MATCH_IOU), else -1."""
    best, best_iou = -1, BOUNDARY_MATCH_IOU
    for k, (b, _t) in enumerate(entries):
        if k in used:
            continue
        iou = box_iou(b, box)
        if iou >= best_iou:
            best, best_iou = k, iou
    return best


def filter_boxes_with_hysteresis(
    boxes: List[List[float]],
    confidences: List[float],
    crosshair_x: float,
    crosshair_y: float,
    fov_size: float,
    config,
    fov_height: Optional[float],
    state,
    now: float,
    margin_px: Optional[float] = None,
) -> Tuple[List[List[float]], List[float]]:
    """filter_boxes_by_fov() with a Schmitt-trigger boundary (Adaptive / Dynamic only).

    Inner FOV = the unchanged test. A box outside it but inside the outer FOV (size + 2 x margin,
    same rectangle/ellipse test) is kept only if it overlaps a box that was inside within the last
    BOUNDARY_BAND_HOLD_S. Anything beyond the outer edge is dropped at once, and a box that was never
    inside is never admitted by the band, so a newcomer needs to truly cross the real boundary.
    ``state.fov_incl`` holds ``(box, last_inside_time)``; entries expire after BOUNDARY_ENTRY_TTL_S.
    Output keeps the input order, like filter_boxes_by_fov()."""
    prev = [e for e in getattr(state, 'fov_incl', ()) if now - e[1] <= BOUNDARY_ENTRY_TTL_S and now >= e[1]]
    if not boxes:
        state.fov_incl = prev
        return [], []

    use_circle = bool(getattr(config, 'fov_circle_filter_enabled', False))
    if fov_height is None:
        fov_height = int(getattr(config, 'fov_height', fov_size) or fov_size)
    if margin_px is None:
        tracker = getattr(state, 'tracker', None)
        margin_px = boundary_margin_px(float(getattr(tracker, 'pos_sigma', 0.0) or 0.0), fov_size, fov_height)
    half_x, half_y = fov_size / 2.0, fov_height / 2.0
    cx, cy = float(crosshair_x), float(crosshair_y)

    inner = [_box_in_fov(b, cx, cy, half_x, half_y, use_circle) for b in boxes]
    used: set = set()
    entries: list = []
    keep = list(inner)

    # 1) boxes truly inside refresh (or create) their entry
    for i, b in enumerate(boxes):
        if inner[i]:
            k = _take_match(prev, used, b)
            if k >= 0:
                used.add(k)
            entries.append((b, now))
    # 2) boxes in the band survive only as continuations of a recent inclusion; a box beyond the outer
    #    edge has really left, so its inclusion is forgotten (re-entry needs a true crossing of the inner
    #    boundary, which is what makes every kept stretch contain at least one plain 'inside' frame and so
    #    never flips more often than the plain filter)
    outer_x, outer_y = half_x + margin_px, half_y + margin_px
    for i, b in enumerate(boxes):
        if inner[i]:
            continue
        k = _take_match(prev, used, b)
        if not _box_in_fov(b, cx, cy, outer_x, outer_y, use_circle):
            if k >= 0:
                used.add(k)                              # consumed, not carried over: forgotten
            continue
        if k >= 0 and now - prev[k][1] <= BOUNDARY_BAND_HOLD_S:
            used.add(k)
            keep[i] = True
            entries.append((b, prev[k][1]))             # moves with the box, keeps its last-inside time
    # 3) remembered boxes nothing matched this frame (a missed detection) carry over until they expire
    entries.extend(e for k, e in enumerate(prev) if k not in used)
    state.fov_incl = entries[-_BOUNDARY_MAX_ENTRIES:]

    out_boxes, out_confs = [], []
    for i, b in enumerate(boxes):
        if keep[i]:
            out_boxes.append(b)
            if i < len(confidences):
                out_confs.append(confidences[i])
    return out_boxes, out_confs


def retention_fov_size(config: Config) -> Tuple[int, int]:
    """Retention FOV (width, height): the configured FOV scaled by
    ``fov_retention_pct`` (100 = the full original FOV)."""
    pct = getattr(config, 'fov_retention_pct', 100)
    pct = float(pct) if isinstance(pct, (int, float)) and math.isfinite(pct) else 100.0
    pct = max(100.0, min(400.0, pct))
    w = int(getattr(config, 'fov_size', 0) or 0)
    h = int(getattr(config, 'fov_height', w) or w)
    return max(1, int(w * pct / 100.0 + 1e-6)), max(1, int(h * pct / 100.0 + 1e-6))


def active_retention_fov(config: Config) -> Optional[Tuple[int, int]]:
    """Retention FOV (w, h) while lock retention is actually in effect, else
    None -- the same gate resolve_retained_lock() applies. Used by the
    overlays so they only draw the boundary when it can matter."""
    if (getattr(config, 'fov_retention_enabled', False)
            and getattr(config, 'sticky_lock_enabled', False)
            and getattr(config, 'fov_reduce_on_target_enabled', False)
            and not anchor_fov_active(config)):      # Anchor FOV owns the radius: no shrink to retain against
        return retention_fov_size(config)
    return None


class _AmbiguousLock:
    """Sentinel: the lock cannot be told apart from a rival this frame."""
    def __repr__(self) -> str:      # pragma: no cover - debugging aid
        return "AMBIGUOUS_LOCK"


AMBIGUOUS_LOCK = _AmbiguousLock()

# A gap longer than this between retention evaluations (aim key released, stall)
# starts a new track-only stretch instead of continuing the old one's timeout.
_RETAIN_STALE_S = 0.25


def resolve_retained_lock(
    config: Config, state: LoopState, boxes, all_boxes, all_confidences,
    crosshair_x: float, crosshair_y: float, now: float, iou_thresh: float, class_of=None,
):
    """Retention step, run BEFORE new-target selection each frame.

    ``boxes`` are the detections inside the (possibly shrunk) control FOV;
    ``all_boxes`` everything that passed the confidence/class filters.  The
    current lock is looked for among ALL detections inside the retention FOV
    (a superset of ``boxes``), so a rival inside the control FOV competes with
    the real lock on equal terms instead of being the only candidate seen:

    * lock found OUTSIDE the control FOV -> ``(box, confidence)``: the caller
      keeps its identity (tracked, not aimed) and no other target can take it;
    * lock found inside the control FOV   -> None: normal selection handles it;
    * lock indistinguishable from a rival -> ``AMBIGUOUS_LOCK``: the caller must
      hold (neither aim nor adopt anyone), exactly like select_target's own
      ambiguity rule, because the control-only selection would otherwise see
      just the rival and pick it;
    * retention off / no lock / lock not in the retention FOV -> None.
    """
    if (not getattr(config, 'fov_retention_enabled', False)
            or not getattr(config, 'sticky_lock_enabled', False)
            or not getattr(config, 'fov_reduce_on_target_enabled', False)
            or anchor_fov_active(config)
            or state.locked_box is None or len(all_boxes) <= len(boxes)):
        state.retained_since = 0.0
        return None
    rw, rh = retention_fov_size(config)
    r_boxes, r_conf = filter_boxes_by_fov(
        all_boxes, all_confidences, crosshair_x, crosshair_y, rw, config, fov_height=rh)
    idx, ambiguous = find_continuation(
        r_boxes, locked_box=state.locked_box, tracker=state.tracker, config=config,
        now=now, iou_thresh=iou_thresh, class_of=class_of,
        ref_box=anchor_ref_box(config, state, now))
    if ambiguous:
        state.retained_since = 0.0
        return AMBIGUOUS_LOCK
    if idx is None:
        state.retained_since = 0.0
        return None
    cand = r_boxes[idx]
    if any(cand is b for b in boxes):          # inside the control FOV: normal path
        state.retained_since = 0.0
        return None
    # Outside the control FOV, inside the retention FOV: track-only, bounded so a
    # target parked there cannot pin the lock (and block every other target)
    # forever.  After lost_target_timeout it is handled like any lost target.
    if state.retained_since <= 0.0 or now - state.retained_last_t > _RETAIN_STALE_S:
        state.retained_since = now
    state.retained_last_t = now
    if now - state.retained_since > lost_timeout_s(config):
        return None
    conf = r_conf[idx] if idx < len(r_conf) else state.locked_confidence
    return cand, conf


# How often the live Config is re-read into the anchor tracks' parameters.
_ANCHOR_PARAMS_REFRESH_S = 0.25


def anchor_on_match(config: Config, state: LoopState, box, conf: float, now: float,
                    crosshair_x: float, crosshair_y: float, fov_w: float, fov_h: float) -> None:
    """Feed the locked target's box to its anchor track (keyed by the tracker's
    lock id, so a new lock starts with no history) and refresh the FOV view and
    the optional debug snapshot. Call right after ``tracker.on_match``. A single
    early return when Anchor Prediction is off."""
    if not anchor_active(config):
        return
    bank = state.anchor
    if now - state.anchor_params_t >= _ANCHOR_PARAMS_REFRESH_S or state.anchor_params_t > now:
        bank.params.update_from(config)
        state.anchor_params_t = now
    track = bank.update(state.tracker.lock_id, now, box, conf)
    cw, ch = get_capture_dimensions(config)
    track.set_bounds(cw, ch)
    pred = track.predict()
    state.anchor_view.fill(pred, bank.params.horizon_s, crosshair_x, crosshair_y, fov_w, fov_h,
                           bool(getattr(config, 'fov_circle_filter_enabled', False)), now)
    if len(bank) > 1:
        bank.prune(now)
    if getattr(config, 'show_anchor_debug', False):
        config.anchor_debug = (pred.x1, pred.y1, pred.x2, pred.y2, pred.px1, pred.py1, pred.px2, pred.py2,
                               pred.cx, pred.cy, pred.pcx, pred.pcy, pred.vx, pred.vy, pred.confidence)
    elif getattr(config, 'anchor_debug', None) is not None:
        config.anchor_debug = None


def anchor_ref_box(config: Config, state: LoopState, now: float):
    """The lock's predicted box *right now* (its last box advanced by the
    estimated motion), or None when Anchor Prediction is off / not confident.
    Used as an extra overlap reference when re-finding the lock."""
    if not anchor_active(config):
        return None
    track = state.anchor.get(state.tracker.lock_id)
    if track is None:
        return None
    pred = track.predict(0.0, now)
    return pred.predicted_box() if pred.valid else None


def anchor_reset(config: Config, state: LoopState) -> None:
    """Forget every anchor track (lock lost/released)."""
    state.anchor.clear()
    state.anchor_view.invalidate()
    state.anchor_fov.reset()
    state.anchor_params_t = 0.0
    config.anchor_debug = None


def track_retained(config: Config, state: LoopState, box, conf: float,
                   crosshair_x: float, crosshair_y: float, now: float) -> None:
    """Keep the lock's identity alive for a frame where the target is outside
    the control FOV: update the tracker and lock bookkeeping, send no input."""
    fw = float(getattr(config, 'fov_effective_size', 0) or getattr(config, 'fov_size', 222))
    fh = float(getattr(config, 'fov_effective_height', 0) or getattr(config, 'fov_height', fw) or fw)
    state.tracker.on_match(
        now, box, conf,
        edge_ratio=_edge_ratio(box, crosshair_x, crosshair_y, fw, fh,
                               bool(getattr(config, 'fov_circle_filter_enabled', False))),
        same_target=True)
    anchor_on_match(config, state, box, conf, now, crosshair_x, crosshair_y, fw, fh)
    state.locked_box = box
    state.locked_confidence = conf
    state.no_detection_frames = 0
    config.display_locked_box = list(box)
    config.display_locked_box_is_decaying = False


def find_closest_target(
    boxes: List[List[float]],
    confidences: List[float],
    crosshair_x: int,
    crosshair_y: int,
    priority_mode: str = "distance",
    confidence_weight: float = 0.5,
) -> Tuple[List[List[float]], List[float]]:
    """Single-target mode — keep the one target that wins the priority scoring."""

    if not boxes:
        return [], []

    best_box = None
    best_conf = 0.5
    best_score = float('inf')

    for i, box in enumerate(boxes):
        abs_x1, abs_y1, abs_x2, abs_y2 = box
        cx = (abs_x1 + abs_x2) * 0.5
        cy = (abs_y1 + abs_y2) * 0.5
        dx = cx - crosshair_x
        dy = cy - crosshair_y
        distance_sq = dx * dx + dy * dy
        conf = confidences[i] if i < len(confidences) else 0.5

        if priority_mode == 'confidence':
            score = 1.0 - conf
        elif priority_mode == 'composite':
            score = distance_sq * (1.0 - conf * confidence_weight)
        else:
            score = distance_sq

        if score < best_score:
            best_score = score
            best_box = box
            best_conf = conf

    if best_box:
        return [best_box], [best_conf]
    return [], []


def reduce_boxes_for_single_target(
    boxes: List[List[float]],
    confidences: List[float],
    locked_box: List[float] | None,
    locked_confidence: float,
    aimed_this_frame: bool,
    crosshair_x: int,
    crosshair_y: int,
    priority_mode: str = "distance",
    confidence_weight: float = 0.5,
) -> Tuple[List[List[float]], List[float]]:
    """single_target_mode's box-list reduction — the list auto-fire/preview/ESP
    (config.latest_boxes) see when only one target should be shown/acted on.

    Extracted from ai_loop.py so this exact selection logic — the fix for
    sticky lock being silently defeated by single_target_mode — has a home
    that's independently testable outside the threaded capture/inference loop.

    aimed_this_frame must reflect whether process_aiming() actually ran and
    updated locked_box/locked_confidence THIS frame (i.e. `is_aiming and
    boxes` was true) — not just whether boxes is non-empty. A stale
    locked_box held over from an earlier aiming frame (e.g. sticky lock still
    decaying a hold during an idle-detect frame where aiming didn't run) must
    never be reused with no fresh IOU check against the current boxes list;
    doing so previously let auto-fire/ESP/preview show a position with no
    current detection backing it. When aimed_this_frame is False, this always
    falls back to a fresh priority pick (find_closest_target) instead.
    """
    if aimed_this_frame and locked_box is not None:
        return [list(locked_box)], [locked_confidence]
    if boxes:
        return find_closest_target(
            boxes, confidences, crosshair_x, crosshair_y,
            priority_mode=priority_mode, confidence_weight=confidence_weight,
        )
    return [], []


def update_queues(
    overlay_boxes_queue: queue.Queue,
    overlay_confidences_queue: queue.Queue,
    boxes: List[List[float]],
    confidences: List[float],
    auto_fire_queue: queue.Queue | None = None,
    auto_fire_boxes: List[List[float]] | None = None,
) -> None:
    """更新檢測結果隊列，並向自動開火單獨佇列廣播"""

    try:
        if overlay_boxes_queue.full():
            overlay_boxes_queue.get_nowait()
        if overlay_confidences_queue.full():
            overlay_confidences_queue.get_nowait()
    except queue.Empty:
        pass

    overlay_boxes_queue.put(boxes)
    overlay_confidences_queue.put(confidences)

    if auto_fire_queue is not None:
        try:
            if auto_fire_queue.full():
                auto_fire_queue.get_nowait()
        except queue.Empty:
            pass
        auto_fire_queue.put(list(auto_fire_boxes) if auto_fire_boxes is not None else list(boxes))
