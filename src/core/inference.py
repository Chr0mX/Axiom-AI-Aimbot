# inference.py
"""AI inference module - Image preprocessing, post-processing, and PID controller"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Any

import math
import cv2
import numpy as np
import numpy.typing as npt

# Pre-allocated letterbox canvases keyed by model_input_size.
# Reused across frames to eliminate per-frame np.full() allocation.
_canvas_cache: Dict[int, npt.NDArray[np.uint8]] = {}


class PIDController:
    """PID Controller - used for smooth aiming movement
    
    Implements Proportional-Integral-Derivative (PID) control algorithm for calculating mouse movement.
    Supports independent X/Y axis settings and includes dynamic P-parameter adjustment.
    
    Attributes:
        Kp: Proportional coefficient, controls reaction speed
        Ki: Integral coefficient, corrects static error
        Kd: Derivative coefficient, suppresses jitter and overshoot
    """
    
    def __init__(self, Kp: float, Ki: float, Kd: float) -> None:
        self.Kp = Kp  # Proportional
        self.Ki = Ki  # Integral
        self.Kd = Kd  # Derivative
        self.reset()

    # Frame time the gains were originally tuned against. With time
    # normalisation on, the P and I contributions scale by dt / this, so the
    # correction per SECOND is the same at 30, 60 or 240 updates per second
    # (and identical to the un-normalised output at exactly 60).
    REFERENCE_DT: float = 1.0 / 60.0
    _K_MIN: float = 0.25
    _K_MAX: float = 4.0

    def reset(self) -> None:
        """Reset controller state"""
        self.integral: float = 0.0
        self.previous_error: float = 0.0
        self._last_update_t: float = 0.0

    def _time_scale(self, now: Optional[float]) -> float:
        """dt / REFERENCE_DT, clamped; 1.0 when no time is supplied or this is
        the first sample since reset() (nothing to measure a dt against)."""
        if now is None:
            return 1.0
        last, self._last_update_t = self._last_update_t, float(now)
        if not math.isfinite(now) or last <= 0.0 or now <= last:
            return 1.0
        return max(self._K_MIN, min(self._K_MAX, (now - last) / self.REFERENCE_DT))

    def update(self, error: float, now: Optional[float] = None) -> float:
        """
        Calculates control output based on current error
        
        Args:
            error: Current error (e.g., target_x - current_x)
            now: Optional timestamp (seconds). When given, the P and I terms are
                time-normalised (see REFERENCE_DT); when None the controller
                behaves exactly as it always has (per-update, frame-based).
            
        Returns:
            Control amount (e.g., amount mouse should move)
        """
        k = self._time_scale(now)
        # Integral term (with anti-windup clamping)
        self.integral += error * k
        self.integral = max(-1000.0, min(1000.0, self.integral))
        
        # Derivative term
        derivative = error - self.previous_error
        
        # Adjust P parameter response curve
        adjusted_kp = self._calculate_adjusted_kp(self.Kp)
        
        # Calculate output
        # The derivative of a per-update delta is already a per-update move, so
        # only P and I are scaled by the elapsed-time factor (k == 1 -> unchanged).
        # P: with time normalisation the exact first-order equivalent of "Kp of
        # the error per 60 Hz update" over k reference updates is
        # 1-(1-Kp)^k, not k*Kp (which over-corrects at low rates, e.g. Kp=1,
        # k=2 -> 2.0, and under-corrects at high rates). Identical at k == 1.
        p_gain = self._p_gain(adjusted_kp, k)
        output = p_gain * error + k * (self.Ki * self.integral) + (self.Kd * derivative)
        
        # Update previous error
        self.previous_error = error
        
        return output
    
    @staticmethod
    def _p_gain(kp: float, k: float) -> float:
        """Effective P gain over ``k`` reference intervals (k == 1 -> kp)."""
        if k == 1.0:
            return kp
        if 0.0 <= kp <= 1.0:
            return 1.0 - (1.0 - kp) ** k
        return k * kp           # outside the fraction model: keep the linear form

    def _calculate_adjusted_kp(self, kp: float) -> float:
        """Linear, predictable P response — effective Kp equals the configured Kp.

        The previous curve tripled the gain above 0.5 (kp=1.0 → 2.0), which made the
        upper half of the strength slider overshoot and wobble. With a clamped identity
        the response is monotonic and stable across the whole range; the GUI Kp slider
        is scaled so its full travel stays inside the proven-stable band.

        Args:
            kp: Configured P parameter value (0.0 ~ 1.0)

        Returns:
            Effective P parameter value (0.0 ~ 1.0)
        """
        return max(0.0, min(1.0, kp))


def preprocess_image(
    image: npt.NDArray[np.uint8],
    model_input_size: int,
    fast_resize: bool = False,
) -> Tuple[npt.NDArray[np.float32], float, int, int]:
    """Preprocess image for ONNX inference using letterboxing.

    Letterboxing (uniform scale + grey padding) preserves the original aspect
    ratio instead of stretching the image.  This is critical for Y-axis
    accuracy: a non-square capture region (e.g. at a screen edge) used to be
    distorted when resized to the square model input, causing the model to
    predict bounding box heights that were systematically off.  With
    letterboxing the model always sees correctly-proportioned content.

    Args:
        image: Input frame (BGR or BGRA).
        model_input_size: Square side length expected by the ONNX model (e.g. 640).

    Returns:
        (blob, scale, pad_x, pad_y) where
        - blob    : float32 tensor [1, 3, H, W] ready for model.run()
        - scale   : uniform scale factor applied (original → resized)
        - pad_x   : horizontal padding added to each side (pixels)
        - pad_y   : vertical   padding added to each side (pixels)

        Pass scale / pad_x / pad_y to postprocess_outputs() so it can
        reverse the letterbox transform and recover screen coordinates.
    """
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    h, w = image.shape[:2]

    # Fast path: image is already the right square size (common for screen
    # capture with detection_size == model_input_size).
    if h == model_input_size and w == model_input_size:
        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=1.0 / 255.0,
            size=(model_input_size, model_input_size),
            swapRB=True,
            crop=False,
        )
        return np.ascontiguousarray(blob, dtype=np.float32), 1.0, 0, 0

    if fast_resize:
        # Direct nearest-neighbour resize — no grey padding canvas, no pad math.
        # Fastest path for square capture regions (detect_range_size is always
        # square, so there is no aspect-ratio distortion).
        fast_scale = model_input_size / h  # h == w for square captures
        fast_blob = cv2.dnn.blobFromImage(
            cv2.resize(image, (model_input_size, model_input_size),
                       interpolation=cv2.INTER_NEAREST),
            scalefactor=1.0 / 255.0,
            size=(model_input_size, model_input_size),
            swapRB=True,
            crop=False,
        )
        return np.ascontiguousarray(fast_blob, dtype=np.float32), fast_scale, 0, 0

    # Uniform scale so the longer side fits in model_input_size.
    scale = min(model_input_size / w, model_input_size / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Centre the resized image on a grey canvas (114 = YOLO default fill).
    pad_x = (model_input_size - new_w) // 2
    pad_y = (model_input_size - new_h) // 2
    if model_input_size not in _canvas_cache:
        _canvas_cache[model_input_size] = np.full(
            (model_input_size, model_input_size, 3), 114, dtype=np.uint8
        )
    canvas = _canvas_cache[model_input_size]
    canvas[:] = 114
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    blob = cv2.dnn.blobFromImage(
        canvas,
        scalefactor=1.0 / 255.0,
        size=(model_input_size, model_input_size),
        swapRB=True,
        crop=False,
    )
    return np.ascontiguousarray(blob, dtype=np.float32), scale, pad_x, pad_y


def prepare_frame_u8(
    image: npt.NDArray[np.uint8],
    model_input_size: int,
    fast_resize: bool = False,
) -> Tuple[npt.NDArray[np.uint8], float, int, int]:
    """Geometry half of ``preprocess_image`` for the GPU path: same crop/resize/letterbox decisions and the same
    ``(scale, pad_x, pad_y)``, but the result stays a uint8 HxWxC frame (BGR or BGRA, no float conversion, no
    channel swap) that ``core.gpu_preprocess`` normalises on the GPU. An exact-size square frame is returned as is.
    """
    h, w = image.shape[:2]
    if h == model_input_size and w == model_input_size:
        return image, 1.0, 0, 0
    if fast_resize:
        return (cv2.resize(image, (model_input_size, model_input_size), interpolation=cv2.INTER_NEAREST),
                model_input_size / h, 0, 0)
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    scale = min(model_input_size / w, model_input_size / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (model_input_size - new_w) // 2
    pad_y = (model_input_size - new_h) // 2
    if model_input_size not in _canvas_cache:
        _canvas_cache[model_input_size] = np.full((model_input_size, model_input_size, 3), 114, dtype=np.uint8)
    canvas = _canvas_cache[model_input_size]
    canvas[:] = 114
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


# Ultralytics' default max_det. Used only as the shape-heuristic fallback in
# detect_end2end_output() when a model carries no "end2end" metadata key.
_END2END_MAX_ROWS = 300


def detect_end2end_output(session: Any) -> bool:
    """Whether *session*'s first output is an Ultralytics end-to-end export.

    End-to-end exports (YOLO26, or any model with NMS baked into the graph)
    emit ``[1, max_det, 6]`` rows of ``[x1, y1, x2, y2, confidence,
    class_id]`` — already decoded, already NMS'd, absolute input-pixel
    corners. That is a different format from a raw ``[1, 4+C, anchors]``
    grid even when C == 2 gives the same ``6`` feature count, so it can't be
    told apart from the tensor alone and has to be decided per model.

    Prefers the ``end2end`` metadata key Ultralytics embeds; falls back to a
    shape check (6 columns, at most max_det rows) only when the key is absent.
    """
    try:
        meta = session.get_modelmeta().custom_metadata_map or {}
    except Exception:
        meta = {}
    flag = str(meta.get("end2end", "")).strip().lower()
    if flag in ("true", "1", "yes"):
        return True
    if flag in ("false", "0", "no"):
        return False
    try:
        shape = session.get_outputs()[0].shape
        rows, cols = int(shape[-2]), int(shape[-1])
    except Exception:
        return False
    return cols == 6 and 0 < rows <= _END2END_MAX_ROWS


def _postprocess_end2end(
    raw: npt.NDArray[np.float32],
    min_confidence: float,
    offset_x: int,
    offset_y: int,
    letterbox_scale: float,
    letterbox_pad_x: int,
    letterbox_pad_y: int,
) -> Tuple[List[List[float]], List[float], List[int]]:
    preds = raw.reshape(-1, raw.shape[-1]) if raw.ndim != 2 else raw
    if preds.shape[0] == 0 or preds.shape[1] < 6:
        return [], [], []
    conf = preds[:, 4]
    mask = conf >= min_confidence
    if not np.any(mask):
        return [], [], []
    p = preds[mask]
    inv_scale = 1.0 / letterbox_scale if letterbox_scale > 0 else 1.0
    x1 = (p[:, 0] - letterbox_pad_x) * inv_scale + offset_x
    y1 = (p[:, 1] - letterbox_pad_y) * inv_scale + offset_y
    x2 = (p[:, 2] - letterbox_pad_x) * inv_scale + offset_x
    y2 = (p[:, 3] - letterbox_pad_y) * inv_scale + offset_y
    boxes = np.stack([x1, y1, x2, y2], axis=1).tolist()
    class_ids = [int(c) for c in np.rint(p[:, 5])]
    return boxes, conf[mask].tolist(), class_ids


def postprocess_outputs(
    outputs: List[Any],
    original_width: int,
    original_height: int,
    model_input_size: int,
    min_confidence: float,
    offset_x: int = 0,
    offset_y: int = 0,
    letterbox_scale: float = 1.0,
    letterbox_pad_x: int = 0,
    letterbox_pad_y: int = 0,
    is_end2end: bool = False,
) -> Tuple[List[List[float]], List[float], List[int]]:
    """Post-process ONNX model output into screen-space bounding boxes.

    Y-axis fix
    ----------
    When preprocess_image() uses letterboxing the model predictions are in
    letterboxed coordinate space.  We must reverse the letterbox transform
    (remove padding, divide by scale) before mapping to original image space.
    Without this step, Y-axis coordinates were systematically shifted whenever
    the capture region was non-square (e.g. when the crosshair is near a screen
    edge), causing accurate X tracking but inaccurate Y tracking.

    Args:
        outputs:          Raw ONNX model outputs.
        original_width:   Width of the captured region (pixels).
        original_height:  Height of the captured region (pixels).
        model_input_size: Square side the model was run at (e.g. 640).
        min_confidence:   Detection confidence threshold (0–1).
        offset_x:         Region left edge in screen coordinates.
        offset_y:         Region top  edge in screen coordinates.
        letterbox_scale:  Scale returned by preprocess_image().
        letterbox_pad_x:  Horizontal padding returned by preprocess_image().
        letterbox_pad_y:  Vertical   padding returned by preprocess_image().
        is_end2end:       Output is an end-to-end ``[N, 6]`` export (see
                          detect_end2end_output()). Must be decided per model:
                          reading one through the generic path takes
                          max(confidence, class_id) as the score, so every
                          class-1 row reports 1.0 and passes any threshold.

    Returns:
        (boxes, confidences, class_ids) with boxes as [[x1, y1, x2, y2], …]
        in absolute screen coordinates.
    """
    raw = outputs[0][0]
    if is_end2end:
        return _postprocess_end2end(
            raw, min_confidence, offset_x, offset_y,
            letterbox_scale, letterbox_pad_x, letterbox_pad_y,
        )
    # Layout B (features × anchors): shape[0] < shape[1], needs .T to become (anchors, features)
    # Layout A (anchors × features): shape[0] > shape[1], already correct
    # A second dim below 5 can't be Layout A (4 box coords + >=1 score), so
    # it's Layout B with fewer anchors than features.
    _is_layout_b = raw.ndim == 2 and (
        raw.shape[0] < raw.shape[1] or raw.shape[1] < 5 <= raw.shape[0]
    )
    predictions = raw.T if _is_layout_b else raw

    # Use max class score (cols 4+) so any model layout reports a real 0-1 confidence.
    # Reading col 4 raw would yield a bbox coordinate (~thousands) for Layout A models.
    _conf_scores = predictions[:, 4:].max(axis=1)
    conf_mask = _conf_scores >= min_confidence
    filtered_predictions = predictions[conf_mask]

    if len(filtered_predictions) == 0:
        return [], [], []

    # Layout A models may export in xyxy (x1,y1,x2,y2) instead of cxcywh.
    # xyxy is identified by x2 > x1 and y2 > y1 holding for every detection.
    # Layout B models are always cxcywh after the transpose above.
    if not _is_layout_b and (
        np.all(filtered_predictions[:, 2] > filtered_predictions[:, 0]) and
        np.all(filtered_predictions[:, 3] > filtered_predictions[:, 1])
    ):
        fp = filtered_predictions
        _cx = (fp[:, 0] + fp[:, 2]) * 0.5
        _cy = (fp[:, 1] + fp[:, 3]) * 0.5
        _w  =  fp[:, 2] - fp[:, 0]
        _h  =  fp[:, 3] - fp[:, 1]
        filtered_predictions = filtered_predictions.copy()
        filtered_predictions[:, 0] = _cx
        filtered_predictions[:, 1] = _cy
        filtered_predictions[:, 2] = _w
        filtered_predictions[:, 3] = _h

    cx = filtered_predictions[:, 0]
    cy = filtered_predictions[:, 1]
    w  = filtered_predictions[:, 2]
    h  = filtered_predictions[:, 3]

    # Reverse letterbox: remove padding offsets then undo the uniform scale.
    # This maps model-space coordinates back to original-capture-space coordinates.
    inv_scale = 1.0 / letterbox_scale if letterbox_scale > 0 else 1.0
    cx = (cx - letterbox_pad_x) * inv_scale
    cy = (cy - letterbox_pad_y) * inv_scale
    w  = w  * inv_scale
    h  = h  * inv_scale

    # Map from capture-region space to absolute screen space.
    x1 = cx - w / 2 + offset_x
    y1 = cy - h / 2 + offset_y
    x2 = cx + w / 2 + offset_x
    y2 = cy + h / 2 + offset_y

    boxes = np.stack([x1, y1, x2, y2], axis=1).tolist()
    confidences = _conf_scores[conf_mask].tolist()

    # Class IDs: argmax over class columns (cols 4+).
    # Using [:, 4:] not [:, 5:] so class 0 (col 4) is correctly included.
    num_cols = filtered_predictions.shape[1]
    if num_cols > 5:
        class_ids = filtered_predictions[:, 4:].argmax(axis=1).tolist()
        class_ids = [int(c) for c in class_ids]
    else:
        class_ids = [0] * len(boxes)

    return boxes, confidences, class_ids


def non_max_suppression(
    boxes: List[List[float]],
    confidences: List[float],
    iou_threshold: float = 0.4,
    class_ids: List[int] | None = None,
) -> Tuple[List[List[float]], List[float], List[int]]:
    """非極大值抑制 (non-maximum suppression).

    Returns ``(boxes, confidences, class_ids)``.

    ``class_ids`` is threaded through rather than left to the caller
    because NMS both **drops** boxes and **reorders** the survivors into
    descending-confidence order — so a class-id list produced alongside the
    input boxes no longer lines up with the output positionally. Callers
    previously kept using the pre-NMS list, which meant every downstream
    consumer indexing ``class_ids[i]`` by box index (notably
    ``detection_semantics.filter_detections_by_semantic_class``) read the
    class of an unrelated detection. That is invisible for single-class
    models — every id is 0 — and wrong for exactly the multi-class models
    the semantic class-name filter exists to serve.

    Passing ``class_ids=None`` yields a zero-filled list of the correct
    output length, so the return shape is uniform either way.

    Args:
        boxes: 邊界框列表
        confidences: 置信度列表
        iou_threshold: IoU 閾值
        class_ids: per-box class ids, same order/length as ``boxes``

    Returns:
        (filtered_boxes, filtered_confidences, filtered_class_ids)
    """
    if len(boxes) == 0:
        return [], [], []

    if len(boxes) == 1:
        single_ids = [int(class_ids[0])] if class_ids else [0]
        return boxes, confidences, single_ids

    boxes_arr = np.array(boxes)
    confidences_arr = np.array(confidences)
    areas = (boxes_arr[:, 2] - boxes_arr[:, 0]) * (boxes_arr[:, 3] - boxes_arr[:, 1])
    order = confidences_arr.argsort()[::-1]
    
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        
        xx1 = np.maximum(boxes_arr[i, 0], boxes_arr[order[1:], 0])
        yy1 = np.maximum(boxes_arr[i, 1], boxes_arr[order[1:], 1])
        xx2 = np.minimum(boxes_arr[i, 2], boxes_arr[order[1:], 2])
        yy2 = np.minimum(boxes_arr[i, 3], boxes_arr[order[1:], 3])
        
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        intersection = w * h
        union = areas[i] + areas[order[1:]] - intersection
        iou = intersection / np.maximum(union, 1e-6)  # 防止除零
        
        order = order[1:][iou <= iou_threshold]

    # `keep` holds original indices in descending-confidence order — reindex
    # class_ids by exactly the same list so element i of every returned list
    # describes the same detection.
    if class_ids:
        kept_class_ids = [int(class_ids[i]) if i < len(class_ids) else 0 for i in keep]
    else:
        kept_class_ids = [0] * len(keep)

    return boxes_arr[keep].tolist(), confidences_arr[keep].tolist(), kept_class_ids
