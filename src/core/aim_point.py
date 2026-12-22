"""The aim point inside a detection box — one pure function every surface shares.

``calculate_aim_target`` used to live in ``ai_aiming`` (which imports ``win_utils``), so the in-game overlay,
the baked-in preview overlay and the Web ESP snapshot either lazily imported the whole aiming module or kept
their own copy of the formula, and the copies drifted (the web page ignored the Aim X/Y offsets, adaptive ratio
and posture-aware targeting). Here it is Qt-free, Windows-free and importable anywhere; ``ai_aiming`` re-exports it.
"""

from __future__ import annotations

from typing import List, Tuple


def calculate_aim_target(
    box: List[float],
    aim_part: str,
    head_height_ratio: float,
    config=None,
) -> Tuple[float, float]:
    """Calculate aim-point coordinates from a detection box."""

    abs_x1, abs_y1, abs_x2, abs_y2 = box
    box_w, box_h = abs_x2 - abs_x1, abs_y2 - abs_y1
    box_center_x = abs_x1 + box_w * 0.5

    # --- Distance-adaptive ratio ---
    # Scales head_height_ratio inversely with box height so the aim point stays
    # on the head at all ranges. Large box (close) → ratio shrinks; small box
    # (far) → ratio grows. Clamped to [0.4×, 2.5×] of the nominal value.
    ratio = head_height_ratio
    if config is not None and getattr(config, 'aim_adaptive_ratio_enabled', False) and box_h > 0:
        ref_h = float(getattr(config, 'aim_adaptive_ratio_ref_h', 80.0))
        scale = ref_h / max(box_h, 1.0)
        ratio = max(head_height_ratio * 0.4, min(head_height_ratio * 2.5, head_height_ratio * scale))

    # --- Posture-aware targeting ---
    # When box_w / box_h exceeds the threshold the player is likely crouching,
    # sliding, or prone. Fall back to center-mass to avoid overshooting above them
    # (the X/Y offsets below still apply on that path).
    posture_center = False
    if config is not None and getattr(config, 'aim_posture_aware_enabled', False) and box_h > 0:
        threshold = float(getattr(config, 'aim_crouch_aspect_threshold', 1.2))
        posture_center = box_w / box_h >= threshold

    if posture_center:
        target_x = box_center_x
        target_y = abs_y1 + box_h * 0.5
    elif aim_part in ('custom', 'center'):       # 'center' (old "Smart") was the same code path: kept as an alias
        target_x = box_center_x
        pct = float(getattr(config, 'aim_custom_y_pct', 30.0)) / 100.0
        target_y = abs_y1 + box_h * pct
    elif aim_part == 'head':
        target_x = box_center_x
        target_y = abs_y1 + box_h * ratio * 0.5
    else:
        target_x = box_center_x
        head_h = box_h * ratio
        target_y = (abs_y1 + head_h + abs_y2) * 0.5

    if config is not None:
        x_frac = max(-1.0, min(1.0, float(getattr(config, 'aim_x_offset_frac', 0.0) or 0.0)))
        y_frac = max(-1.0, min(1.0, float(getattr(config, 'aim_y_offset_frac', 0.0) or 0.0)))
        target_x += box_w * x_frac
        target_y += box_h * y_frac

    # TODO: Per-class routing — when model outputs separate head/body class IDs, bypass
    #       the ratio formula: aim at box center for head class, body formula for body class.
    #       Requires passing class_id and config._detect_class_names here.

    # TODO: Confidence-weighted fallback — blend aim point toward center-mass when detection
    #       confidence is below a threshold (partially occluded target). Config:
    #       aim_low_conf_threshold, aim_low_conf_blend (0–1).

    return target_x, target_y
