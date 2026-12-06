"""Interactive HUD calibration: pick each region on a still frame and save it.

``select_fn`` is injectable (defaults to ``cv2.selectROI``) so the flow can be
tested without a display.
"""

from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np

from .profile import REGIONS, HudProfile, default_profile

SelectFn = Callable[[str, np.ndarray], tuple]


def _cv_select(title: str, image: np.ndarray) -> tuple:
    return tuple(int(v) for v in cv2.selectROI(title, image, showCrosshair=False, fromCenter=False))


def read_frame_at(video_path: str, at_s: float) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(at_s * fps)))
        ok, img = cap.read()
        if not ok or img is None:
            raise RuntimeError(f"no frame at {at_s:.2f}s in {video_path}")
        return img
    finally:
        cap.release()


def calibrate(frame: np.ndarray, base: Optional[HudProfile] = None,
              select_fn: Optional[SelectFn] = None, only: Optional[list[str]] = None) -> HudProfile:
    """Ask for each region on ``frame`` and return the updated profile.

    Selecting nothing (an empty box / Esc) keeps the existing rectangle for a
    required region and removes an optional one. ``only`` limits the regions asked.
    """
    select = select_fn or _cv_select
    prof = (base or default_profile()).copy()
    h, w = frame.shape[:2]
    for name, (label, required) in REGIONS.items():
        if only is not None and name not in only:
            continue
        x, y, rw, rh = select(f"Select {label}  [{'required' if required else 'optional, Esc to skip'}]", frame)
        if rw > 1 and rh > 1:
            prof.set_pixels(name, x, y, rw, rh, w, h)
        elif not required:
            prof.regions.pop(name, None)
    prof.reference = (w, h)
    prof.calibrated = not prof.missing_required()
    return prof
