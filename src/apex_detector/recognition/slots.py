"""Primary / secondary slot detection from the two slot boxes' highlight."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

PRIMARY, SECONDARY, UNKNOWN = "primary", "secondary", "unknown"


@dataclass
class SlotDecision:
    slot: str            # 'primary' | 'secondary' | 'unknown'
    margin: float        # relative brightness difference between the two boxes (0..1)


def _highlight(crop_bgr: np.ndarray) -> float:
    """Mean brightness (V) of the box; the equipped slot is drawn brighter than the idle one."""
    if crop_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop_bgr[:, :, :3], cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean())


def detect_slot(primary: Optional[np.ndarray], secondary: Optional[np.ndarray],
                min_margin: float) -> SlotDecision:
    """Which slot is equipped. 'unknown' when a box is missing or the difference is too small."""
    if primary is None or secondary is None:
        return SlotDecision(UNKNOWN, 0.0)
    a, b = _highlight(primary), _highlight(secondary)
    top = max(a, b)
    if top < 1.0:
        return SlotDecision(UNKNOWN, 0.0)
    margin = abs(a - b) / top
    if margin < min_margin:
        return SlotDecision(UNKNOWN, margin)
    return SlotDecision(PRIMARY if a > b else SECONDARY, margin)
