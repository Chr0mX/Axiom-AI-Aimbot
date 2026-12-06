"""HUD extraction: crop the calibrated regions and normalise them for recognition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .profile import REGIONS, HudProfile, crop

REF_HEIGHT = 1080.0            # crops are scaled to what they would be at 1080p
OCR_MIN_HEIGHT = 48            # text crops are upscaled to at least this tall


@dataclass
class Quality:
    contrast: float            # std-dev of the grey crop (0 = flat)
    sharpness: float           # variance of the Laplacian (low = blurred)


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        img = img[:, :, :3]
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def normalise_scale(crop_bgr: np.ndarray, frame_h: int) -> np.ndarray:
    """Rescale a crop so HUD sizes match the 1080p reference, whatever the recording size."""
    if frame_h <= 0 or abs(frame_h - REF_HEIGHT) < 1:
        return crop_bgr
    s = REF_HEIGHT / float(frame_h)
    h, w = crop_bgr.shape[:2]
    nw, nh = max(2, int(round(w * s))), max(2, int(round(h * s)))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(crop_bgr, (nw, nh), interpolation=interp)


def quality(crop_bgr: np.ndarray) -> Quality:
    g = to_gray(crop_bgr)
    if g.size == 0:
        return Quality(0.0, 0.0)
    return Quality(float(g.std()), float(cv2.Laplacian(g, cv2.CV_64F).var()))


def prepare_for_ocr(crop_bgr: np.ndarray) -> np.ndarray:
    """Upscale small text, equalise contrast; returns a 3-channel image (what PaddleOCR expects)."""
    g = to_gray(crop_bgr)
    h = g.shape[0]
    if h < OCR_MIN_HEIGHT:
        s = OCR_MIN_HEIGHT / float(h)
        g = cv2.resize(g, (max(2, int(round(g.shape[1] * s))), OCR_MIN_HEIGHT), interpolation=cv2.INTER_CUBIC)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def prepare_for_template(crop_bgr: np.ndarray) -> np.ndarray:
    """Grey crop at reference scale, used by the template matcher."""
    return to_gray(crop_bgr)


@dataclass
class HudCrops:
    """Scale-normalised BGR crops by region name (a missing region is simply absent)."""
    crops: dict[str, np.ndarray]

    def get(self, name: str) -> Optional[np.ndarray]:
        return self.crops.get(name)


def extract(frame: np.ndarray, profile: HudProfile) -> HudCrops:
    out: dict[str, np.ndarray] = {}
    fh = frame.shape[0]
    for name in REGIONS:
        c = crop(frame, profile, name)
        if c is not None and c.size:
            out[name] = normalise_scale(c, fh)
    return HudCrops(out)
