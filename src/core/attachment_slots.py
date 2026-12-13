"""Attachment boxes of the held weapon, read from the OCR1 crop without a trained model.

The weapon HUD shows four small boxes under the gun icon. An empty box is a dim ghost icon; an
equipped one is lit and, for rarity-coloured items, filled with the rarity colour (rare blue, epic
purple, legendary gold). This module only answers *is it equipped* and *what colour is it*, from
fixed fractions of the OCR crop; it never names the attachment (that would need icon templates).

Pure numpy (BGR in), importable and testable anywhere. All thresholds are measured on a handful of
re-encoded screenshots only: treat them as untested on live frames.
"""
from __future__ import annotations

import numpy as np

LABELS = ("Barrel", "Mag", "Optic", "Stock")   # from the empty-state glyphs: bar, slanted mag, crosshair, grip

# Box centres / size as fractions of the OCR crop (the OBS "Weapon HUD" crop and the default ROI frame
# the HUD identically, so these hold for both). Measured on 1170x320-ish upscales of the crop.
BOX_CX = (0.085, 0.162, 0.239, 0.316)
BOX_W = 0.060
BOX_CY = 0.57
BOX_H = 0.22

COLOUR_SAT = 0.40          # a pixel counts as "colourful" above this saturation ...
COLOUR_VAL = 0.35          # ... and this brightness
COLOUR_FRACTION = 0.25     # share of colourful pixels that makes a box rarity-coloured
LIT_V95 = 0.62             # a box whose brightest pixels reach this is lit (empty ghost icons stay below ~0.52)

# hue (degrees) -> rarity
_RARITY_HUES = (("rare", 185.0, 250.0), ("epic", 250.0, 325.0), ("legendary", 20.0, 70.0))


def _hsv(px_bgr: np.ndarray):
    """(n,3) BGR 0-255 -> hue degrees, saturation, value (each (n,))."""
    f = px_bgr.astype(np.float32) / 255.0
    b, g, r = f[:, 0], f[:, 1], f[:, 2]
    mx = f.max(axis=1)
    mn = f.min(axis=1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0.0)
    h = np.zeros_like(mx)
    nz = d > 1e-6
    rm = nz & (mx == r)
    gm = nz & (mx == g) & ~rm
    bm = nz & ~rm & ~gm
    h[rm] = (60.0 * ((g[rm] - b[rm]) / d[rm])) % 360.0
    h[gm] = 60.0 * ((b[gm] - r[gm]) / d[gm]) + 120.0
    h[bm] = 60.0 * ((r[bm] - g[bm]) / d[bm]) + 240.0
    return h, s, mx


def rarity_for_hue(hue: float) -> str:
    for name, lo, hi in _RARITY_HUES:
        if lo <= hue < hi:
            return name
    return "coloured"


def box_rects(width: int, height: int):
    """The four box rectangles (x1, y1, x2, y2) in pixels for a crop of this size."""
    out = []
    for cx in BOX_CX:
        x1 = int(round((cx - BOX_W / 2) * width))
        x2 = int(round((cx + BOX_W / 2) * width))
        y1 = int(round((BOX_CY - BOX_H / 2) * height))
        y2 = int(round((BOX_CY + BOX_H / 2) * height))
        out.append((max(0, x1), max(0, y1), min(width, x2), min(height, y2)))
    return out


def classify_box(patch: np.ndarray) -> dict | None:
    """One box -> ``{"state": "empty"|"equipped", "rarity": str|None}``; ``None`` if the patch is unusable."""
    if patch is None or patch.ndim != 3 or patch.shape[0] < 3 or patch.shape[1] < 3:
        return None
    px = patch.reshape(-1, patch.shape[2])[:, :3]
    hue, sat, val = _hsv(px)
    colourful = (sat > COLOUR_SAT) & (val > COLOUR_VAL)
    if colourful.mean() >= COLOUR_FRACTION:
        return {"state": "equipped", "rarity": rarity_for_hue(float(np.median(hue[colourful])))}
    if float(np.percentile(val, 95)) >= LIT_V95:
        return {"state": "equipped", "rarity": "common"}      # lit but not rarity-coloured (white outline)
    return {"state": "empty", "rarity": None}


def read_slots(img: np.ndarray | None) -> list[dict | None] | None:
    """The four boxes of an OCR crop (BGR/BGRA). ``None`` when there is no usable image."""
    if img is None or getattr(img, "ndim", 0) != 3 or img.shape[0] < 24 or img.shape[1] < 60:
        return None
    h, w = img.shape[:2]
    return [classify_box(img[y1:y2, x1:x2]) for x1, y1, x2, y2 in box_rects(w, h)]


def format_slots(slots) -> str:
    """``Barrel -, Mag epic, Optic -, Stock common`` (``-`` = empty); empty string when unknown."""
    if not slots:
        return ""
    parts = []
    for label, s in zip(LABELS, slots):
        if s is None:
            parts.append(f"{label} ?")
        elif s["state"] == "empty":
            parts.append(f"{label} -")
        else:
            parts.append(f"{label} {s['rarity']}")
    return ", ".join(parts)
