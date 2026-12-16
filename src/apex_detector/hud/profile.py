"""HUD profile: named screen regions stored as resolution-independent fractions.

A profile calibrated on a 1080p recording works unchanged on 1440p/4K footage of
the same HUD layout, because every rectangle is ``(x, y, w, h)`` as a fraction of
the frame. Only the HUD *layout* (game updates, HUD scale setting) needs a new
calibration.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# name -> (label shown while calibrating, required for detection)
REGIONS: dict[str, tuple[str, bool]] = {
    "weapon_name": ("equipped weapon NAME text", True),
    "optic_icon": ("optic icon of the equipped weapon", True),
    "weapon_icon": ("equipped weapon ICON (for template matching)", False),
    "slot_primary": ("primary weapon slot box", False),
    "slot_secondary": ("secondary weapon slot box", False),
    "optic_name": ("optic NAME text, if the HUD shows one", False),
}

_REF_W, _REF_H = 1920, 1080

# Rough starting points for Apex @1080p (bottom-right HUD, ``game.json`` strip
# 1490,900,1870,1080). They are guesses meant to be replaced by `calibrate`.
_DEFAULT_PX: dict[str, tuple[int, int, int, int]] = {
    "weapon_name": (1515, 1031, 314, 29),
    "weapon_icon": (1500, 975, 360, 55),
    "optic_icon": (1510, 930, 60, 40),
    "slot_primary": (1500, 1000, 175, 70),
    "slot_secondary": (1685, 1000, 175, 70),
}

Rect = tuple[float, float, float, float]


@dataclass
class HudProfile:
    regions: dict[str, Rect] = field(default_factory=dict)
    reference: tuple[int, int] = (_REF_W, _REF_H)
    calibrated: bool = False

    # -- access --------------------------------------------------------------
    def has(self, name: str) -> bool:
        return name in self.regions

    def rect_px(self, name: str, width: int, height: int) -> Optional[tuple[int, int, int, int]]:
        """(x1, y1, x2, y2) in pixels of a ``width`` x ``height`` frame, clamped; None if empty."""
        r = self.regions.get(name)
        if r is None:
            return None
        x1 = int(round(max(0.0, min(1.0, r[0])) * width))
        y1 = int(round(max(0.0, min(1.0, r[1])) * height))
        x2 = int(round(max(0.0, min(1.0, r[0] + r[2])) * width))
        y2 = int(round(max(0.0, min(1.0, r[1] + r[3])) * height))
        if x2 - x1 < 2 or y2 - y1 < 2:
            return None
        return x1, y1, x2, y2

    def set_pixels(self, name: str, x: int, y: int, w: int, h: int, frame_w: int, frame_h: int) -> None:
        self.regions[name] = (x / frame_w, y / frame_h, w / frame_w, h / frame_h)

    # -- persistence ---------------------------------------------------------
    def to_dict(self) -> dict:
        return {"version": 1, "reference": list(self.reference), "calibrated": self.calibrated,
                "regions": {k: [round(v, 6) for v in r] for k, r in self.regions.items()}}

    @classmethod
    def from_dict(cls, data: dict) -> "HudProfile":
        prof = cls()
        ref = data.get("reference") or [_REF_W, _REF_H]
        try:
            prof.reference = (int(ref[0]), int(ref[1]))
        except (TypeError, ValueError, IndexError):
            pass
        prof.calibrated = bool(data.get("calibrated", False))
        for name, r in (data.get("regions") or {}).items():
            try:
                x, y, w, h = (float(v) for v in r)
            except (TypeError, ValueError):
                continue
            if name in REGIONS and w > 0 and h > 0 and 0 <= x <= 1 and 0 <= y <= 1:
                prof.regions[name] = (x, y, w, h)
        return prof

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "HudProfile":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("HUD profile must be a JSON object")
        return cls.from_dict(data)

    def copy(self) -> "HudProfile":
        return HudProfile(regions=dict(self.regions), reference=self.reference, calibrated=self.calibrated)

    def missing_required(self) -> list[str]:
        return [n for n, (_, req) in REGIONS.items() if req and n not in self.regions]


def default_profile() -> HudProfile:
    prof = HudProfile()
    for name, (x, y, w, h) in _DEFAULT_PX.items():
        prof.set_pixels(name, x, y, w, h, _REF_W, _REF_H)
    return prof


def load_or_default(path: str) -> HudProfile:
    if path and os.path.isfile(path):
        return HudProfile.load(path)
    return default_profile()


def crop(frame: np.ndarray, profile: HudProfile, name: str) -> Optional[np.ndarray]:
    """BGR crop of one region, or None if the region is absent/degenerate."""
    h, w = frame.shape[:2]
    rect = profile.rect_px(name, w, h)
    if rect is None:
        return None
    x1, y1, x2, y2 = rect
    return frame[y1:y2, x1:x2]
