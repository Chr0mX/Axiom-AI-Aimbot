"""Detector configuration: one dataclass, JSON round trip, clamped on load."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from dataclasses import dataclass


def _clamp(value, lo, hi, default):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return min(hi, max(lo, v))


@dataclass
class DetectorConfig:
    # ── Sampling ──────────────────────────────────────────────────────────
    sample_fps: float = 5.0          # analysed frames per video second (0 = every frame)
    sample_every_n: int = 0          # > 0 overrides sample_fps: every Nth frame
    # ── Weapon recognition ────────────────────────────────────────────────
    ocr_min_ratio: float = 0.72      # fuzzy text match needed to name a weapon
    template_min_score: float = 0.70 # matchTemplate score needed to name a label
    template_margin: float = 0.04    # best must beat the runner-up by this much
    weapon_min_conf: float = 0.55    # fused confidence needed to report a weapon
    ocr_weight: float = 0.6
    template_weight: float = 0.4
    # ── Optic recognition ─────────────────────────────────────────────────
    optic_min_conf: float = 0.60     # optic is only named at/above this confidence
    hud_min_contrast: float = 12.0   # weapon-name crop contrast below this = HUD not visible
    optic_empty_contrast: float = 6.0   # flat optic crop (std dev) = empty slot
    optic_min_sharpness: float = 25.0   # Laplacian variance below this = blurred / animating
    # ── Slots ─────────────────────────────────────────────────────────────
    slot_margin: float = 0.08        # relative highlight difference needed to name a slot
    # ── Temporal confirmation ─────────────────────────────────────────────
    confirm_samples: int = 3         # a value must appear this often ...
    confirm_window: int = 5          # ... in the last N usable observations
    switch_holdoff_s: float = 1.0    # after a weapon change, wait this long for the optic
    # ── Files ─────────────────────────────────────────────────────────────
    template_dir: str = "templates"
    catalog_path: str = ""           # "" = built-in catalogue
    profile_path: str = "hud_profile.json"
    # ── Session ───────────────────────────────────────────────────────────
    checkpoint_every_s: float = 30.0  # video seconds between checkpoint writes
    udp_idle_timeout_s: float = 5.0   # UDP input ends after this long without a frame

    def validate(self) -> "DetectorConfig":
        d = DetectorConfig()
        self.sample_fps = _clamp(self.sample_fps, 0.0, 240.0, d.sample_fps)
        self.sample_every_n = int(_clamp(self.sample_every_n, 0, 100000, d.sample_every_n))
        for name in ("ocr_min_ratio", "template_min_score", "weapon_min_conf", "optic_min_conf",
                     "ocr_weight", "template_weight", "template_margin", "slot_margin"):
            setattr(self, name, _clamp(getattr(self, name), 0.0, 1.0, getattr(d, name)))
        for name in ("hud_min_contrast", "optic_empty_contrast", "optic_min_sharpness"):
            setattr(self, name, _clamp(getattr(self, name), 0.0, 255.0 * 255.0, getattr(d, name)))
        self.confirm_window = int(_clamp(self.confirm_window, 1, 100, d.confirm_window))
        self.confirm_samples = int(_clamp(self.confirm_samples, 1, self.confirm_window, d.confirm_samples))
        self.switch_holdoff_s = _clamp(self.switch_holdoff_s, 0.0, 30.0, d.switch_holdoff_s)
        self.checkpoint_every_s = _clamp(self.checkpoint_every_s, 1.0, 3600.0, d.checkpoint_every_s)
        self.udp_idle_timeout_s = _clamp(self.udp_idle_timeout_s, 0.5, 600.0, d.udp_idle_timeout_s)
        if self.ocr_weight + self.template_weight <= 0:
            self.ocr_weight, self.template_weight = d.ocr_weight, d.template_weight
        return self

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "DetectorConfig":
        cfg = cls()
        known = {f.name for f in dataclasses.fields(cls)}
        for key, value in (data or {}).items():
            if key in known:           # unknown keys (older/newer files) are ignored
                setattr(cfg, key, value)
        return cfg.validate()

    def digest(self) -> str:
        """Stable hash of everything that changes recognition results (for checkpoints)."""
        keys = sorted(self.to_dict().items())
        keys = [(k, v) for k, v in keys if k not in ("checkpoint_every_s", "udp_idle_timeout_s")]
        return hashlib.sha1(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:16]

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "DetectorConfig":
        if not path or not os.path.isfile(path):
            return cls().validate()
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return cls().validate()
        return cls.from_dict(data if isinstance(data, dict) else {})
