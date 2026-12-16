"""Per-frame analysis: HUD extraction -> OCR + template recognition -> fused Observation."""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .config import DetectorConfig
from .fusion import Observation, OpticObs, OpticState, WeaponObs, fuse_optic, fuse_weapon
from .hud import HudProfile, extract, prepare_for_ocr, prepare_for_template, quality
from .recognition.catalog import Catalog, load_catalog
from .recognition.ocr import OcrReader, match_optic, match_weapon
from .recognition.slots import detect_slot
from .recognition.templates import TemplateLibrary


class Analyzer:
    """Stateless per frame; everything heavy (OCR model, templates) is built once."""

    def __init__(self, cfg: DetectorConfig, profile: HudProfile, catalog: Optional[Catalog] = None,
                 ocr: Optional[OcrReader] = None, weapon_templates: Optional[TemplateLibrary] = None,
                 optic_templates: Optional[TemplateLibrary] = None) -> None:
        self.cfg = cfg
        self.profile = profile
        self.catalog = catalog or load_catalog(cfg.catalog_path)
        self.ocr = ocr
        self.weapon_templates = weapon_templates if weapon_templates is not None else \
            TemplateLibrary.load(cfg.template_dir, "weapons", self.catalog)
        self.optic_templates = optic_templates if optic_templates is not None else \
            TemplateLibrary.load(cfg.template_dir, "optics", self.catalog)

    @classmethod
    def from_config(cls, cfg: DetectorConfig, profile: HudProfile, use_ocr: bool = True,
                    ocr_install: str = "ask") -> "Analyzer":
        """``ocr_install``: what to do when PaddleOCR is missing - 'ask' / 'always' / 'never' (see paddle_setup).
        Without PaddleOCR the analyzer continues template-only."""
        ocr = None
        if use_ocr:
            from . import paddle_setup
            if paddle_setup.ensure_paddleocr(ocr_install):
                from .recognition.ocr import PaddleOcrReader
                ocr = PaddleOcrReader()
        return cls(cfg, profile, ocr=ocr)

    def describe(self) -> str:
        return (f"OCR={'on' if self.ocr else 'off'}  weapon templates={len(self.weapon_templates)}  "
                f"optic templates={len(self.optic_templates)}  template dir="
                f"{os.path.abspath(self.cfg.template_dir)}")

    def analyze(self, frame: np.ndarray, ts_s: float, frame_idx: int) -> Observation:
        cfg = self.cfg
        crops = extract(frame, self.profile)

        name_crop = crops.get("weapon_name")
        hud_visible = name_crop is not None and quality(name_crop).contrast >= cfg.hud_min_contrast

        # ── weapon ────────────────────────────────────────────────────────
        weapon = WeaponObs()
        if hud_visible:
            ocr_match = None
            if self.ocr is not None:
                lines = self.ocr.read(prepare_for_ocr(name_crop))
                ocr_match = match_weapon(lines, self.catalog, cfg.ocr_min_ratio)
            icon = crops.get("weapon_icon")
            tm = self.weapon_templates.match(prepare_for_template(icon)) \
                if icon is not None and len(self.weapon_templates) else None
            weapon = fuse_weapon(ocr_match, tm, cfg)

        # ── optic ─────────────────────────────────────────────────────────
        optic_crop = crops.get("optic_icon")
        if optic_crop is None or not hud_visible:
            optic = OpticObs(OpticState.UNREADABLE)
        else:
            q = quality(optic_crop)
            tm = self.optic_templates.match(prepare_for_template(optic_crop)) if len(self.optic_templates) else None
            ocr_o = None
            text_crop = crops.get("optic_name")
            if self.ocr is not None and text_crop is not None:
                ocr_o = match_optic(self.ocr.read(prepare_for_ocr(text_crop)), self.catalog, cfg.ocr_min_ratio)
            optic = fuse_optic(True, True, q.contrast, q.sharpness, tm, ocr_o, cfg)

        # ── slot ──────────────────────────────────────────────────────────
        slot = detect_slot(crops.get("slot_primary"), crops.get("slot_secondary"), cfg.slot_margin)
        return Observation(ts_s, frame_idx, slot.slot, slot.margin, hud_visible, weapon, optic)
