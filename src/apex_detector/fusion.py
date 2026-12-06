"""Detection fusion: combine OCR + template evidence into one confidence-scored observation.

Optic states
------------
NONE        the HUD is readable and the optic slot is positively empty (empty-slot template
            matched, or the crop is flat)
KNOWN       a catalogue optic was recognised with confidence >= ``optic_min_conf``
UNKNOWN     the slot holds something readable that matches no catalogue optic well enough
UNREADABLE  not enough visual evidence: HUD hidden/faded, region missing, or the icon is blurred
            (animation, motion) — never reported as an optic and never clears the last state
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .config import DetectorConfig
from .recognition.ocr import TextMatch
from .recognition.templates import NONE_LABEL, TemplateMatch


class OpticState(str, Enum):
    NONE = "none"
    KNOWN = "known"
    UNKNOWN = "unknown"
    UNREADABLE = "unreadable"


@dataclass
class WeaponObs:
    name: Optional[str] = None       # None = nothing reliable this frame
    confidence: float = 0.0
    source: str = "none"             # 'both' | 'ocr' | 'template' | 'none'
    disagree: bool = False           # OCR and template named different weapons


@dataclass
class OpticObs:
    state: OpticState = OpticState.UNREADABLE
    name: Optional[str] = None       # set only when state == KNOWN
    confidence: float = 0.0


@dataclass
class Observation:
    ts_s: float
    frame_idx: int
    slot: str                        # 'primary' | 'secondary' | 'unknown'
    slot_margin: float
    hud_visible: bool
    weapon: WeaponObs
    optic: OpticObs


_SINGLE_SOURCE = 0.85               # one source alone is worth less than two that agree
_AGREE_BONUS = 0.10
_DISAGREE_FACTOR = 0.5


def _template_ok(tm: Optional[TemplateMatch], cfg: DetectorConfig) -> bool:
    return tm is not None and tm.score >= cfg.template_min_score and tm.margin >= cfg.template_margin


def _combine(ocr_name, ocr_conf, tm_name, tm_conf, cfg: DetectorConfig):
    """Merge up to two named candidates -> (name, confidence, source, disagree)."""
    if ocr_name and tm_name:
        if ocr_name == tm_name:
            wsum = cfg.ocr_weight + cfg.template_weight
            conf = (cfg.ocr_weight * ocr_conf + cfg.template_weight * tm_conf) / wsum
            return ocr_name, min(1.0, conf + _AGREE_BONUS), "both", False
        if ocr_conf >= tm_conf:
            return ocr_name, ocr_conf * _DISAGREE_FACTOR, "both", True
        return tm_name, tm_conf * _DISAGREE_FACTOR, "both", True
    if ocr_name:
        return ocr_name, ocr_conf * _SINGLE_SOURCE, "ocr", False
    if tm_name:
        return tm_name, tm_conf * _SINGLE_SOURCE, "template", False
    return None, 0.0, "none", False


def fuse_weapon(ocr: Optional[TextMatch], tmpl: Optional[TemplateMatch], cfg: DetectorConfig) -> WeaponObs:
    ocr_name = ocr.name if ocr is not None and ocr.ratio >= cfg.ocr_min_ratio else None
    ocr_conf = ocr.confidence if ocr_name else 0.0
    tm_name = tmpl.label if _template_ok(tmpl, cfg) and tmpl.label != NONE_LABEL else None
    tm_conf = tmpl.score if tm_name else 0.0
    name, conf, source, disagree = _combine(ocr_name, ocr_conf, tm_name, tm_conf, cfg)
    if name is not None and conf < cfg.weapon_min_conf:
        return WeaponObs(None, conf, source, disagree)         # seen, but not trustworthy
    return WeaponObs(name, conf, source, disagree)


def fuse_optic(hud_visible: bool, has_region: bool, contrast: float, sharpness: float,
               tmpl: Optional[TemplateMatch], ocr: Optional[TextMatch], cfg: DetectorConfig) -> OpticObs:
    if not hud_visible or not has_region:
        return OpticObs(OpticState.UNREADABLE)

    # An explicit empty-slot template match is positive evidence of "no optic".
    if tmpl is not None and tmpl.label == NONE_LABEL and _template_ok(tmpl, cfg):
        return OpticObs(OpticState.NONE, None, tmpl.score)

    tm_name = tmpl.label if _template_ok(tmpl, cfg) and tmpl.label != NONE_LABEL else None
    tm_conf = tmpl.score if tm_name else 0.0
    ocr_name = ocr.name if ocr is not None and ocr.ratio >= cfg.ocr_min_ratio else None
    ocr_conf = ocr.confidence if ocr_name else 0.0
    name, conf, _src, _dis = _combine(ocr_name, ocr_conf, tm_name, tm_conf, cfg)
    if name is not None and conf >= cfg.optic_min_conf:
        return OpticObs(OpticState.KNOWN, name, conf)

    # Nothing recognised: flat crop = empty slot; blurred content = unreadable; otherwise unknown.
    if contrast < cfg.optic_empty_contrast:
        return OpticObs(OpticState.NONE, None, 0.7)
    if sharpness < cfg.optic_min_sharpness:
        return OpticObs(OpticState.UNREADABLE)
    return OpticObs(OpticState.UNKNOWN, None, conf)
