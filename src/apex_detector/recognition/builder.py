"""Template builder: turn the user's own recordings into the template library.

Weapons can be bootstrapped automatically (frames where OCR confidently names the weapon);
optics need one labelled sample each (``--at <time> --label <name>``) because the HUD gives
no text to learn them from.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..analyzer import Analyzer
from ..hud import extract, prepare_for_template
from ..video.source import FileSource
from .templates import NONE_LABEL, TemplateLibrary


def save_region_sample(frame: np.ndarray, analyzer: Analyzer, kind: str, label: str,
                       template_dir: str) -> Optional[str]:
    """Save the calibrated icon region of ``frame`` as a template. kind: 'weapons' | 'optics'."""
    region = "weapon_icon" if kind == "weapons" else "optic_icon"
    crop = extract(frame, analyzer.profile).get(region)
    if crop is None:
        return None
    if kind == "weapons":
        label = analyzer.catalog.canonical_weapon(label) or label
    elif label != NONE_LABEL:
        label = analyzer.catalog.canonical_optic(label) or label
    return TemplateLibrary.save_sample(template_dir, kind, label, prepare_for_template(crop))


def auto_weapon_templates(video: str, analyzer: Analyzer, template_dir: str, max_per_label: int = 3,
                          min_conf: float = 0.8, min_gap_s: float = 5.0, sample_fps: float = 2.0,
                          progress: Optional[Callable[[float], None]] = None) -> dict[str, int]:
    """Scan ``video`` and save weapon-icon samples wherever OCR confidently names the weapon."""
    saved: dict[str, int] = {}
    last_t: dict[str, float] = {}
    src = FileSource(video, sample_fps=sample_fps)
    try:
        for fr in src:
            obs = analyzer.analyze(fr.image, fr.ts_s, fr.index)
            w = obs.weapon
            if progress:
                progress(fr.ts_s)
            if not w.name or w.confidence < min_conf or w.source == "none":
                continue
            if saved.get(w.name, 0) >= max_per_label or fr.ts_s - last_t.get(w.name, -1e9) < min_gap_s:
                continue
            if save_region_sample(fr.image, analyzer, "weapons", w.name, template_dir):
                saved[w.name] = saved.get(w.name, 0) + 1
                last_t[w.name] = fr.ts_s
    finally:
        src.close()
    return saved
