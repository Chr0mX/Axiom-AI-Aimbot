"""Text recognition: PaddleOCR reader + fuzzy matching of the text to the catalogue."""

from __future__ import annotations

import difflib
import logging
import re
from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

from core.weapon_context import normalise

from .catalog import Catalog, Item

logger = logging.getLogger(__name__)

_TEXT_FILTER = re.compile(r"[^A-Za-z0-9 .,:;/\-_%()\[\]']")


@dataclass
class OcrLine:
    text: str
    score: float          # recogniser confidence 0..1


class OcrReader(Protocol):
    def read(self, image_bgr: np.ndarray) -> list[OcrLine]: ...


class PaddleOcrReader:
    """Lazy PaddleOCR wrapper (optional dependency; same constructor fallbacks as ``core.ocr_inference``)."""

    def __init__(self) -> None:
        self._ocr = None

    def _build(self):
        from ..paddle_setup import ensure_packages_on_path
        ensure_packages_on_path()               # a copy installed by 'Install PaddleOCR.bat' lives in AppData
        try:
            from paddleocr import PaddleOCR      # type: ignore[import]
        except Exception as exc:
            raise RuntimeError("PaddleOCR is not installed (see 'Install PaddleOCR.bat'): " + str(exc)) from exc
        kwarg_sets = [
            dict(lang="en", device="cpu", enable_mkldnn=False, cpu_threads=1,
                 use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False),
            dict(lang="en", device="cpu", enable_mkldnn=False, cpu_threads=1),
            dict(lang="en", use_gpu=False, use_angle_cls=False, show_log=False, cpu_threads=1),
            dict(lang="en"),
        ]
        last = None
        for kw in kwarg_sets:
            try:
                return PaddleOCR(**kw)
            except Exception as exc:             # constructor args differ between versions
                last = exc
        raise RuntimeError(f"PaddleOCR initialisation failed: {last}")

    def read(self, image_bgr: np.ndarray) -> list[OcrLine]:
        if self._ocr is None:
            self._ocr = self._build()
        rgb = image_bgr[:, :, ::-1] if image_bgr.ndim == 3 else np.stack([image_bgr] * 3, -1)
        return parse_paddle_result(self._ocr.ocr(np.ascontiguousarray(rgb)))


def parse_paddle_result(result) -> list[OcrLine]:
    """Normalise PaddleOCR 3.x (dict pages) and 2.x (nested list) results to ``OcrLine``s."""
    lines: list[OcrLine] = []
    for page in result or []:
        if isinstance(page, dict):
            texts = page.get("rec_texts") or page.get("rec_text") or []
            scores = page.get("rec_scores") or page.get("rec_score") or []
            if isinstance(texts, str):
                texts, scores = [texts], [scores] if not isinstance(scores, list) else scores
            for i, t in enumerate(texts):
                s = float(scores[i]) if i < len(scores) else 0.5
                clean = _TEXT_FILTER.sub("", str(t)).strip()
                if clean:
                    lines.append(OcrLine(clean, max(0.0, min(1.0, s))))
        elif isinstance(page, list):
            for item in page:
                if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], (list, tuple)):
                    clean = _TEXT_FILTER.sub("", str(item[1][0])).strip()
                    if clean:
                        s = float(item[1][1]) if len(item[1]) > 1 else 0.5
                        lines.append(OcrLine(clean, max(0.0, min(1.0, s))))
    return lines


@dataclass
class TextMatch:
    name: str             # canonical catalogue name
    ratio: float          # fuzzy similarity of the text to the best alias (0..1)
    confidence: float     # ratio x recogniser score
    text: str             # the OCR text that produced it


def _similarity(a: str, b: str) -> float:
    """1.0 for equal, high for near equal; a whole-word containment counts but is discounted."""
    if not a or not b:
        return 0.0
    r = difflib.SequenceMatcher(None, a, b).ratio()
    if len(b) >= 4 and (b in a or a in b):
        r = max(r, 0.88 * min(len(a), len(b)) / max(len(a), len(b)) + 0.12)
    return r


def match_text(lines: list[OcrLine], items: list[Item], min_ratio: float) -> Optional[TextMatch]:
    """Best catalogue item for the OCR lines, or None if nothing is similar enough.

    An ambiguous match (a second item nearly as similar) is rejected rather than guessed.
    """
    best: Optional[TextMatch] = None
    for line in lines:
        key = normalise(line.text)
        if len(key) < 2:
            continue
        per_item = []
        for it in items:
            r = max((_similarity(key, normalise(n)) for n in it.all_names()), default=0.0)
            per_item.append((r, it))
        per_item.sort(key=lambda p: p[0], reverse=True)
        if not per_item or per_item[0][0] < min_ratio:
            continue
        top_r, top = per_item[0]
        runner = per_item[1][0] if len(per_item) > 1 else 0.0
        if runner >= top_r - 0.02 and runner >= min_ratio:        # tie between two different weapons
            continue
        cand = TextMatch(top.name, top_r, top_r * line.score, line.text)
        if best is None or cand.confidence > best.confidence:
            best = cand
    return best


def match_weapon(lines: list[OcrLine], catalog: Catalog, min_ratio: float) -> Optional[TextMatch]:
    return match_text(lines, catalog.weapons, min_ratio)


def match_optic(lines: list[OcrLine], catalog: Catalog, min_ratio: float) -> Optional[TextMatch]:
    return match_text(lines, catalog.optics, min_ratio)
