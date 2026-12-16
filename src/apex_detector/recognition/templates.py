"""OpenCV template matching against an on-disk library of weapon / optic icons.

Layout (``DetectorConfig.template_dir``)::

    templates/weapons/R_301_Carbine.png          one or more samples per label,
    templates/weapons/R_301_Carbine__2.png       extra samples use ``__<n>``
    templates/optics/3x_HCOG_Ranger.png
    templates/optics/none.png                    the empty optic slot ("no optic")

File names are matched to catalogue names by letters+digits only, so ``R_301_Carbine``
and ``R-301 Carbine`` are the same label. Templates are stored as the scale-normalised
grey crop of the calibrated region, so they follow the HUD profile.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from core.weapon_context import normalise

from .catalog import Catalog

NONE_LABEL = "(none)"
_PAD = 4                          # search tolerance in pixels around the nominal position
_SCALES = (0.92, 1.0, 1.08)       # small scale search to absorb HUD scale / resampling differences
_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


@dataclass
class TemplateMatch:
    label: str
    score: float          # TM_CCOEFF_NORMED of the best sample, -1..1 (clamped to 0..1)
    margin: float         # best label score minus the runner-up label's score
    runner_up: Optional[str] = None


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "item"


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)


def _flat_score(query: np.ndarray, level: float) -> float:
    """Score a flat template: only a (nearly) flat query at about the same brightness matches."""
    if float(query.std()) > 4.0:
        return 0.0
    return max(0.0, 1.0 - abs(float(query.mean()) - level) / 48.0)


class TemplateLibrary:
    def __init__(self) -> None:
        self._samples: dict[str, list[np.ndarray]] = {}

    # -- loading / saving ------------------------------------------------------
    @classmethod
    def load(cls, directory: str, kind: str, catalog: Catalog) -> "TemplateLibrary":
        """Load ``<directory>/<kind>`` ('weapons' | 'optics'); unknown file names are skipped."""
        lib = cls()
        folder = os.path.join(directory, kind)
        if not os.path.isdir(folder):
            return lib
        canon = catalog.canonical_weapon if kind == "weapons" else catalog.canonical_optic
        for fname in sorted(os.listdir(folder)):
            stem, ext = os.path.splitext(fname)
            if ext.lower() not in _IMG_EXT:
                continue
            base = stem.split("__")[0]
            if kind == "optics" and normalise(base) in ("none", "noptic", "empty"):
                label = NONE_LABEL
            else:
                label = canon(base.replace("_", " "))
            if label is None:
                continue
            img = cv2.imread(os.path.join(folder, fname), cv2.IMREAD_GRAYSCALE)
            if img is not None and img.size:
                lib._samples.setdefault(label, []).append(img)
        return lib

    @staticmethod
    def save_sample(directory: str, kind: str, label: str, image: np.ndarray) -> str:
        folder = os.path.join(directory, kind)
        os.makedirs(folder, exist_ok=True)
        base = "none" if label == NONE_LABEL else safe_filename(label)
        path = os.path.join(folder, base + ".png")
        n = 2
        while os.path.exists(path):
            path = os.path.join(folder, f"{base}__{n}.png")
            n += 1
        cv2.imwrite(path, _gray(image))
        return path

    def add(self, label: str, image: np.ndarray) -> None:
        self._samples.setdefault(label, []).append(_gray(image))

    # -- matching --------------------------------------------------------------
    def labels(self) -> list[str]:
        return sorted(self._samples)

    def __len__(self) -> int:
        return len(self._samples)

    def match(self, query: np.ndarray) -> Optional[TemplateMatch]:
        """Best label for ``query`` (BGR or grey crop), or None for an empty library."""
        if not self._samples:
            return None
        q = _gray(query)
        qh, qw = q.shape[:2]
        if qh < 4 or qw < 4:
            return None
        padded = cv2.copyMakeBorder(q, _PAD, _PAD, _PAD, _PAD, cv2.BORDER_REPLICATE)
        scores: dict[str, float] = {}
        for label, samples in self._samples.items():
            best = -1.0
            for t in samples:
                base = cv2.resize(t, (qw, qh), interpolation=cv2.INTER_AREA if t.shape[1] > qw else cv2.INTER_LINEAR)
                for s in _SCALES:
                    tw, th = max(3, int(round(qw * s))), max(3, int(round(qh * s)))
                    if tw > padded.shape[1] or th > padded.shape[0]:
                        continue
                    tt = base if s == 1.0 else cv2.resize(base, (tw, th), interpolation=cv2.INTER_LINEAR)
                    if float(tt.std()) < 1.0:                       # flat template (e.g. empty optic slot)
                        best = max(best, _flat_score(q, float(tt.mean())))
                        continue
                    res = cv2.matchTemplate(padded, tt, cv2.TM_CCOEFF_NORMED)
                    v = float(np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0).max())
                    best = max(best, v)
            scores[label] = best
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top = ranked[0]
        runner = ranked[1] if len(ranked) > 1 else (None, 0.0)
        return TemplateMatch(top_label, max(0.0, min(1.0, top)), max(0.0, top - max(0.0, runner[1])), runner[0])
