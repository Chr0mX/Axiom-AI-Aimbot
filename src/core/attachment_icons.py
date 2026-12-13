"""Name the attachment in a lit HUD box by matching it against a user-built icon library.

No artwork ships with Axiom. ``tools/build_attachment_templates.py`` turns the user's own icon pack
(black silhouettes plus a manifest) into small mask PNGs in ``user/attachment_icons/`` and writes an
``index.json`` listing ``{file, name, category, variant}``. This module loads that folder and answers
*which item is this box?* for a BGR patch cut out of the OCR crop.

The match is category agnostic: every box is compared with every icon, and the box takes its category
from the winner (the box order differs between weapons, so a box position says nothing). The result is
conservative: a weak best score, or a near-tie between different categories, gives ``None``; a near-tie
inside one category gives that category without an item name. Never guesses.

Scores are measured on three real HUD crops only (see ``MATCH_MIN``/``MATCH_LEAD``): treat them as
untested on live frames, other rarities and bright backgrounds. OpenCV is imported lazily; without it
or without a library every function reports "unknown".
"""
from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

SIZE = 32                  # comparison resolution (px)
EDGE_MARGIN = 0.14         # frame/border share cut from every side before comparing
MATCH_MIN = 0.60           # best score needed at all
MATCH_LEAD = 0.08          # lead over the best other item needed to name it

# icon folder name -> the label a box takes from its match
CATEGORY_LABELS = {
    "Optics": "Optic",
    "Barrels_and_Lasers": "Barrel",
    "Magazines": "Mag",
    "Stocks_and_Shields": "Stock",
    "HopUps": "Hop-up",
    "Bolts": "Bolt",
    "Unconfirmed_or_Experimental": "Other",
}

_INDEX = "index.json"


def category_label(category: str | None) -> str | None:
    if not category:
        return None
    return CATEGORY_LABELS.get(category, str(category).replace("_", " "))


@dataclass
class IconLibrary:
    names: list            # item display names (one per item)
    categories: list       # item category (folder) per item
    rows: np.ndarray       # (n_variants, SIZE*SIZE) zero-mean unit-norm vectors
    owner: np.ndarray      # (n_variants,) item index of each row

    def __len__(self) -> int:
        return len(self.names)


def _cv2():
    try:
        import cv2
        return cv2
    except Exception:       # missing module on a bare machine: identification just stays off
        return None


def _unit(v: np.ndarray) -> np.ndarray | None:
    v = v.astype(np.float32).ravel()
    v = v - v.mean()
    n = float(np.sqrt((v * v).sum()))
    return v / n if n > 1e-6 else None


def _reduce(gray: np.ndarray, cv2) -> np.ndarray:
    return cv2.resize(gray.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def _template_vectors(mask: np.ndarray, cv2) -> list:
    """Vectors of one template mask (glyph = bright): the whole icon and its frame-less centre."""
    m = mask.astype(np.float32)
    if m.max() > 1.5:
        m = m / 255.0
    h, w = m.shape[:2]
    c = int(round(min(h, w) * EDGE_MARGIN))
    out = []
    for part in (m, m[c:h - c, c:w - c]):
        if part.shape[0] < 8 or part.shape[1] < 8:
            continue
        blurred = cv2.GaussianBlur(part, (0, 0), max(0.8, min(part.shape[:2]) / 40.0))
        v = _unit(_reduce(blurred, cv2))
        if v is not None:
            out.append(v)
    return out


def load_library(directory: str) -> IconLibrary | None:
    """Read ``<directory>/index.json`` and its PNG masks; ``None`` when absent, empty or unreadable."""
    cv2 = _cv2()
    if cv2 is None:
        return None
    index = os.path.join(directory, _INDEX)
    try:
        with open(index, encoding="utf-8") as f:
            entries = json.load(f).get("icons", [])
    except (OSError, ValueError, AttributeError):
        return None
    root = os.path.realpath(directory)
    names: list = []
    cats: list = []
    ids: dict = {}
    rows: list = []
    owner: list = []
    for e in entries:
        try:
            path = os.path.realpath(os.path.join(directory, str(e["file"])))
            if not path.startswith(root + os.sep):      # an index entry may not point outside the folder
                continue
            mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            name, cat = str(e["name"]), str(e["category"])
        except (KeyError, TypeError):
            continue
        if mask is None:
            continue
        vecs = _template_vectors(mask, cv2)
        if not vecs:
            continue
        key = (cat, name)
        if key not in ids:
            ids[key] = len(names)
            names.append(name)
            cats.append(cat)
        for v in vecs:
            rows.append(v)
            owner.append(ids[key])
    if not rows:
        return None
    return IconLibrary(names, cats, np.stack(rows), np.asarray(owner, dtype=np.int32))


def prepare_patch(patch: np.ndarray) -> np.ndarray | None:
    """A BGR/BGRA box patch -> the comparison vector (glyph = bright), ``None`` if unusable."""
    cv2 = _cv2()
    if cv2 is None or patch is None or getattr(patch, "ndim", 0) != 3:
        return None
    h, w = patch.shape[:2]
    if h < 8 or w < 8:
        return None
    gray = cv2.cvtColor(np.ascontiguousarray(patch[:, :, :3]), cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = int(round(min(h, w) * EDGE_MARGIN))
    gray = gray[m:h - m, m:w - m]
    g = _reduce(gray, cv2)
    lo, hi = float(np.percentile(g, 10)), float(np.percentile(g, 97))
    if hi - lo < 12.0:                      # flat patch: nothing to compare
        return None
    return _unit(np.clip((g - lo) / (hi - lo), 0.0, 1.0))


def match_icon(patch: np.ndarray, library: IconLibrary | None) -> dict | None:
    """Best match for one lit box: ``{"name", "category", "score", "lead"}`` or ``None``.

    ``name`` is ``None`` when several items of one category tie (the category is still known).
    """
    if library is None or not len(library):
        return None
    q = prepare_patch(patch)
    if q is None:
        return None
    sims = library.rows @ q
    per_item = np.full(len(library), -1.0, dtype=np.float32)
    np.maximum.at(per_item, library.owner, sims)
    order = np.argsort(per_item)[::-1]
    best = int(order[0])
    score = float(per_item[best])
    if score < MATCH_MIN:
        return None
    runner = float(per_item[order[1]]) if len(order) > 1 else -1.0
    lead = score - runner
    if lead >= MATCH_LEAD:
        return {"name": library.names[best], "category": library.categories[best],
                "score": round(score, 3), "lead": round(lead, 3)}
    close = [int(i) for i in order if score - float(per_item[i]) < MATCH_LEAD]
    cats = {library.categories[i] for i in close}
    if len(cats) == 1:
        return {"name": None, "category": library.categories[best], "score": round(score, 3), "lead": round(lead, 3)}
    return None


# ---- the shared on-disk library (cached; re-read when index.json changes) --------------------------------

_lock = threading.Lock()
_UNSET = object()
_cache: dict = {"stamp": _UNSET, "lib": None}


def library_dir() -> str:
    from .paths import user_path
    return user_path("attachment_icons")


def get_library() -> IconLibrary | None:
    """The user's icon library, cached until ``index.json`` changes. ``None`` when none was built."""
    d = library_dir()
    try:
        st = os.stat(os.path.join(d, _INDEX))
        stamp = (d, st.st_mtime_ns, st.st_size)
    except OSError:
        stamp = None
    with _lock:
        if _cache["stamp"] == stamp:
            return _cache["lib"]
        lib = load_library(d) if stamp is not None else None
        _cache["stamp"], _cache["lib"] = stamp, lib      # an unreadable library is cached too (no retry per frame)
        if stamp is not None and lib is None:
            logger.warning("[AttachmentIcons] %s could not be loaded; names stay off", d)
        return lib
