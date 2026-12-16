"""Which weapon slot is in hand? Classic-vision cues for OCR1's weapon bars (pure numpy; cv2 only for the glyph).

The HUD draws the in-hand weapon's name bar brighter / more saturated than the holstered one, and
puts a swap-key glyph (e.g. "Y") beside the holstered weapon's name. Two independent cues:

* ``bar_score``   - mean saturation x value of the bar pixels around a name, text pixels excluded.
* ``glyph_score`` - template match of a user-captured key glyph in the strip left of a name.

``decide_held`` combines them: agreement = confident, disagreement = unknown (never a guess).
All thresholds below are UNTESTED on real HUD crops; tune them with real ROI images.
"""

from __future__ import annotations

COLOUR_MARGIN = 0.30     # panel-colour share the matching bar must lead the others by (0-1)
BAR_MARGIN = 0.10        # the brighter bar must lead every other readable slot by this much (0-1)
GLYPH_THRESHOLD = 0.60   # TM_CCOEFF_NORMED score at or above which the glyph counts as present
_TEXT_MIN_CHANNEL = 170  # pixels whose weakest channel is this bright are white text, not bar
_MIN_PIXELS = 8


def _clip_rect(img, x1, y1, x2, y2):
    h, w = img.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2 + 0.999)), min(h, int(y2 + 0.999))
    return (x1, y1, x2, y2) if x2 - x1 >= 2 and y2 - y1 >= 2 else None


def bar_score(img, box) -> float | None:
    """Mean saturation x value (0-1) of the bar around a name box, white text pixels excluded."""
    import numpy as np
    if img is None or box is None or getattr(img, "ndim", 0) != 3:
        return None
    bh = box[3] - box[1]
    rect = _clip_rect(img, box[0] - bh, box[1], box[2] + bh, box[3])
    if rect is None:
        return None
    x1, y1, x2, y2 = rect
    px = img[y1:y2, x1:x2].reshape(-1, img.shape[2])[:, :3].astype(np.float32)
    mx, mn = px.max(axis=1), px.min(axis=1)
    keep = mn < _TEXT_MIN_CHANNEL
    if int(keep.sum()) < _MIN_PIXELS:
        return None
    mx, mn = mx[keep], mn[keep]
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1.0), 0.0)
    return float((sat * (mx / 255.0)).mean())


def glyph_score(img, box, template) -> float | None:
    """Best template-match score (0-1) in the strip left of a name box; None without template/cv2/room."""
    if img is None or box is None or template is None:
        return None
    try:
        import cv2
    except ImportError:
        return None
    bh = max(1.0, box[3] - box[1])
    rect = _clip_rect(img, box[0] - 3 * bh, box[1] - bh * 0.5, box[0], box[3] + bh * 0.5)
    if rect is None:
        return None
    x1, y1, x2, y2 = rect
    strip = img[y1:y2, x1:x2]
    th, tw = template.shape[:2]
    if strip.shape[0] < th or strip.shape[1] < tw:
        return None
    g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY) if strip.ndim == 3 else strip
    t = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY) if template.ndim == 3 else template
    res = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
    val = float(res.max())
    return val if val == val else None


def decide_held(cues: dict, bar_margin: float = BAR_MARGIN, glyph_thr: float = GLYPH_THRESHOLD,
                colour_margin: float = COLOUR_MARGIN) -> tuple[str | None, str | None]:
    """``{slot: {"colour":…, "bar":…, "glyph":…}}`` (readable weapons only) -> ``(held_slot, how)`` or ``(None, None)``.

    ``colour`` (panel colour match) decides when decisive; a glyph on another slot contradicts it (unknown).
    Otherwise ``bar``/``glyph`` as before. ``how`` names the cues used; disagreement or no signal -> unknown.
    """
    if len(cues) < 2:
        return None, None
    colour_pick = None
    cols = sorted(((c.get("colour"), s) for s, c in cues.items() if c.get("colour") is not None), reverse=True)
    if len(cols) == len(cues) and cols[0][0] - cols[1][0] >= colour_margin:
        colour_pick = cols[0][1]
    if colour_pick is not None:
        gl = {s: c.get("glyph") for s, c in cues.items()}
        if all(v is not None for v in gl.values()):
            holstered = [s for s, v in gl.items() if v >= glyph_thr]
            if holstered and colour_pick in holstered:
                return None, None
            if len(holstered) == len(cues) - 1:
                return colour_pick, "colour+glyph"
        return colour_pick, "colour"
    bar_pick = None
    bars = sorted(((c.get("bar"), s) for s, c in cues.items() if c.get("bar") is not None), reverse=True)
    if len(bars) == len(cues) and bars[0][0] - bars[1][0] >= bar_margin:
        bar_pick = bars[0][1]
    glyph_pick = None
    gl = {s: c.get("glyph") for s, c in cues.items()}
    if all(v is not None for v in gl.values()):
        holstered = [s for s, v in gl.items() if v >= glyph_thr]
        if len(holstered) == len(cues) - 1:
            glyph_pick = next(s for s in cues if s not in holstered)
    if bar_pick and glyph_pick:
        return (bar_pick, "bar+glyph") if bar_pick == glyph_pick else (None, None)
    if bar_pick:
        return bar_pick, "bar"
    if glyph_pick:
        return glyph_pick, "glyph"
    return None, None


# --- name row + panel colour --------------------------------------------------------------------

_PANEL_MIN_SAT = 0.25     # panel pixels must be colourful (the gun icon / ammo digits are white or grey)
_PANEL_MIN_VAL = 80
_SAME_RARITY_DIST = 0.15  # bars whose colours are this close cannot be told apart by colour
_ASSIGN_MAX_DIST = 0.30   # a panel pixel further than this from every bar colour votes for nobody
_MIN_PANEL_PIXELS = 30


def name_row(items, size=None):
    """OCR items ``[(text, (x1,y1,x2,y2))]`` -> name entries of the bottom text row, left to right.

    Drops ammo digits / infinity / tick tokens (they sit above the name bars or are too short), pairs the slot
    digit box that precedes a name (PC layout ``2 PROWLER | 3 HAVOC``) with it, otherwise ``#rank`` is the slot key.
    Each entry: ``{"text", "slot", "box"}``.
    """
    names = []
    digits = []
    for text, box in items or []:
        if box is None:
            continue
        t = (text or "").strip()
        if t.isdigit() and len(t) <= 2:
            digits.append((t, box))
        elif sum(c.isalnum() for c in t) >= 3 and not t.isdigit():
            names.append((t, box))
    if not names:
        return []
    low = max((b[1] + b[3]) / 2 for _t, b in names)
    row = [(t, b) for t, b in names
           if low - (b[1] + b[3]) / 2 <= 0.6 * max(1.0, b[3] - b[1])]
    row.sort(key=lambda it: it[1][0])
    used: set[int] = set()
    out = []
    for rank, (t, b) in enumerate(row, start=1):
        bh = max(1.0, b[3] - b[1])
        slot = None
        best = None
        for i, (d, db) in enumerate(digits):
            gap = b[0] - db[2]
            if i in used or gap < -2 or gap > 3 * bh or abs((db[1] + db[3]) / 2 - (b[1] + b[3]) / 2) > bh:
                continue
            if best is None or gap < best[0]:
                best = (gap, i, d)
        if best is not None:
            used.add(best[1])
            slot = best[2]
        out.append({"text": t, "slot": slot or f"#{rank}", "box": b})
    return out


def _chroma(px):
    """BGR pixels (n,3) -> 2-D chroma (hue as an angle x saturation), brightness-independent."""
    import numpy as np
    b, g, r = px[:, 0], px[:, 1], px[:, 2]
    # opponent axes: robust, cheap hue/saturation equivalent
    x = r - 0.5 * (g + b)
    y = 0.8660254 * (g - b)
    mx = np.maximum(np.maximum(r, g), np.maximum(b, 1.0))
    return np.stack([x / mx, y / mx], axis=1)


def _colourful(px):
    import numpy as np
    mx, mn = px.max(axis=1), px.min(axis=1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1.0), 0.0)
    return (mx >= _PANEL_MIN_VAL) & (mn < _TEXT_MIN_CHANNEL) & (sat >= _PANEL_MIN_SAT)


def bar_colour(img, box):
    """Chroma of the bar around a name box (text pixels excluded) or None."""
    import numpy as np
    if img is None or box is None or getattr(img, "ndim", 0) != 3:
        return None
    bh = box[3] - box[1]
    rect = _clip_rect(img, box[0] - 0.3 * bh, box[1], box[2] + 0.3 * bh, box[3])
    if rect is None:
        return None
    x1, y1, x2, y2 = rect
    px = img[y1:y2, x1:x2].reshape(-1, img.shape[2])[:, :3].astype(np.float32)
    px = px[_colourful(px)]
    if len(px) < _MIN_PIXELS_BAR:
        return None
    return np.median(_chroma(px), axis=0)


_MIN_PIXELS_BAR = 6


def colour_scores(img, boxes):
    """Per name box: share of the big panel's colour that matches that name's bar (0-1), or all None.

    The panel behind the weapon icon / ammo takes the rarity colour of the HELD weapon and each name bar carries
    its own weapon's rarity colour, so the bar whose colour fills the panel is the held one. ``None`` for every
    box when the panel or the bars give no usable colour, or two bars share a colour (same rarity).
    """
    import numpy as np
    n = len(boxes)
    blank = [None] * n
    if img is None or n < 1 or getattr(img, "ndim", 0) != 3:
        return blank
    bars = [bar_colour(img, b) for b in boxes]
    if any(c is None for c in bars):
        return blank
    for i in range(n):
        for j in range(i + 1, n):
            if float(np.linalg.norm(bars[i] - bars[j])) < _SAME_RARITY_DIST:
                return blank
    bh = max(b[3] - b[1] for b in boxes)
    top = min(b[1] for b in boxes)
    rect = _clip_rect(img, min(b[0] for b in boxes) - bh, top - 7 * bh,
                      max(b[2] for b in boxes) + bh, top - 1.0 * bh)
    if rect is None:
        return blank
    x1, y1, x2, y2 = rect
    px = img[y1:y2, x1:x2].reshape(-1, img.shape[2])[:, :3].astype(np.float32)
    px = px[_colourful(px)]
    if len(px) < _MIN_PANEL_PIXELS:
        return blank
    ch = _chroma(px)
    d = np.stack([np.linalg.norm(ch - c, axis=1) for c in bars], axis=1)
    nearest = d.argmin(axis=1)
    ok = d.min(axis=1) <= _ASSIGN_MAX_DIST
    total = int(ok.sum())
    if total < _MIN_PANEL_PIXELS:
        return blank
    return [float(((nearest == i) & ok).sum()) / total for i in range(n)]
