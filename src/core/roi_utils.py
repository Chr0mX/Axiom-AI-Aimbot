"""Pure helpers for ``"x1,y1,x2,y2"`` region strings (game.json, hud_roi_coords, ocr_roi_coords)."""

from __future__ import annotations

OCR_ROI_DEFAULT = "1500,954,1869,1057"


def parse_roi(text) -> tuple[int, int, int, int] | None:
    """Parse ``"x1,y1,x2,y2"`` into ints, or None for anything unusable.

    Rejects empty text, wrong field count, non-integers, negatives and
    zero/negative width or height (x2 <= x1 or y2 <= y1).
    """
    if not isinstance(text, str):
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        return None
    try:
        x1, y1, x2, y2 = (int(p) for p in parts)
    except ValueError:
        return None
    if min(x1, y1, x2, y2) < 0 or x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def clamp_roi(roi: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int] | None:
    """Clamp ``roi`` to a ``width`` x ``height`` frame; None if nothing is left."""
    x1, y1, x2, y2 = roi
    x1, y1 = min(max(x1, 0), width), min(max(y1, 0), height)
    x2, y2 = min(max(x2, 0), width), min(max(y2, 0), height)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2
