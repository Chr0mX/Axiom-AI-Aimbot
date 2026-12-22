"""Where the Visual Debug text panels sit (pure, no Qt) — and how they are moved.

Visual Debug draws four text panels. Each can be dragged to any position:

========== ====== =========================================== ==================
panel      anchor what it holds                                default corner
========== ====== =========================================== ==================
readout    tl     coordinates / DPI / capture / link             top-left
timing     tr     render time, data rate, stale counters         top-right
filters    br     filter funnel, rejected-box reasons            bottom-right
legend     bl     colour key and live thresholds                 bottom-left
========== ====== =========================================== ==================

(The labels next to boxes and the guides are tied to the geometry they annotate, so they stay where that geometry
is; only these panels move.)

A position is stored as **fractions of the free space**: ``fx = 0`` puts the panel's left edge ``MARGIN`` from the
surface's left edge, ``fx = 1`` puts its right edge ``MARGIN`` from the right edge (same for ``fy``). That makes a
position independent of the surface's size and of the panel's own size (a panel that grows a line can never end up
off-screen), and the four defaults are just the four corners — so *no saved position* looks exactly like the old
fixed layout. The setting is ``config.debug_panel_positions = {"readout": [fx, fy], ...}``; a missing entry means
"default corner".
"""
from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Tuple

PANELS: Tuple[str, ...] = ("readout", "timing", "filters", "legend")
ANCHOR_OF: Dict[str, str] = {"readout": "tl", "timing": "tr", "filters": "br", "legend": "bl"}
PANEL_OF_ANCHOR: Dict[str, str] = {a: p for p, a in ANCHOR_OF.items()}
LABELS: Dict[str, str] = {"readout": "Readout", "timing": "Timing", "filters": "Filters", "legend": "Legend"}
MARGIN = 8.0

Layout = Dict[str, Tuple[float, float]]


def default_fraction(name: str) -> Tuple[float, float]:
    """The corner a panel starts in, as (fx, fy)."""
    a = ANCHOR_OF.get(name, "tl")
    return (0.0 if a in ("tl", "bl") else 1.0, 0.0 if a in ("tl", "tr") else 1.0)


def _frac(v) -> Optional[float]:
    if isinstance(v, bool):               # True/False are not positions
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return min(1.0, max(0.0, f)) if math.isfinite(f) else None


def sanitize(raw) -> Layout:
    """``{panel: (fx, fy)}`` for the panels that have a usable saved position; everything else (unknown names, wrong
    shapes, NaN/inf, strings) is dropped, numbers are clamped to 0..1. Never raises."""
    out: Layout = {}
    if not isinstance(raw, Mapping):
        return out
    for name in PANELS:
        v = raw.get(name)
        if isinstance(v, (list, tuple)) and len(v) == 2:
            fx, fy = _frac(v[0]), _frac(v[1])
            if fx is not None and fy is not None:
                out[name] = (fx, fy)
    return out


def encode(layout: Mapping) -> Dict[str, list]:
    """JSON-safe form of a layout (what config.json and the web snapshot carry)."""
    return {k: [round(v[0], 4), round(v[1], 4)] for k, v in sanitize(layout).items()}


def fraction_for(layout: Mapping, name: str) -> Tuple[float, float]:
    return sanitize(layout).get(name) or default_fraction(name)


def is_custom(layout: Mapping, name: str) -> bool:
    return name in sanitize(layout)


def _free(total, size, margin) -> float:
    try:
        f = float(total) - float(size) - 2.0 * margin
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return f if math.isfinite(f) and f > 0.0 else 0.0


def place(layout: Mapping, name: str, surface_w, surface_h, panel_w, panel_h,
          margin: float = MARGIN) -> Tuple[float, float]:
    """Top-left corner of a panel on a surface. Always inside the surface when the panel fits; a panel larger than
    the surface is pinned to the margin. Bad numbers give the margin, never an exception."""
    fx, fy = fraction_for(layout, name)
    return (margin + fx * _free(surface_w, panel_w, margin),
            margin + fy * _free(surface_h, panel_h, margin))


def to_fractions(x, y, surface_w, surface_h, panel_w, panel_h, margin: float = MARGIN) -> Tuple[float, float]:
    """The inverse of ``place``: the fractions that put the panel's top-left corner at (x, y), clamped so the panel
    stays on the surface. Used while dragging."""
    def one(pos, total, size):
        free = _free(total, size, margin)
        try:
            p = float(pos)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if free <= 0.0 or not math.isfinite(p):
            return 0.0
        return min(1.0, max(0.0, (p - margin) / free))
    return one(x, surface_w, panel_w), one(y, surface_h, panel_h)


def set_position(layout: Mapping, name: str, fx: float, fy: float) -> Dict[str, list]:
    """A new encoded layout with one panel moved (unknown panel names are ignored)."""
    cur = sanitize(layout)
    if name in PANELS:
        a, b = _frac(fx), _frac(fy)
        if a is not None and b is not None:
            cur[name] = (a, b)
    return encode(cur)


def reset(layout: Mapping, name: Optional[str] = None) -> Dict[str, list]:
    """A new encoded layout with one panel (or, with ``name=None``, every panel) back at its default corner."""
    cur = sanitize(layout)
    if name is None:
        return {}
    cur.pop(name, None)
    return encode(cur)
