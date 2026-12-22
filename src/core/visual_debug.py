"""Optional visual debugging for the overlays — coordinates, state, transforms and timing (pure, read-only).

Everything here is OFF by default and reads only; it never writes ``config``, never touches a filter result and
never reaches a device output. A surface (the in-game Qt overlay, the baked-in UVC/NDI/UDP preview, the Web ESP
page) asks :func:`options` once per frame; ``None`` (master switch off, or no option on) means "do nothing at all",
so nothing is built, formatted or collected while the feature is off.

One builder, three thin renderers. :func:`build` turns the live state into a list of draw *ops* in the surface's
own coordinate space (plus text panels) and each surface just draws them, so the debug picture cannot disagree
between the in-game overlay, the preview and the web page:

* ``("line", x1, y1, x2, y2, style)``  ``("rect", x, y, w, h, style)``  ``("ellipse", x, y, w, h, style)``
* ``("cross", x, y, r, style)``  ``("dot", x, y, r, style)``  ``("text", x, y, text, style)``
* panels: ``{anchor: [(text, style), ...]}`` with anchor ``tl`` / ``tr`` / ``bl`` / ``br``

**Raw vs transformed.** The reference guides come in two kinds that are drawn differently on purpose, so a broken
transform cannot hide inside the guides themselves: *raw* guides (cyan, solid) come from the surface's own pixel
geometry only (its window/frame size, nothing from ``config``); *transformed* guides (orange, dashed) come from
the config / the pipeline (crosshair, detection region, FOV). If the two disagree the readout says so.
"""
from __future__ import annotations

import json
import math
import os
import time
from array import array
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .aim_point import calculate_aim_target
from .anchor_fov import fov_center
from .capture_geometry import screen_and_offset

# ── thresholds shown in the legend (read here, never duplicated in text) ─────────────────────────────────────────
STALE_FLAG_S = 0.5        # a box's data older than this is flagged S
GRID_STEP = 100           # px between grid ticks
GRID_MAJOR = 500          # px between labelled ticks
MAX_LABELS = 16           # element labels per frame
MAX_RAW_BOXES = 24        # raw-vs-final geometry per frame
MAX_TICK_SPAN = 16384.0   # guide ticks stop here (a 16k-wide view is already past any real display)

# name -> ((r, g, b), line width px, 'solid' | 'dash' | 'dot')
STYLES: Dict[str, Tuple[Tuple[int, int, int], int, str]] = {
    "raw_ref": ((0, 255, 255), 1, "solid"),     # raw pixel reference
    "xform":   ((255, 165, 0), 1, "dash"),      # transformed reference (config / pipeline)
    "raw_geo": ((255, 0, 255), 1, "dot"),       # raw input geometry (float detector box / aim point)
    "delta":   ((255, 235, 0), 1, "solid"),     # raw -> final / raw -> predicted
    "oob":     ((255, 70, 70), 2, "solid"),     # out of bounds / clipped / mismatch
    "text":    ((235, 235, 235), 1, "solid"),
    "dim":     ((160, 160, 170), 1, "solid"),
    "warn":    ((255, 200, 60), 1, "solid"),
    "bad":     ((255, 90, 90), 1, "solid"),
}

OPTION_ATTRS = {
    "guides": "debug_guides",
    "readout": "debug_readout",
    "raw_vs_final": "debug_raw_vs_final",
    "labels": "debug_labels",
    "timing": "debug_timing",
    "legend": "debug_legend",
}


@dataclass(frozen=True)
class Options:
    guides: bool
    readout: bool
    raw_vs_final: bool
    labels: bool
    timing: bool
    legend: bool
    opacity: float          # 0.2 .. 1.0


def master_on(config) -> bool:
    """Cheapest possible gate: the master switch only."""
    return bool(getattr(config, "debug_visuals_enabled", False))


def options(config) -> Optional[Options]:
    """The active debug options, or None when nothing may be drawn (master off, or every option off)."""
    if not getattr(config, "debug_visuals_enabled", False):
        return None
    flags = {k: bool(getattr(config, attr, False)) for k, attr in OPTION_ATTRS.items()}
    if not any(flags.values()):
        return None
    try:
        opacity = float(getattr(config, "debug_opacity", 70)) / 100.0
    except (TypeError, ValueError):
        opacity = 0.7
    if not math.isfinite(opacity):
        opacity = 0.7
    return Options(opacity=max(0.2, min(1.0, opacity)), **flags)


# ── surface description ──────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class SurfaceInfo:
    """What a surface knows about its own raw pixel geometry."""
    kind: str                                    # 'overlay' | 'preview' | 'web' | 'snapshot'
    view_w: float
    view_h: float
    dpr: float = 1.0                             # the toolkit's device-pixel ratio (Qt scaling is off app-wide => 1.0)
    os_dpi_scale: Optional[float] = None         # the OS's real display scale for the window (None = unknown)
    window: Optional[Tuple[int, int, int, int]] = None                   # x, y, w, h of the drawing window
    screens: Sequence[Tuple[int, int, int, int, float]] = ()             # x, y, w, h, dpr of every monitor
    offset: Tuple[int, int] = (0, 0)             # capture -> screen shift already applied to the boxes
    raw_refs: bool = True                        # False: the surface draws its own raw guides (the web page)
    notes: Sequence[str] = ()


@dataclass
class DebugFrame:
    ops: List[tuple] = field(default_factory=list)
    panels: Dict[str, List[Tuple[str, str]]] = field(default_factory=dict)


# ── timing ───────────────────────────────────────────────────────────────────────────────────────────────────────
class RenderMonitor:
    """Render timing for the debug HUD: preallocated rings, no allocation per frame."""
    N = 240

    def __init__(self) -> None:
        self._ft = array("d", [0.0]) * self.N       # frame (draw) times, seconds
        self._at = array("d", [0.0]) * self.N       # when each frame happened (perf_counter)
        self._dc = array("d", [0.0]) * self.N       # the data counter at that time
        self.count = 0
        self.stale = 0
        self.dropped = 0

    def tick(self, frame_s: float, now: Optional[float] = None, data_count: float = 0.0) -> None:
        i = self.count % self.N
        self._ft[i] = float(frame_s)
        self._at[i] = time.perf_counter() if now is None else float(now)
        self._dc[i] = float(data_count)
        self.count += 1

    def stats(self, now: Optional[float] = None) -> Dict[str, float]:
        n = min(self.count, self.N)
        if n == 0:
            return {"n": 0, "fps": 0.0, "avg_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "data_hz": 0.0}
        now = time.perf_counter() if now is None else now
        times = sorted(self._ft[i] * 1000.0 for i in range(n))
        in_last_s = sum(1 for i in range(n) if now - self._at[i] <= 1.0)
        # data rate = change of the data counter across the last ~2 s of frames
        recent = [(self._at[i], self._dc[i]) for i in range(n) if now - self._at[i] <= 2.0]
        data_hz = 0.0
        if len(recent) >= 2:
            recent.sort()
            span = recent[-1][0] - recent[0][0]
            if span > 0:
                data_hz = max(0.0, (recent[-1][1] - recent[0][1]) / span)
        return {"n": n, "fps": float(in_last_s), "avg_ms": sum(times) / n,
                "p95_ms": times[min(n - 1, int(n * 0.95))], "max_ms": times[-1], "data_hz": data_hz}


# One monitor per surface kind, shared by the surface (which ticks it) and the snapshot dump (which reads it).
MONITORS: Dict[str, RenderMonitor] = {}


def monitor_for(kind: str) -> RenderMonitor:
    m = MONITORS.get(kind)
    if m is None:
        m = MONITORS[kind] = RenderMonitor()
    return m


def drop_monitor(kind: str) -> None:
    MONITORS.pop(kind, None)


# ── filter bookkeeping (written by ai_loop only while the master switch is on; read-only counts) ─────────────────
_FILTERS: List[Optional[tuple]] = [None]          # (stamp, detected, class, semantic, confidence, fov)
_SURFACES: Dict[str, dict] = {}                   # last surface info per kind (for the snapshot)


def record_filters(detected: int, after_class: int, after_semantic: int, after_confidence: int, in_fov: int) -> None:
    _FILTERS[0] = (time.time(), int(detected), int(after_class), int(after_semantic), int(after_confidence), int(in_fov))


def note_surface(info: SurfaceInfo) -> None:
    d = asdict(info)
    d["noted_at"] = time.time()
    _SURFACES[info.kind] = d


# ── helpers ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _num(v, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return default
    return f if math.isfinite(f) else default


def _finite_box(b) -> Optional[Tuple[float, float, float, float]]:
    try:
        x1, y1, x2, y2 = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    return (x1, y1, x2, y2) if all(math.isfinite(v) for v in (x1, y1, x2, y2)) else None


def _in_fov(config, box, fcx: float, fcy: float, half_x: float, half_y: float) -> bool:
    """The real FOV test (rectangle, or the ellipse when the circle filter is on) — same predicate as
    ai_loop_utils.filter_boxes_by_fov, so 'selectable' here is what the aim sees."""
    x1, y1, x2, y2 = box
    if getattr(config, "fov_circle_filter_enabled", False):
        from .ai_loop_utils import _ellipse_intersects_bbox
        return bool(_ellipse_intersects_bbox(fcx, fcy, half_x, half_y, x1, y1, x2, y2))
    return x1 < fcx + half_x and x2 > fcx - half_x and y1 < fcy + half_y and y2 > fcy - half_y


def link_line(config) -> Optional[str]:
    """The LIVE MAKCU connection path (Direct / Forwarding / UDP), read from the device layer, not assumed."""
    if str(getattr(config, "mouse_move_method", "")) != "makcu":
        return None
    try:
        from win_utils.makcu_mouse import makcu_connection_info
        info = makcu_connection_info()
    except Exception:       # noqa: BLE001 - win32 not importable here (tests, non-Windows): say so
        return "MAKCU: link unavailable (device layer not loaded)"
    return ("MAKCU: " + info["summary"]) if info.get("connected") else "MAKCU: not connected"


def box_decisions(config, boxes: Sequence, confidences: Sequence, view: Tuple[float, float],
                  offset: Tuple[int, int] = (0, 0), age_s: Optional[float] = None) -> List[dict]:
    """Per drawn box: why it is (not) selectable, whether it is clipped, off-screen, stale or invalid.

    ``boxes`` are in the surface's coordinate space; the config lists (``latest_boxes``) are unshifted, so
    ``offset`` brings them into the same space for the comparison."""
    ox, oy = offset
    vw, vh = view
    fcx, fcy = fov_center(config)
    fcx, fcy = fcx + ox, fcy + oy
    half_x = _num(getattr(config, "fov_effective_size", getattr(config, "fov_size", 0))) / 2.0
    half_y = _num(getattr(config, "fov_effective_height",
                          getattr(config, "fov_height", getattr(config, "fov_size", 0)))) / 2.0
    kept = set()
    for b in (getattr(config, "latest_boxes", None) or []):
        fb = _finite_box(b)
        if fb:
            kept.add((round(fb[0] + ox, 1), round(fb[1] + oy, 1), round(fb[2] + ox, 1), round(fb[3] + oy, 1)))
    min_conf = _num(getattr(config, "min_confidence", 0.0))
    out = []
    for i, b in enumerate(boxes or []):
        fb = _finite_box(b)
        conf = _num(confidences[i]) if i < len(confidences or []) else None
        d: Dict[str, Any] = {"i": i, "conf": conf, "valid": fb is not None}
        if fb is None:
            d.update(box=None, reason="invalid/NaN", visible=False, enabled=False, clipped="", offscreen=False,
                     stale=False)
            out.append(d)
            continue
        x1, y1, x2, y2 = fb
        offscreen = x2 <= 0 or y2 <= 0 or x1 >= vw or y1 >= vh
        clipped = "".join(c for c, hit in (("L", x1 < 0), ("T", y1 < 0), ("R", x2 > vw), ("B", y2 > vh)) if hit)
        in_fov = _in_fov(config, fb, fcx, fcy, half_x, half_y)
        in_kept = (round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)) in kept
        reason = ""
        if offscreen:
            reason = "off-screen"
        elif not in_fov:
            reason = "outside FOV"
        elif not in_kept:
            reason = "single-target mode" if getattr(config, "single_target_mode", False) else "not selected"
        elif conf is not None and conf < min_conf:
            reason = "tracking only (below min conf)"
        d.update(box=fb, reason=reason, visible=not offscreen, enabled=in_fov and in_kept and not offscreen,
                 clipped=clipped, offscreen=offscreen, stale=bool(age_s is not None and age_s > STALE_FLAG_S))
        out.append(d)
    return out


# ── the builder ──────────────────────────────────────────────────────────────────────────────────────────────────
def build(config, opts: Options, surface: SurfaceInfo, boxes: Sequence, confidences: Sequence, *,
          monitor: Optional[RenderMonitor] = None, counters: Optional[dict] = None,
          now: Optional[float] = None) -> DebugFrame:
    """Everything the debug overlay draws this frame. Pure and read-only."""
    now = time.time() if now is None else now
    ox, oy = surface.offset
    # A zero / non-finite / absurd view size must never turn into millions of tick ops (or an endless loop).
    vw, vh = max(0.0, _num(surface.view_w)), max(0.0, _num(surface.view_h))
    tick_w, tick_h = min(vw, MAX_TICK_SPAN), min(vh, MAX_TICK_SPAN)
    fr = DebugFrame()
    ops = fr.ops

    last_det = _num(getattr(config, "last_detection_time", 0.0))
    age_s = max(0.0, now - last_det) if last_det > 0 else None
    cap_w = cap_h = 0
    try:
        from .ai_loop_utils import calculate_detection_region, get_capture_dimensions
        cap_w, cap_h = get_capture_dimensions(config)
        sw, sh, _, _ = screen_and_offset(config, cap_w, cap_h)
        cx, cy = _num(getattr(config, "crosshairX", 0)) + ox, _num(getattr(config, "crosshairY", 0)) + oy
        reg = calculate_detection_region(config, int(cx - ox), int(cy - oy))
    except Exception:        # noqa: BLE001 - a stub config must never break the debug draw
        sw, sh, cx, cy, reg = int(vw), int(vh), vw / 2.0, vh / 2.0, None
    fcx, fcy = fov_center(config)
    fcx, fcy = fcx + ox, fcy + oy
    fov_w = _num(getattr(config, "fov_effective_size", getattr(config, "fov_size", 0)))
    fov_h = _num(getattr(config, "fov_effective_height", getattr(config, "fov_height", getattr(config, "fov_size", 0))))
    cfg_w = _num(getattr(config, "fov_size", 0))
    cfg_h = _num(getattr(config, "fov_height", cfg_w))

    # ── guides ──────────────────────────────────────────────────────────────────────────────────────────────────
    if opts.guides:
        if surface.raw_refs:
            # RAW pixel reference: only the surface's own geometry, nothing from config.
            ops.append(("rect", 0.5, 0.5, vw - 1, vh - 1, "raw_ref"))
            ops.append(("cross", vw / 2.0, vh / 2.0, 8, "raw_ref"))
            x = 0
            while x <= tick_w:
                major = x % GRID_MAJOR == 0
                ln = 12 if major else 6
                ops.append(("line", x, 0, x, ln, "raw_ref"))
                ops.append(("line", x, vh - 1, x, vh - 1 - ln, "raw_ref"))
                if major and x:
                    ops.append(("text", x + 2, 24, str(x), "raw_ref"))
                x += GRID_STEP
            y = 0
            while y <= tick_h:
                major = y % GRID_MAJOR == 0
                ln = 12 if major else 6
                ops.append(("line", 0, y, ln, y, "raw_ref"))
                ops.append(("line", vw - 1, y, vw - 1 - ln, y, "raw_ref"))
                if major and y:
                    ops.append(("text", 16, y - 2, str(y), "raw_ref"))
                y += GRID_STEP
        # TRANSFORMED reference: derived from config / the pipeline.
        ops.append(("cross", cx, cy, 12, "xform"))
        ops.append(("text", cx + 14, cy - 6, "xhair %d,%d" % (round(cx), round(cy)), "xform"))
        if abs(cx - vw / 2.0) >= 1 or abs(cy - vh / 2.0) >= 1:
            ops.append(("line", vw / 2.0, vh / 2.0, cx, cy, "delta"))
        if reg and reg.get("width", 0) > 0 and reg.get("height", 0) > 0:
            ops.append(("rect", reg["left"] + ox, reg["top"] + oy, reg["width"], reg["height"], "xform"))
            ops.append(("text", reg["left"] + ox + 4, reg["top"] + oy + 12,
                        "ROI %dx%d @%d,%d" % (reg["width"], reg["height"], reg["left"] + ox, reg["top"] + oy), "xform"))
        if (abs(cfg_w - fov_w) >= 1 or abs(cfg_h - fov_h) >= 1) and cfg_w > 0 and cfg_h > 0:
            shape = "ellipse" if getattr(config, "fov_circle_filter_enabled", False) else "rect"
            ops.append((shape, fcx - cfg_w / 2.0, fcy - cfg_h / 2.0, cfg_w, cfg_h, "xform"))
            ops.append(("text", fcx - cfg_w / 2.0 + 4, fcy - cfg_h / 2.0 + 12,
                        "FOV cfg %dx%d (eff %dx%d)" % (cfg_w, cfg_h, fov_w, fov_h), "xform"))

    decisions = box_decisions(config, boxes, confidences, (vw, vh), (ox, oy), age_s) if (
        opts.raw_vs_final or opts.labels or opts.readout) else []

    # ── raw vs final geometry ───────────────────────────────────────────────────────────────────────────────────
    if opts.raw_vs_final:
        aim_part = str(getattr(config, "aim_part", "head"))
        head_ratio = _num(getattr(config, "head_height_ratio", 0.26), 0.26)
        rounds = surface.kind in ("overlay", "preview")      # those two draw from integer pixels
        for d in decisions[:MAX_RAW_BOXES]:
            fb = d["box"]
            if fb is None:
                continue
            x1, y1, x2, y2 = fb
            ops.append(("rect", x1, y1, x2 - x1, y2 - y1, "raw_geo"))            # the float detector box
            ops.append(("dot", (x1 + x2) / 2.0, (y1 + y2) / 2.0, 2, "raw_geo"))  # pivot
            ax, ay = calculate_aim_target([x1, y1, x2, y2], aim_part, head_ratio, config)
            ops.append(("dot", ax, ay, 3, "raw_geo"))                              # raw aim point
            fx, fy = (round(ax), round(ay)) if rounds else (ax, ay)                # where the surface draws it
            if math.hypot(fx - ax, fy - ay) >= 0.5:
                ops.append(("line", ax, ay, fx, fy, "delta"))
            if d["offscreen"]:
                ex = min(max((x1 + x2) / 2.0, 0.0), vw - 1)
                ey = min(max((y1 + y2) / 2.0, 0.0), vh - 1)
                ops.append(("cross", ex, ey, 7, "oob"))
                ops.append(("text", ex + 9, ey + 4, "off-screen", "oob"))
            elif d["clipped"]:
                ops.append(("rect", x1, y1, x2 - x1, y2 - y1, "oob"))
                ops.append(("text", x1 + 2, y2 + 12, "clip " + d["clipped"], "oob"))
        if getattr(config, "aim_prediction_active", False):
            lb = _finite_box(getattr(config, "display_locked_box", None) or ())
            px, py = _num(getattr(config, "aim_predicted_x", 0.0)) + ox, _num(getattr(config, "aim_predicted_y", 0.0)) + oy
            if lb:
                lx1, ly1, lx2, ly2 = lb[0] + ox, lb[1] + oy, lb[2] + ox, lb[3] + oy
                rx, ry = calculate_aim_target([lx1, ly1, lx2, ly2], aim_part, head_ratio, config)
                ops.append(("line", rx, ry, px, py, "delta"))
                ops.append(("text", px + 8, py - 8, "pred d(%.1f,%.1f)" % (px - rx, py - ry), "delta"))
            ops.append(("dot", px, py, 4, "raw_geo"))

    # ── element labels ──────────────────────────────────────────────────────────────────────────────────────────
    if opts.labels:
        age_txt = "-" if age_s is None else "%dms" % round(age_s * 1000)
        for d in decisions[:MAX_LABELS]:
            fb = d["box"]
            if fb is None:
                continue
            flags = "V%s E%s C%s S%s" % tuple("+" if f else "-" for f in
                                              (d["visible"], d["enabled"], bool(d["clipped"]), d["stale"]))
            conf = "-" if d["conf"] is None else "%.2f" % d["conf"]
            text = "#%d c%s %s %s" % (d["i"], conf, age_txt, flags)
            if d["reason"]:
                text += "  x " + d["reason"]
            style = "bad" if d["reason"] in ("off-screen", "invalid/NaN") else ("warn" if d["reason"] else "text")
            ops.append(("text", fb[0], max(10.0, fb[1] - 18.0), text, style))

    # ── panels ──────────────────────────────────────────────────────────────────────────────────────────────────
    if opts.readout:
        L = fr.panels.setdefault("tl", [])
        L.append(("DEBUG %s  (RAW = surface px, CFG/XFORM = pipeline)" % surface.kind, "dim"))
        if surface.raw_refs:                     # a surface that only mirrors server numbers has no raw pixels to report
            dpi = "" if surface.os_dpi_scale is None else "  os-scale %.2f" % surface.os_dpi_scale
            L.append(("RAW   view %dx%d  dpr %.2f%s" % (vw, vh, surface.dpr, dpi), "raw_ref"))
            if surface.window:
                L.append(("RAW   window @%d,%d %dx%d" % surface.window, "raw_ref"))
            for n, s in enumerate(surface.screens):
                L.append(("RAW   screen%d @%d,%d %dx%d dpr %.2f" % ((n,) + tuple(s)),
                          "warn" if (s[0] < 0 or s[1] < 0) else "raw_ref"))
        L.append(("CFG   screen %dx%d  capture %dx%d  %s" % (
            _num(getattr(config, "width", 0)), _num(getattr(config, "height", 0)), cap_w, cap_h,
            str(getattr(config, "screenshot_method", "?"))), "xform"))
        L.append(("XFORM offset %d,%d  surface-screen %dx%d  xhair %d,%d" % (ox, oy, sw, sh, round(cx), round(cy)), "xform"))
        L.append(("XFORM fov centre %d,%d  cfg %dx%d eff %dx%d" % (round(fcx), round(fcy), cfg_w, cfg_h, fov_w, fov_h), "xform"))
        if surface.kind == "overlay" and (abs(vw - _num(getattr(config, "width", vw))) >= 1
                                          or abs(vh - _num(getattr(config, "height", vh))) >= 1):
            L.append(("!! overlay %dx%d != config %dx%d" % (vw, vh, _num(getattr(config, "width", 0)),
                                                           _num(getattr(config, "height", 0))), "bad"))
        if surface.os_dpi_scale is not None and abs(surface.os_dpi_scale - surface.dpr) >= 0.01:
            L.append(("!! os scale %.2f vs toolkit dpr %.2f (Qt scaling is off: sizes are physical px)"
                      % (surface.os_dpi_scale, surface.dpr), "warn"))
        link = link_line(config)
        if link:
            L.append((link, "bad" if "not connected" in link or "unavailable" in link else "text"))
        for note in surface.notes:
            L.append((str(note), "dim"))

    if opts.timing:
        T = fr.panels.setdefault("tr", [])
        st = monitor.stats() if monitor is not None else {"n": 0}
        if st["n"]:
            T.append(("render %d fps  frame avg %.2f  p95 %.2f  max %.2f ms" % (
                st["fps"], st["avg_ms"], st["p95_ms"], st["max_ms"]), "text"))
            T.append(("data %.1f Hz vs render %d Hz   age %s" % (
                st["data_hz"], st["fps"], "-" if age_s is None else "%d ms" % round(age_s * 1000)), "text"))
        else:
            T.append(("render: no frames timed yet", "dim"))
        c = counters or {}
        T.append(("stale %d  dropped %d  torn-held %d  expired %d" % (
            c.get("stale", 0), c.get("dropped", 0), c.get("torn", 0), c.get("expired", 0)), "text"))
        try:
            from .pipeline_stats import fresh
            ps = fresh(config)
        except Exception:      # noqa: BLE001
            ps = {}
        fa, lp = ps.get("frame_age"), ps.get("loop_period")
        if fa:
            T.append(("pipeline frame_age p50 %.1f p95 %.1f ms" % (fa.get("p50", 0), fa.get("p95", 0)), "dim"))
        if lp:
            T.append(("pipeline loop period p50 %.1f ms" % lp.get("p50", 0), "dim"))
        q = counters.get("queue_depth") if counters else None
        if q is not None:
            T.append(("overlay queue depth %s" % q, "dim"))

    if opts.labels:
        flt = _FILTERS[0]
        B = fr.panels.setdefault("br", [])
        if flt and now - flt[0] < 5.0:
            B.append(("filters: det %d > class %d > semantic %d > conf %d > FOV %d" % flt[1:], "text"))
        else:
            B.append(("filters: no data (not detecting)", "dim"))
        reasons: Dict[str, int] = {}
        for d in decisions:
            if d["reason"]:
                reasons[d["reason"]] = reasons.get(d["reason"], 0) + 1
        if reasons:
            B.append(("rejected: " + ", ".join("%s x%d" % kv for kv in sorted(reasons.items())), "warn"))

    if opts.legend:
        G = fr.panels.setdefault("bl", [])
        G.append(("LEGEND", "dim"))
        G.append(("cyan solid   RAW px: view bounds, centre, ticks every %d (labels %d)" % (GRID_STEP, GRID_MAJOR), "raw_ref"))
        G.append(("orange dash  XFORM: config crosshair, ROI, configured FOV", "xform"))
        G.append(("magenta dot  RAW geometry: float box, pivot, aim point", "raw_geo"))
        G.append(("yellow line  delta: raw -> drawn, raw aim -> predicted", "delta"))
        G.append(("red          clipped / off-screen / mismatch", "oob"))
        G.append(("flags  V visible  E enabled(in FOV)  C clipped  S stale(> %.2fs)" % STALE_FLAG_S, "text"))
        try:
            from .overlay_feed import stale_after_s
            drop = stale_after_s(getattr(config, "detect_interval", 0.0))
        except Exception:      # noqa: BLE001
            drop = 1.5
        G.append(("min_conf %.2f  aim %s head_ratio %.2f  ROI %s  stale-drop %.2fs  alpha %d%%" % (
            _num(getattr(config, "min_confidence", 0.0)), str(getattr(config, "aim_part", "?")),
            _num(getattr(config, "head_height_ratio", 0.0)), _num(getattr(config, "detect_range_size", 0)),
            drop, round(opts.opacity * 100)), "text"))
    return fr


def rgba(style: str, opacity: float) -> Tuple[int, int, int, int]:
    """Colour of a style key with the user's debug opacity applied."""
    (r, g, b), _w, _d = STYLES.get(style, STYLES["text"])
    return r, g, b, int(255 * max(0.0, min(1.0, opacity)))


# ── snapshot dump ────────────────────────────────────────────────────────────────────────────────────────────────
SNAPSHOT_CONFIG_FIELDS = (
    "width", "height", "crosshairX", "crosshairY", "screenshot_method", "mouse_move_method",
    "fov_size", "fov_height", "fov_effective_size", "fov_effective_height", "fov_circle_filter_enabled",
    "fov_shrink_mode", "fov_reduce_on_target_enabled", "detect_range_size", "min_confidence", "tracking_confidence",
    "aim_part", "head_height_ratio", "aim_custom_y_pct", "aim_x_offset_frac", "aim_y_offset_frac",
    "box_color_theme", "box_full_rect", "box_line_thickness", "show_fov", "show_boxes", "show_detect_range",
    "show_tracer_line", "show_crosshair", "single_target_mode", "AimToggle", "Running",
    "uvc_crop_mode", "uvc_width", "uvc_height", "uvc_actual_width", "uvc_actual_height",
    "udp_width", "udp_height", "ndi_width", "ndi_height", "detect_interval", "max_queue_size",
    "debug_visuals_enabled", "debug_guides", "debug_readout", "debug_raw_vs_final", "debug_labels",
    "debug_timing", "debug_legend", "debug_opacity",
)       # display/geometry/filter state only — never tokens, paths or credentials


def _clean(obj):
    """JSON-safe copy: non-finite floats -> None, unknown objects -> str."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


def snapshot(config, monitors: Optional[Dict[str, RenderMonitor]] = None, now: Optional[float] = None) -> dict:
    """One frame of everything needed to debug a picture side by side: config subset, viewport/DPI per surface,
    raw inputs, transformed coordinates and the filter decisions. Read-only."""
    now = time.time() if now is None else now
    if monitors is None:
        monitors = MONITORS
    cap_w, cap_h = 0, 0
    try:
        from .ai_loop_utils import calculate_detection_region, get_capture_dimensions
        cap_w, cap_h = get_capture_dimensions(config)
        sw, sh, ox, oy = screen_and_offset(config, cap_w, cap_h)
        reg = calculate_detection_region(config, int(_num(getattr(config, "crosshairX", 0))),
                                         int(_num(getattr(config, "crosshairY", 0))))
    except Exception:      # noqa: BLE001
        sw = sh = ox = oy = 0
        reg = None
    boxes = list(getattr(config, "latest_all_boxes", None) or [])
    confs = list(getattr(config, "latest_all_confidences", None) or [])
    last_det = _num(getattr(config, "last_detection_time", 0.0))
    age_s = max(0.0, now - last_det) if last_det > 0 else None
    decisions = box_decisions(config, boxes, confs, (sw, sh), (0, 0), age_s)
    aim_part = str(getattr(config, "aim_part", "head"))
    head_ratio = _num(getattr(config, "head_height_ratio", 0.26), 0.26)
    for d, raw in zip(decisions, boxes):
        d["raw_box"] = list(raw)[:4] if isinstance(raw, (list, tuple)) else None
        if d["box"] is not None:
            ax, ay = calculate_aim_target(list(d["box"]), aim_part, head_ratio, config)
            d["aim_point"] = [ax, ay]
    try:
        from version import __version__ as version
    except Exception:      # noqa: BLE001
        version = "?"
    flt = _FILTERS[0]
    out = {
        "schema": 1, "taken_at": now, "taken_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)),
        "app_version": version,
        "config": {k: getattr(config, k, None) for k in SNAPSHOT_CONFIG_FIELDS},
        "viewport": {"capture": [cap_w, cap_h], "screen": [sw, sh], "offset": [ox, oy],
                     "detect_region": reg, "surfaces": dict(_SURFACES)},
        "raw": {"boxes": boxes, "confidences": confs, "locked_box": getattr(config, "display_locked_box", None),
                "aim_predicted": [getattr(config, "aim_predicted_x", None), getattr(config, "aim_predicted_y", None)]
                if getattr(config, "aim_prediction_active", False) else None,
                "data_age_s": age_s},
        "transformed": {"fov_center": list(fov_center(config)), "crosshair": [getattr(config, "crosshairX", None),
                                                                              getattr(config, "crosshairY", None)]},
        "filters": {"counts": None if not flt else dict(zip(("stamp", "detected", "after_class", "after_semantic",
                                                             "after_confidence", "in_fov"), flt)),
                    "decisions": decisions},
        "timing": {k: m.stats() for k, m in (monitors or {}).items()},
        "makcu_link": link_line(config),
    }
    return _clean(out)


def save_snapshot(config, monitors: Optional[Dict[str, RenderMonitor]] = None, directory: Optional[str] = None,
                  keep: int = 50) -> str:
    """Write :func:`snapshot` to ``user/debug_snapshots/visual-debug-<time>.json`` (atomic) and return the path.
    Old dumps beyond ``keep`` are removed so the folder cannot grow without bound."""
    if directory is None:
        from .paths import user_path
        directory = user_path("debug_snapshots")
    os.makedirs(directory, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    n = 1                                        # zero-padded counter: names sort chronologically on their own
    path = os.path.join(directory, "visual-debug-%s-%02d.json" % (stamp, n))
    while os.path.exists(path):
        n += 1
        path = os.path.join(directory, "visual-debug-%s-%02d.json" % (stamp, n))
    text = json.dumps(snapshot(config, monitors), indent=2, allow_nan=False)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)
    try:
        # Oldest first by modification time: sorting the NAMES put "...-2.json" before "....json" ('-' < '.'), so
        # a pruning pass could delete the newest dump of a second.
        dumps = [f for f in os.listdir(directory) if f.startswith("visual-debug-") and f.endswith(".json")]
        dumps.sort(key=lambda f: (os.stat(os.path.join(directory, f)).st_mtime_ns, f))
        for f in dumps[:-keep]:
            os.remove(os.path.join(directory, f))
    except OSError:
        pass
    return path
