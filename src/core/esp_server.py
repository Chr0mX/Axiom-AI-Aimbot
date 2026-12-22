"""Web ESP overlay server.

Exposes Axiom's existing detection state (already screen-space) to a browser-based
Canvas renderer, modeled on apexsky's "backend streams state, frontend draws it"
design. The PyQt overlay stays as the on-device renderer / the GUI stays as config;
this server lets any device on the LAN open a browser and view the ESP.

Architecture (all daemon threads, read-only against Config):
  - HTTP server (stdlib) serves the static client from src/web_overlay/.
  - WebSocket server (stdlib RFC 6455, no external dep) accepts browser clients.
  - A fixed-tick broadcaster (~web_esp_fps Hz, latest-state wins) serializes a
    snapshot of Config and pushes it to all connected clients.

Access is LAN-wide (binds 0.0.0.0); no authentication required.
"""
from __future__ import annotations

import base64
import errno
import functools
import hashlib
import json
import logging
import os
import socket
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional
from urllib.parse import urlparse

import math

from . import debug_layout as _debug_layout
from . import visual_debug as _vd
from .aim_point import calculate_aim_target
from .ai_loop_utils import calculate_detection_region, get_capture_dimensions, get_effective_detect_range_size
from .anchor_fov import anchor_fov_active, fov_center
from .capture_geometry import screen_and_offset
from .anchor_prediction import anchor_active
from . import remote_recorder
from .box_style import aim_marker_thickness, detect_range_thickness, fov_thickness, tracer_thickness
from .port_probe import describe_port_conflict, port_in_use
from . import origin_policy
from .logging_config import log_throttled

logger = logging.getLogger(__name__)

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

_WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_overlay")

# ---------------------------------------------------------------------------
# Module state
# ---------------------------------------------------------------------------

_config = None
_stop = threading.Event()

_http_server: Optional[ThreadingHTTPServer] = None
_http_thread: Optional[threading.Thread] = None

_ws_listener: Optional[socket.socket] = None
_ws_accept_thread: Optional[threading.Thread] = None
_broadcast_thread: Optional[threading.Thread] = None

# conn -> its latest-only sender (see _ClientSender). Kept as a dict so the accept loop, the
# broadcaster and stop() all share one registry.
_clients: Dict[socket.socket, "_ClientSender"] = {}
_clients_lock = threading.Lock()

# Connection limits. The handshake used to run inline in the accept loop with a 5 s timeout per read: one idle
# connection delayed a real viewer by 5 s (measured), and a client trickling a byte every few seconds could hold the
# loop for minutes. Each connection now gets its own short-lived thread with a hard 3 s deadline, and one address may
# hold only a few connections.
_HANDSHAKE_DEADLINE_S = 3.0
_MAX_PENDING_HANDSHAKES = 16
_MAX_CONN_PER_IP = 8
_ip_open: Dict[str, int] = {}              # connections (handshaking or live) per client address
_conn_ip: Dict[socket.socket, str] = {}
_pending_handshakes = 0

# Per-client send deadline for the shared broadcast thread. Generous relative
# to a broadcast tick (typically 16 ms at 60 Hz) so an ordinary scheduling
# hiccup never drops a healthy client, but short enough that one wedged
# client can't hold the whole feed hostage. A client that can't absorb a
# state snapshot within this window is not keeping up with the stream
# anyway.
_BROADCAST_SEND_TIMEOUT = 2.0

_actual_ws_port: int = 0

# Start-up handshake between start() and the threads it launches. start() used to return True the moment the threads
# were created, so a port that was already taken surfaced only as a log line from the HTTP thread (after start() had
# logged "started — open <url>"): the Qt switch stayed on, config.web_esp_enabled stayed True and nothing listened.
# The threads now report whether their socket really opened, and start() answers accordingly.
_http_ready = threading.Event()      # the HTTP listener is bound (and listening: connections already queue)
_ws_ready = threading.Event()        # the WebSocket listener is bound
_http_error = ""
_http_in_use = False                 # the HTTP bind failed because the port is taken
_ws_error = ""
_last_error = ""
_START_TIMEOUT_S = 2.0

# One start()/stop() at a time (they are called from main.py, the Qt toggles and the Web Control routes, and start()
# calls stop() itself): two overlapping start()s would build two thread sets on the same ports.
_lifecycle_lock = threading.RLock()


def _serialized(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _lifecycle_lock:
            return fn(*args, **kwargs)
    return wrapper

_capture_fps: float = 0.0
_inference_fps: float = 0.0
_prev_capture_count: int = 0
_prev_inference_count: int = 0
_fps_last_t: float = 0.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lan_ip() -> str:
    """Best-effort LAN IP via the UDP-socket trick (no traffic is actually sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def connect_url() -> str:
    """URL a browser should open to view the overlay."""
    if not _config:
        return ""
    port = int(getattr(_config, "web_esp_http_port", 8080))
    ws_port = _actual_ws_port or int(getattr(_config, "web_esp_ws_port", 8765))
    return f"http://{_lan_ip()}:{port}/?ws={ws_port}"


def is_running() -> bool:
    return _http_thread is not None and _http_thread.is_alive()


def last_error() -> str:
    """Why the most recent start() returned False, as a sentence ('' when it did not fail)."""
    return _last_error


# ---------------------------------------------------------------------------
# State snapshot — built entirely from existing Config fields
# ---------------------------------------------------------------------------

def _retention_fov(c) -> dict:
    """{"retention_w", "retention_h"} while lock retention is active, else zeros."""
    try:
        from .ai_loop_utils import active_retention_fov
        wh = active_retention_fov(c)
    except Exception:
        wh = None
    return {"retention_w": int(wh[0]) if wh else 0, "retention_h": int(wh[1]) if wh else 0}


def _debug_payload(c, box_list, screen_w, screen_h, offset_x, offset_y):
    """The visual-debug ops for the page (core/visual_debug.py), or None while debug is off. The page maps them
    like boxes (X/Y scale + letterbox) and draws its own RAW canvas guides, so this surface sets raw_refs=False."""
    opts = _vd.options(c)
    if opts is None:
        _vd.drop_monitor("web")
        return None
    mon = _vd.monitor_for("web")        # ticked by the broadcast loop (build + encode time of a snapshot)
    surface = _vd.SurfaceInfo(kind="web", view_w=screen_w, view_h=screen_h, offset=(offset_x, offset_y),
                              raw_refs=False, notes=("canvas guides + scale/letterbox are drawn by the page",))
    _vd.note_surface(surface)
    fr = _vd.build(c, opts, surface, box_list, list(getattr(c, "latest_all_confidences", []) or []), monitor=mon,
                   counters={"stale": mon.stale, "dropped": mon.dropped})
    return {
        "opts": {"guides": opts.guides, "readout": opts.readout, "raw_vs_final": opts.raw_vs_final,
                 "labels": opts.labels, "timing": opts.timing, "legend": opts.legend},
        "opacity": opts.opacity,
        "ops": fr.ops,
        "panels": fr.panels,
        "layout": _debug_layout.encode(getattr(c, "debug_panel_positions", None)),   # the app's saved positions
        "styles": {k: [list(v[0]), v[1], v[2]] for k, v in _vd.STYLES.items()},
        "stale_ms": int(_vd.STALE_FLAG_S * 1000),
    }


def _build_snapshot() -> dict:
    c = _config

    # Same dimension logic ai_loop.py uses to size the detection region —
    # for 'uvc'/'ndi'/'udp' backends this is the actual live capture
    # resolution, not necessarily the full desktop.
    cap_w, cap_h = get_capture_dimensions(c)

    # The 'udp' backend is special: unlike uvc/ndi (where the capture
    # device's own frame IS the thing being viewed), a UDP stream is fed by
    # an OBS filter that spatially CROPS a sub-region out of the user's real
    # desktop — cap_w/cap_h is only that small crop's own resolution, not
    # the screen the user is actually looking at and wants the overlay
    # aligned against. There is no way to learn the crop's position within
    # the desktop from the stream itself, so this assumes the crop is
    # centered on the desktop — the same assumption ai_loop.py's aim/
    # detection-region logic already implicitly relies on (the crosshair is
    # centered within the small UDP frame; that only produces correct
    # real-screen aiming if the frame is actually centered on the real
    # crosshair), and the only sane way to crop around your crosshair for
    # an aim tool in the first place. Boxes/center are shifted by that
    # offset so they land at real desktop coordinates, matching how the
    # in-game overlay is meant to be viewed: covering the full screen.
    screen_w, screen_h, offset_x, offset_y = screen_and_offset(c, cap_w, cap_h)

    aim_part = str(getattr(c, "aim_part", "head"))
    head_ratio = float(getattr(c, "head_height_ratio", 0.26))

    def _boxes(raw, aim_out: Optional[list] = None) -> List[List[int]]:
        """Shifted integer boxes; when ``aim_out`` is given, the aim point of each kept box is appended to it
        (same shift, from the one real formula so the page never re-implements it). A box that cannot be
        converted (missing / non-finite value) is dropped from both lists together, keeping them aligned."""
        out = []
        for b in (raw or []):
            try:
                box = [int(b[0]) + offset_x, int(b[1]) + offset_y, int(b[2]) + offset_x, int(b[3]) + offset_y]
                aim = None
                if aim_out is not None:
                    ax, ay = calculate_aim_target([float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                                                  aim_part, head_ratio, c)
                    aim = [round(ax + offset_x, 1), round(ay + offset_y, 1)]
            except (TypeError, ValueError, IndexError, OverflowError):
                continue
            out.append(box)
            if aim_out is not None:
                aim_out.append(aim)
        return out

    # The region the detector really crops (clipped at the screen edge), shifted like the boxes.
    try:
        _reg = calculate_detection_region(c, int(getattr(c, "crosshairX", 0)), int(getattr(c, "crosshairY", 0)))
        detect_region = ({"x": int(_reg["left"]) + offset_x, "y": int(_reg["top"]) + offset_y,
                          "w": int(_reg["width"]), "h": int(_reg["height"])}
                         if _reg["width"] > 0 and _reg["height"] > 0 else None)
    except (TypeError, ValueError, KeyError, AttributeError):
        detect_region = None
    aim_points: list = []
    box_list = _boxes(getattr(c, "latest_all_boxes", []), aim_points)

    locked = getattr(c, "display_locked_box", None)
    try:
        locked = [
            int(locked[0]) + offset_x, int(locked[1]) + offset_y,
            int(locked[2]) + offset_x, int(locked[3]) + offset_y,
        ] if locked else None
    except (TypeError, ValueError, IndexError, OverflowError):
        locked = None

    # Predicted aim point (post prediction/Kalman): only while a lock exists and prediction or
    # Kalman is on (the Qt overlay's same gate), shifted like the boxes for a UDP crop.
    aim_predicted = None
    if getattr(c, "aim_prediction_active", False):
        try:
            aim_predicted = {
                "x": int(getattr(c, "aim_predicted_x", 0.0)) + offset_x,
                "y": int(getattr(c, "aim_predicted_y", 0.0)) + offset_y,
            }
        except (TypeError, ValueError, OverflowError):
            aim_predicted = None

    # Anchor Prediction debug overlay: actual/predicted box and centres, velocity, confidence
    # (shifted like the boxes). Present only while the toggle is on, the feature is active and
    # a prediction was published.
    anchor = None
    snap = getattr(c, "anchor_debug", None)
    if snap and getattr(c, "show_anchor_debug", False) and anchor_active(c):
        try:
            s = [float(v) for v in snap]
            anchor = {
                "box": [int(s[0]) + offset_x, int(s[1]) + offset_y, int(s[2]) + offset_x, int(s[3]) + offset_y],
                "pbox": [int(s[4]) + offset_x, int(s[5]) + offset_y, int(s[6]) + offset_x, int(s[7]) + offset_y],
                "c": [int(s[8]) + offset_x, int(s[9]) + offset_y],
                "pc": [int(s[10]) + offset_x, int(s[11]) + offset_y],
                "v": [round(s[12], 1), round(s[13], 1)],
                "conf": round(s[14], 3),
            }
        except (TypeError, ValueError, IndexError):
            anchor = None

    # Anchor FOV: the controller's real centre/anchor/prediction (shifted like the boxes), only
    # while that mode is active. Absent/None for every other mode, so older pages and the
    # other modes see exactly the previous snapshot.
    fov_center_pt = None
    afov = None
    if anchor_fov_active(c) and getattr(c, "afov_active", False):
        try:
            fcx, fcy = fov_center(c)
            fov_center_pt = {"x": int(round(fcx)) + offset_x, "y": int(round(fcy)) + offset_y}
            afov = {
                "lost": bool(getattr(c, "afov_lost", False)),
                "phase": int(getattr(c, "afov_phase", 0)),
                "anchor": {"x": int(getattr(c, "afov_anchor_x", fcx)) + offset_x,
                           "y": int(getattr(c, "afov_anchor_y", fcy)) + offset_y},
            }
        except (TypeError, ValueError):
            fov_center_pt = afov = None

    # Target link: the competing pair (core/target_relations.py), shifted like the boxes; None when the
    # toggle is off or no pair competes.
    link = None
    _lk = getattr(c, "target_link", None)
    if _lk and getattr(c, "show_target_link", False):
        try:
            link = {"near": {"x": int(round(_lk[0])) + offset_x, "y": int(round(_lk[1])) + offset_y},
                    "far": {"x": int(round(_lk[2])) + offset_x, "y": int(round(_lk[3])) + offset_y}}
        except (TypeError, ValueError, IndexError):
            link = None

    return {
        "t": int(time.monotonic() * 1000),
        # Detection counter (ai_loop bumps it per inference result); lets the page tell new data
        # from a heartbeat. None for a config that predates it.
        "seq": getattr(c, "detection_seq", None),
        "screen": {"w": screen_w, "h": screen_h},
        "center": {
            "x": int(getattr(c, "crosshairX", 0)) + offset_x,
            "y": int(getattr(c, "crosshairY", 0)) + offset_y,
        },
        # FOV centre when it is not the crosshair (Anchor FOV); null otherwise.
        "fov_center": fov_center_pt,
        "afov": afov,
        "link": link,
        "settings": {
            # fov_effective_size/_height, not the raw fov_size/fov_height
            # fields — reflects any live shrink from "Reduce FOV on Active
            # Target" so the web overlay's circle matches the in-game one
            # and what target selection actually used this frame. Falls
            # back to the raw fields for a config predating them.
            "fov_size": int(getattr(c, "fov_effective_size", getattr(c, "fov_size", 200))),
            "fov_height": int(getattr(c, "fov_effective_height", getattr(c, "fov_height", getattr(c, "fov_size", 200)))),
            # Effective size (clamped to the active capture method's own live
            # dimensions), not the raw config field — for 'uvc'/'ndi'/'udp',
            # the raw field is only validated against the full desktop
            # height and can hold a value far bigger than the actual live
            # capture frame (e.g. a small UDP crop), which would otherwise
            # draw a detect-range box that dwarfs the frame it's supposed to
            # outline. See get_effective_detect_range_size()'s docstring.
            "detect_range_size": get_effective_detect_range_size(c, (cap_w, cap_h)),
            "fov_circle_filter_enabled": bool(getattr(c, "fov_circle_filter_enabled", False)),
            # Lock retention: the outer boundary within which a locked target is
            # still tracked (not aimed) after the FOV shrinks past it. 0/0 = off,
            # so the page draws nothing and older pages ignore the keys.
            **_retention_fov(c),
            "show_fov": bool(getattr(c, "show_fov", True)),
            "show_boxes": bool(getattr(c, "show_boxes", True)),
            "box_full_rect": bool(getattr(c, "box_full_rect", False)),
            "box_line_thickness": int(getattr(c, "box_line_thickness", 0) or 0),
            "box_corner_length_pct": int(getattr(c, "box_corner_length_pct", 0) or 0),
            "show_detect_range": bool(getattr(c, "show_detect_range", True)),
            "show_aim_prediction_marker": bool(getattr(c, "show_aim_prediction_marker", True)),
            "show_anchor_debug": bool(getattr(c, "show_anchor_debug", False)) and anchor_active(c),
            "show_target_link": bool(getattr(c, "show_target_link", False)),
            "show_stick_gauge": bool(getattr(c, "show_stick_gauge", True))
                                and getattr(c, "mouse_move_method", "") == "vigem_network",
            # Line widths (px) of the FOV / Detection Range / Tracer / Predicted Aim Point.
            "fov_line_thickness": fov_thickness(c),
            "detect_range_line_thickness": detect_range_thickness(c),
            "tracer_line_thickness": tracer_thickness(c),
            "aim_marker_line_thickness": aim_marker_thickness(c),
            "show_confidence": bool(getattr(c, "show_confidence", True)),
            "show_tracer_line": bool(getattr(c, "show_tracer_line", True)),
            "tracer_from_bottom": bool(getattr(c, "tracer_from_bottom", False)),
            "show_crosshair": bool(getattr(c, "show_crosshair", False)),
            "crosshair_style": str(getattr(c, "crosshair_style", "dot")),
            "crosshair_size": int(getattr(c, "crosshair_size", 4)),
            "crosshair_color": [
                int(getattr(c, "crosshair_color_r", 255)),
                int(getattr(c, "crosshair_color_g", 255)),
                int(getattr(c, "crosshair_color_b", 255)),
            ],
            "box_color_theme": str(getattr(c, "box_color_theme", "default")),
            "chroma_box_speed": float(getattr(c, "chroma_box_speed", 1.0)),
            "aim_part": str(getattr(c, "aim_part", "head")),
            "head_height_ratio": float(getattr(c, "head_height_ratio", 0.26)),
            "aim_custom_y_pct": float(getattr(c, "aim_custom_y_pct", 30.0)),
            "min_confidence": float(getattr(c, "min_confidence", 0.5)),
        },
        # Unreduced by single_target_mode — matches what the in-game overlay draws,
        # so Web ESP always shows every detection regardless of aiming mode.
        # Visual debug (core/visual_debug.py): only present while its master switch is on.
        "debug": _debug_payload(c, box_list, screen_w, screen_h, offset_x, offset_y),
        "boxes": box_list,
        # Aim point of each box above (same index): the real calculate_aim_target, so the page's X marker and
        # tracer end point include the Aim X/Y offsets, adaptive ratio and posture-aware targeting.
        "aim_points": aim_points,
        # The real detection crop (calculate_detection_region), not a square re-derived around the crosshair.
        "detect_region": detect_region,
        "confidences": [float(x) for x in (getattr(c, "latest_all_confidences", []) or [])],
        "aim_predicted": aim_predicted,
        "anchor": anchor,
        "stick": {
            "x": float(getattr(c, "vigem_stick_x", 0.0) or 0.0),
            "y": float(getattr(c, "vigem_stick_y", 0.0) or 0.0),
            "dz": float(getattr(c, "vigem_net_input_deadzone", 0.0) or 0.0),
            "game_dz": float(getattr(c, "vigem_net_game_deadzone", 0.0) or 0.0),
        },
        "locked_box": locked,
        "locked_decaying": bool(getattr(c, "display_locked_box_is_decaying", False)),
        # Lock is held outside the control FOV: tracked, but no aiming this frame.
        "locked_track_only": bool(getattr(c, "lock_track_only", False)) and locked is not None,
        "active": bool(getattr(c, "AimToggle", False)),
        "aim_firing": bool(getattr(c, "makcu_aim_active", False)),
        "model": os.path.basename(getattr(c, "model_path", "") or ""),
        "screenshot_method": str(getattr(c, "screenshot_method", "dxcam")),
        "source_fps": float(getattr(c, "source_nominal_fps", 0.0)),
        "udp_recv_fps": round(float(getattr(c, "udp_recv_fps", 0.0)), 1),
        "capture_fps": round(_capture_fps, 1),
        "inference_fps": round(_inference_fps, 1),
        # Mouse Profile recorder announcement (None unless Axiom's Record dialog has a web session open).
        "rec": remote_recorder.public_state(),
    }


# ---------------------------------------------------------------------------
# HTTP server (static client)
# ---------------------------------------------------------------------------

class _Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=_WEB_DIR, **kwargs)

    def log_message(self, *args):  # silence default stderr logging
        pass

    def end_headers(self):
        # Make browsers revalidate the client files on every load. Without
        # this, a browser could keep running a stale cached app.js after an
        # update (new index.html, old drawing code), so new settings such as
        # box thickness silently did nothing. Unchanged files still come back
        # as a cheap 304.
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _send_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _origin_ok(self) -> bool:
        """The recorder endpoints are unauthenticated: only pages served by this server may call them."""
        allowed, why = origin_policy.check(self.headers.get("Origin"), self.headers.get("Host"),
                                           own=_own_names(), extra=origin_policy.extra_allowed_hosts())
        if not allowed:
            log_throttled(logger, f"rec-origin:{self.headers.get('Origin')}", logging.WARNING,
                          "[WebESP] refused a recorder request from %s: %s", self.client_address[0], why,
                          interval_s=60.0)
            self._send_json(403, {"ok": False, "reason": "origin_not_allowed"})
        return allowed

    def do_POST(self):
        """Only the Mouse Profile recorder posts here (``core/remote_recorder.py``); nothing else is writable."""
        path = urlparse(self.path).path
        if not path.startswith("/api/rec/"):
            self._send_json(404, {"ok": False, "reason": "not_found"})
            return
        if not self._origin_ok():
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > remote_recorder.MAX_BODY_BYTES:
            self._send_json(413, {"ok": False, "reason": "too_large"})
            return
        body = self.rfile.read(length) if length else b""
        try:
            status, payload = remote_recorder.handle_http("POST", path, body, self.client_address[0])
        except Exception:
            logger.exception("[WebESP] recorder request failed")
            status, payload = 500, {"ok": False, "reason": "error"}
        self._send_json(status, payload)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path.startswith("/api/rec/"):
            if not self._origin_ok():
                return
            status, payload = remote_recorder.handle_http("GET", path, b"", self.client_address[0])
            self._send_json(status, payload)
            return
        if path == "/ping":
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            return
        if path in ("/", "/index.html"):
            if "ws=" not in (parsed.query or ""):
                port = _actual_ws_port or int(getattr(_config, "web_esp_ws_port", 8765))
                self.send_response(302)
                self.send_header("Location", f"/?ws={port}")
                self.end_headers()
                return
            self.path = "/index.html"
        return super().do_GET()


class _StopServing(Exception):
    """Raised inside serve_forever() to leave its loop when stop() asked (see _HttpServer.service_actions)."""


class _HttpServer(ThreadingHTTPServer):
    def service_actions(self):
        # Runs once per serve_forever() iteration (every poll_interval). BaseServer.shutdown() is deliberately not
        # used to stop this server: it waits for serve_forever() to acknowledge and waits forever if that loop never
        # started (a start() that failed halfway), and skipping it instead left the loop spinning on a closed socket.
        # stop() sets _stop and closes the socket; the loop notices here and ends itself within one poll interval.
        if _stop.is_set():
            raise _StopServing()


def _serve_http(port: int):
    global _http_server, _http_error, _http_in_use
    try:
        _http_server = _HttpServer(("0.0.0.0", port), _Handler)
        _http_ready.set()
        # A short poll interval lets stop() take effect quickly: the loop checks _stop on every iteration.
        _http_server.serve_forever(poll_interval=0.05)
    except _StopServing:
        pass
    except Exception as exc:
        _http_error = str(exc)
        _http_in_use = isinstance(exc, OSError) and getattr(exc, "errno", None) == errno.EADDRINUSE
        if not _stop.is_set():                       # stop() closing the socket under us is not an error
            logger.error("[WebESP] HTTP server stopped: %s", exc)


# ---------------------------------------------------------------------------
# WebSocket server (stdlib RFC 6455)
# ---------------------------------------------------------------------------

def _ws_encode_text(payload: str) -> bytes:
    data = payload.encode("utf-8")
    n = len(data)
    header = bytearray([0x81])  # FIN + text opcode
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header += n.to_bytes(2, "big")
    else:
        header.append(127)
        header += n.to_bytes(8, "big")
    return bytes(header) + data


def _read_request_head(conn: socket.socket, deadline_s: float) -> Optional[str]:
    """Read up to the blank line that ends an HTTP request head, within ``deadline_s`` seconds in total."""
    deadline = time.monotonic() + deadline_s
    request = b""
    while b"\r\n\r\n" not in request:
        left = deadline - time.monotonic()
        if left <= 0:
            return None
        conn.settimeout(max(0.05, left))
        chunk = conn.recv(1024)
        if not chunk:
            return None
        request += chunk
        if len(request) > 8192:
            return None
    return request.decode("latin-1", errors="ignore")


def _ws_handshake(conn: socket.socket, peer: str = "", deadline_s: float = _HANDSHAKE_DEADLINE_S) -> bool:
    """Read the client upgrade request and send 101. Returns success.

    The whole exchange has a hard deadline, and a browser page that was not served by this server (a different
    Origin, or a host name that is not a local one) is answered 403 - see core/origin_policy.py.
    """
    try:
        text = _read_request_head(conn, deadline_s)
    except OSError:                                    # includes socket.timeout: the client was too slow, or went away
        return False
    if text is None:
        return False
    lines = text.split("\r\n")
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            name, _, value = line.partition(":")
            headers.setdefault(name.strip().lower(), value.strip())
    key = headers.get("sec-websocket-key", "")
    if not key:
        return False
    allowed, why = origin_policy.check(headers.get("origin"), headers.get("host"),
                                       own=_own_names(), extra=origin_policy.extra_allowed_hosts())
    if not allowed:
        log_throttled(logger, f"ws-origin:{headers.get('origin')}:{headers.get('host')}", logging.WARNING,
                      "[WebESP] refused a WebSocket connection from %s: %s", peer or "?", why, interval_s=60.0)
        try:
            conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        except Exception:
            pass
        return False
    accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode()).digest()).decode()
    resp = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
    )
    try:
        conn.sendall(resp.encode())
    except Exception:
        return False
    # Deliberately NOT settimeout(None). The broadcast loop sends to every
    # client from a single thread, so a blocking sendall to one stalled
    # client blocks the feed for all of them — and "stalled" is an ordinary
    # state, not a failure: a backgrounded browser tab stops draining its
    # TCP window within seconds. With a timeout the slow client trips
    # _BROADCAST_SEND_TIMEOUT, gets dropped, and everyone else keeps their
    # frame rate.
    conn.settimeout(_BROADCAST_SEND_TIMEOUT)
    return True


_own_names_cache: Optional[tuple] = None


def _own_names() -> tuple:
    global _own_names_cache
    if _own_names_cache is None:
        _own_names_cache = origin_policy.own_names()
    return _own_names_cache


def _admit(conn: socket.socket, ip: str) -> bool:
    """Count a new connection against the limits; False = refuse it (too many pending / too many from one address)."""
    global _pending_handshakes
    with _clients_lock:
        if _pending_handshakes >= _MAX_PENDING_HANDSHAKES or _ip_open.get(ip, 0) >= _MAX_CONN_PER_IP:
            return False
        _ip_open[ip] = _ip_open.get(ip, 0) + 1
        _conn_ip[conn] = ip
        _pending_handshakes += 1
        return True


def _release(conn: socket.socket) -> None:
    with _clients_lock:
        ip = _conn_ip.pop(conn, None)
        if ip is not None:
            left = _ip_open.get(ip, 1) - 1
            if left <= 0:
                _ip_open.pop(ip, None)
            else:
                _ip_open[ip] = left


def _serve_connection(conn: socket.socket, ip: str) -> None:
    """One accepted connection: the handshake (on this thread, with a deadline), then hand it to a sender."""
    global _pending_handshakes
    ok = False
    try:
        ok = _ws_handshake(conn, peer=ip)
    except Exception:
        ok = False
    finally:
        with _clients_lock:
            _pending_handshakes = max(0, _pending_handshakes - 1)
    if ok and not _stop.is_set():
        sender = _ClientSender(conn, _drop_client)
        with _clients_lock:
            _clients[conn] = sender
            total = len(_clients)
        logger.info("[WebESP] client connected (%d total)", total)
        return
    try:
        conn.close()
    except Exception:
        pass
    _release(conn)


def _accept_loop(port: int):
    global _ws_listener, _actual_ws_port, _ws_error, _pending_handshakes
    for attempt in range(10):
        try:
            if port_in_use(port + attempt):
                # SO_REUSEADDR (below) would let the bind succeed on Windows even with a listener on the port.
                raise OSError(f"port {port + attempt} already has a listener")
            _ws_listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            _ws_listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            _ws_listener.bind(("0.0.0.0", port + attempt))
            _ws_listener.listen(8)
            _ws_listener.settimeout(0.5)
            _actual_ws_port = port + attempt
            if attempt:
                logger.warning("[WebESP] WS port %d in use, using %d instead", port, _actual_ws_port)
            _ws_ready.set()
            break
        except Exception as exc:
            try:
                _ws_listener.close()
            except Exception:
                pass
            _ws_listener = None
            if attempt == 9:
                _ws_error = str(exc)
                logger.error("[WebESP] WS listener failed after 10 attempts: %s", exc)
                return
    while not _stop.is_set():
        listener = _ws_listener
        if listener is None:
            break
        try:
            conn, _addr = listener.accept()
        except socket.timeout:
            continue
        except OSError:
            break
        except (AttributeError, TypeError):
            # _ws_listener was concurrently set to None by stop() mid-iteration.
            break
        try:
            # Every broadcast frame is a small, latency-sensitive write —
            # Nagle's algorithm (on by default) can hold each one back up to
            # ~40ms waiting to coalesce with more data or an ACK. That's
            # invisible to the client's own draw-loop FPS counter but reads
            # as overlay lag, so disable it for this connection.
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass
        ip = str(_addr[0]) if _addr else ""
        if not _admit(conn, ip):
            log_throttled(logger, f"ws-limit:{ip}", logging.WARNING,
                          "[WebESP] too many connections from %s; refusing another", ip or "?", interval_s=30.0)
            try:
                conn.close()
            except Exception:
                pass
            continue
        try:
            threading.Thread(target=_serve_connection, args=(conn, ip), name="webesp-handshake", daemon=True).start()
        except Exception:
            with _clients_lock:
                _pending_handshakes = max(0, _pending_handshakes - 1)
            try:
                conn.close()
            except Exception:
                pass
            _release(conn)


# ---------------------------------------------------------------------------
# Broadcast: event-driven, drift-free, one latest-only sender per client
# ---------------------------------------------------------------------------

WEB_ESP_FPS_MIN = 15
WEB_ESP_FPS_MAX = 240
WEB_ESP_FPS_DEFAULT = 60
# Max rate of "nothing new" updates (HUD text, FPS counters, FOV state): fast enough that the HUD
# never feels stale, slow enough to cost nothing.
_HEARTBEAT_S = 0.1
# How often the loop looks for a new detection while idle. Needs 1 ms timer resolution on Windows.
_POLL_S = 0.002


def clamp_web_esp_fps(value) -> int:
    """web_esp_fps bounded to [WEB_ESP_FPS_MIN, WEB_ESP_FPS_MAX]; junk -> the default."""
    try:
        return max(WEB_ESP_FPS_MIN, min(WEB_ESP_FPS_MAX, int(value)))
    except (TypeError, ValueError, OverflowError):
        return WEB_ESP_FPS_DEFAULT


def _timer_resolution(enable: bool) -> None:
    """Ask Windows for 1 ms timer resolution while the broadcaster runs.

    Without it ``Event.wait(0.0167)`` rounds up to the 15.6 ms scheduler tick, so a nominal 60 Hz
    feed can become ~32 Hz with jitter -- a big part of why the overlay looked delayed.  ai_loop
    only enables 1 ms when capture/detect intervals are below 15 ms, so this cannot rely on it.
    Calls are reference counted by Windows: every Begin must be matched by an End.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        winmm = ctypes.windll.winmm
        (winmm.timeBeginPeriod if enable else winmm.timeEndPeriod)(1)
    except Exception:
        pass


class _ClientSender:
    """One WebSocket client's outbound path: a latest-only slot and its own thread.

    The broadcaster used to ``sendall`` to every client in turn, so one slow Wi-Fi phone delayed
    everybody and its TCP backlog became ever-growing lag for itself.  Now the broadcaster only
    ``offer()``s a frame -- replacing any frame that has not been sent yet -- and this thread does
    the blocking send, so a slow client skips stale frames instead of queueing them.
    """

    def __init__(self, conn: socket.socket, on_dead) -> None:
        self.conn = conn
        self._on_dead = on_dead
        self._cv = threading.Condition()
        self._pending: Optional[bytes] = None
        self._alive = True
        self.dropped = 0          # frames replaced before they could be sent
        self._thread = threading.Thread(target=self._run, name="webesp-send", daemon=True)
        self._thread.start()

    def offer(self, frame: bytes) -> None:
        with self._cv:
            if self._pending is not None:
                self.dropped += 1
            self._pending = frame
            self._cv.notify()

    def close(self) -> None:
        with self._cv:
            self._alive = False
            self._cv.notify()

    def _run(self) -> None:
        while True:
            with self._cv:
                while self._alive and self._pending is None:
                    self._cv.wait()
                if not self._alive:
                    return
                frame, self._pending = self._pending, None
            try:
                self.conn.sendall(frame)
            except socket.timeout:
                logger.info("[WebESP] dropping client that stalled for >%.0fs", _BROADCAST_SEND_TIMEOUT)
                break
            except Exception:
                break
        self._alive = False
        self._on_dead(self.conn)


def _drop_client(conn: socket.socket) -> None:
    with _clients_lock:
        sender = _clients.pop(conn, None)
    if sender is not None:
        sender.close()
    try:
        conn.close()
    except Exception:
        pass
    _release(conn)


def _broadcast_due(now: float, last_sent: float, seq, last_seq, min_interval: float) -> bool:
    """Should a snapshot go out now?

    With a ``detection_seq`` (bumped by ai_loop for every inference result) frames go out as soon as
    there is new data, at most every ``min_interval``, plus a slow heartbeat so HUD-only changes
    still flow.  A config without it falls back to the old fixed tick.
    """
    if seq is None:
        return now - last_sent >= min_interval
    if seq != last_seq and now - last_sent >= min_interval:
        return True
    return now - last_sent >= _HEARTBEAT_S


def _update_fps_counters() -> None:
    """Capture / inference FPS shown in the HUD (~1 Hz, mirrors StatusPanel logic)."""
    global _capture_fps, _inference_fps, _prev_capture_count, _prev_inference_count, _fps_last_t
    now_t = time.monotonic()
    if _fps_last_t == 0.0:
        _fps_last_t = now_t
        _prev_capture_count = int(getattr(_config, "screenshot_frame_count", 0))
        _prev_inference_count = int(getattr(_config, "detection_frame_count", 0))
    elif now_t - _fps_last_t >= 1.0:
        cap_c = int(getattr(_config, "screenshot_frame_count", 0))
        inf_c = int(getattr(_config, "detection_frame_count", 0))
        dt = now_t - _fps_last_t
        _capture_fps = max(0.0, (cap_c - _prev_capture_count) / dt)
        _inference_fps = max(0.0, (inf_c - _prev_inference_count) / dt)
        _prev_capture_count = cap_c
        _prev_inference_count = inf_c
        _fps_last_t = now_t


def _finite_only(obj):
    """Copy of a JSON-able structure with every non-finite float replaced by None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite_only(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite_only(v) for v in obj]
    return obj


def _encode_snapshot(snapshot: dict) -> str:
    """JSON text of a snapshot that a browser's JSON.parse always accepts. ``json.dumps`` writes a bare NaN /
    Infinity for a non-finite float, which is not JSON: the page dropped the whole frame and looked frozen.
    The strict dump is the fast path; only a snapshot that actually holds one is copied with those set to null."""
    try:
        return json.dumps(snapshot, separators=(",", ":"), allow_nan=False)
    except ValueError:
        return json.dumps(_finite_only(snapshot), separators=(",", ":"), allow_nan=False)


def _broadcast_loop():
    _timer_resolution(True)
    try:
        last_seq = object()          # never equal to a real seq: the first tick always sends
        last_sent = 0.0
        while not _stop.is_set():
            # Re-read every tick rather than once at thread start: web_esp_fps is a live setting,
            # and caching it here meant changing it did nothing until the server was restarted.
            min_interval = 1.0 / clamp_web_esp_fps(getattr(_config, "web_esp_fps", WEB_ESP_FPS_DEFAULT))
            now = time.perf_counter()
            seq = getattr(_config, "detection_seq", None)
            if _broadcast_due(now, last_sent, seq, last_seq, min_interval):
                with _clients_lock:
                    senders = list(_clients.values())
                if senders:
                    try:
                        _t_build = time.perf_counter()
                        frame = _ws_encode_text(_encode_snapshot(_build_snapshot()))
                        if _vd.master_on(_config):
                            _vd.monitor_for("web").tick(time.perf_counter() - _t_build, now, float(seq or 0))
                    except Exception:
                        # Was silent: the page just stopped updating with nothing in the log.
                        from .logging_config import log_throttled
                        log_throttled(logger, "esp.snapshot", logging.WARNING,
                                      "[WebESP] Could not build/encode a snapshot; this frame is skipped",
                                      exc_info=True)
                        frame = None
                    if frame is not None:
                        for sender in senders:
                            sender.offer(frame)
                last_seq, last_sent = seq, now

            _update_fps_counters()

            # Sleep only until something can happen: the earliest next allowed send when fresh
            # data is already waiting, else a short poll for the next detection.
            wait = (last_sent + min_interval) - time.perf_counter()
            fresh = seq is not None and getattr(_config, "detection_seq", None) != last_seq
            _stop.wait(max(0.0, wait) if fresh else max(0.0, min(_POLL_S, wait)))
    finally:
        _timer_resolution(False)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@_serialized
def start(config) -> bool:
    """Start the Web ESP server (idempotent). Returns True only when both listeners really opened.

    On failure (a port is taken, or the sockets did not open within a couple of seconds) nothing is left running,
    False is returned and :func:`last_error` holds a sentence the GUI can show.
    """
    global _config, _actual_ws_port, _http_thread, _ws_accept_thread, _broadcast_thread
    global _last_error, _http_error, _http_in_use, _ws_error
    if is_running():
        return True
    if _http_thread is not None or _ws_accept_thread is not None or _broadcast_thread is not None:
        # is_running() only reflects the HTTP thread — if a previous start()
        # bound the HTTP port successfully but it later died (or the HTTP bind
        # itself failed) while the WS-accept/broadcast threads and the bound WS
        # listener socket kept running, they'd otherwise leak: a retried
        # start() would spawn a brand new thread set on top of the orphans.
        stop()
    _last_error = _http_error = _ws_error = ""
    _http_in_use = False
    _config = config
    _stop.clear()
    _http_ready.clear()
    _ws_ready.clear()

    http_port = int(getattr(config, "web_esp_http_port", 8080))
    ws_port = int(getattr(config, "web_esp_ws_port", 8765))

    if port_in_use(http_port):
        # A bind would fail on POSIX; on Windows (SO_REUSEADDR) it could succeed and share the port.
        _last_error = describe_port_conflict(http_port, "Web ESP")
        logger.error("[WebESP] could not start: %s", _last_error)
        return False

    _http_thread = threading.Thread(target=_serve_http, args=(http_port,), name="webesp-http", daemon=True)
    _http_thread.start()
    _ws_accept_thread = threading.Thread(target=_accept_loop, args=(ws_port,), name="webesp-ws", daemon=True)
    _ws_accept_thread.start()
    _broadcast_thread = threading.Thread(target=_broadcast_loop, name="webesp-cast", daemon=True)
    _broadcast_thread.start()

    # Wait for both sockets: the threads report in as soon as they are listening (a few milliseconds), or die.
    deadline = time.monotonic() + _START_TIMEOUT_S
    while time.monotonic() < deadline:
        if _http_ready.is_set() and _ws_ready.is_set():
            break
        if not _http_thread.is_alive() or not _ws_accept_thread.is_alive():
            break
        time.sleep(0.01)
    if not (_http_ready.is_set() and _ws_ready.is_set()):
        if not _http_ready.is_set():
            if _http_in_use:
                _last_error = describe_port_conflict(http_port, "Web ESP")
            else:
                _last_error = f"Web ESP could not open HTTP port {http_port} ({_http_error or 'no answer in time'})."
        else:
            _last_error = (f"Web ESP found no free WebSocket port from {ws_port} up ({_ws_error or 'no answer in time'}). "
                           f"Choose a different WebSocket port.")
        logger.error("[WebESP] could not start: %s", _last_error)
        stop()
        return False

    logger.info("[WebESP] started — open %s", connect_url())
    return True


@_serialized
def stop():
    """Stop the server and close all client connections."""
    global _http_server, _ws_listener, _actual_ws_port
    global _http_thread, _ws_accept_thread, _broadcast_thread
    global _capture_fps, _inference_fps, _prev_capture_count, _prev_inference_count, _fps_last_t
    _actual_ws_port = 0
    _capture_fps = _inference_fps = 0.0
    _prev_capture_count = _prev_inference_count = 0
    _fps_last_t = 0.0
    _stop.set()
    server = _http_server
    if server is not None:
        try:
            server.server_close()       # frees the port; the serve loop sees _stop on its next tick and ends itself
        except Exception:
            pass
        _http_server = None
    if _ws_listener is not None:
        try:
            _ws_listener.close()
        except Exception:
            pass
        _ws_listener = None
    with _clients_lock:
        for conn, sender in list(_clients.items()):
            sender.close()
            try:
                conn.close()
            except Exception:
                pass
        _clients.clear()
        _ip_open.clear()
        _conn_ip.clear()
    for thread in (_http_thread, _ws_accept_thread, _broadcast_thread):
        if thread is not None:
            thread.join(timeout=2.0)
    _http_thread = _ws_accept_thread = _broadcast_thread = None
    _http_ready.clear()
    _ws_ready.clear()
    logger.info("[WebESP] stopped")
