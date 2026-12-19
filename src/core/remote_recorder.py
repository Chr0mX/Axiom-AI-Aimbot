"""Mouse Profile recorder hosted in a browser (two-PC setups).

With MAKCU, UDP, NDI or UVC capture the physical mouse is usually plugged into the *game* PC (through MAKCU), so the
Axiom PC's raw input never sees it, and a full-screen window on the Axiom PC is not where the player is looking. Here the
Web ESP overlay page (already open on the game PC) draws the target map and captures the mouse with the browser's Pointer
Lock API (unadjusted movement = raw counts, no acceleration), then posts the events back. Axiom stays the owner of the
session: it runs the same ``RecorderSession`` (virtual cursor, target loop, hit test, timer) and sends the browser the
state to draw. The browser only draws, captures and timestamps.

Everything here is pure Python (no Qt, no sockets): ``esp_server`` calls ``handle_http()`` from its HTTP handler.

Time base: the browser stamps every event with ``event.timeStamp`` relative to the moment it joined (microseconds) and
sends its own "now" with every batch, so the session clock is the *browser's* clock and a slow network can delay the
picture but never the timestamps. The data path is never smoothed or resampled.

Trust: the endpoints only work while Axiom's own Record dialog has a session open; the first page to join wins and gets a
random key that every later request must carry; at most one session exists at a time; all numbers are range-checked.
Nothing here writes configuration or files: the finished recording goes to the user's Save/Discard dialog.
"""
from __future__ import annotations

import json
import math
import secrets
import statistics
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .mouse_profile import EVENT_DOWN, EVENT_MOVE, EVENT_UP
from .mouse_recorder import COUNTDOWN_S, FINISHED, RecorderSession
from .mouse_targets import theme_for

CAPTURE_MODE = "browser_pointer_lock"

MAX_BODY_BYTES = 512 * 1024
MAX_EVENTS_PER_POST = 6000
MIN_CANVAS = (480, 320)
MAX_CANVAS = (8192, 4608)
MAX_CLOCK_JUMP_US = 10_000_000       # one batch may not move the session clock further than this
WAIT_TIMEOUT_S = 600.0               # Axiom's dialog gives up if no page joins
SILENCE_S = 2.5                      # no batch for this long while active = the page is gone
STOP_REASONS = {"esc": "esc", "abort": "abort", "focus_lost": "focus_lost"}   # reasons a page may report

WAITING, ACTIVE, DONE, CANCELLED = "waiting", "active", "finished", "cancelled"

_EVENT_TYPES = (EVENT_MOVE, EVENT_DOWN, EVENT_UP)


def default_destination(config) -> str:
    """``"web"`` when the mouse is probably on another PC (MAKCU move method, UDP / NDI / UVC capture), else ``"local"``."""
    if str(getattr(config, "mouse_move_method", "")) == "makcu":
        return "web"
    if str(getattr(config, "screenshot_method", "")) in ("udp", "ndi", "uvc"):
        return "web"
    return "local"


def resolve_input(config, makcu_ready: bool) -> str:
    """``"makcu"`` or ``"browser"``: where the mouse movement comes from on the web overlay path.

    ``auto`` picks the MAKCU estimate when a V4 MAKCU is connected (the browser only sees a mouse plugged into its own PC,
    which is the case that did not work for MAKCU setups), else the browser.
    """
    choice = str(getattr(config, "mouse_profile_input", "auto"))
    if choice == "makcu":
        return "makcu"
    if choice == "browser":
        return "browser"
    return "makcu" if makcu_ready else "browser"


def resolve_destination(config) -> str:
    choice = str(getattr(config, "mouse_profile_target", "auto"))
    return choice if choice in ("local", "web") else default_destination(config)


def _int(v: Any, lo: int, hi: int) -> Optional[int]:
    """``v`` as an int inside ``[lo, hi]``, or None (bools, NaN, inf, strings and out-of-range values are all rejected)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if isinstance(v, float):
        if not math.isfinite(v):
            return None
        v = int(round(v))
    return v if lo <= v <= hi else None


def _theme_payload(key: str) -> dict:
    th = theme_for(key)
    return {"key": th.key, "name": th.name, "background": th.background, "grid": th.grid, "grid_step": th.grid_step,
            "fill": th.target_fill, "ring": th.target_ring, "alt": th.target_alt, "radius": th.radius,
            "hud_clear": th.hud_clear}


class RemoteRecorder:
    """One browser-hosted recording. Thread-safe: HTTP handler threads post, the Qt thread polls."""

    capture_mode = CAPTURE_MODE

    def __init__(self, *, theme: str, duration_s: float, px_per_count: float, countdown_s: float = COUNTDOWN_S,
                 wait_timeout_s: float = WAIT_TIMEOUT_S, silence_s: float = SILENCE_S,
                 mono: Callable[[], float] = time.monotonic, input_source: str = "browser",
                 motion_factory: Optional[Callable[[Callable[[], int]], Any]] = None,
                 perf: Callable[[], int] = time.perf_counter_ns) -> None:
        self.theme_key = theme_for(theme).key
        self.duration_s = float(duration_s)
        self.px_per_count = float(px_per_count)
        self.countdown_s = float(countdown_s)
        self.wait_timeout_s = float(wait_timeout_s)
        self.silence_s = float(silence_s)
        self._mono = mono
        self.input_source = "makcu" if input_source == "makcu" and motion_factory is not None else "browser"
        self._motion_factory = motion_factory
        self._motion = None                 # the MAKCU movement source while a makcu-input session runs
        self._motion_stats: dict = {}
        self._perf = perf
        self._base_ns = 0
        self._lock = threading.RLock()
        self.state = WAITING
        self.session: Optional[RecorderSession] = None
        self.client_ip = ""
        self._key = ""
        self._created = mono()
        self._last_post = 0.0
        self._now_us = 0                # the session clock (the browser's, microseconds since it joined)
        self._last_event_us = 0
        self._rtts: List[float] = []
        self._bad = 0
        self._client: Dict[str, Any] = {}
        self.error = ""

    # -- clock --------------------------------------------------------------------------------------------------

    def _clock_ns(self) -> int:
        if self.input_source == "makcu":      # Axiom's own clock: the movement is read on this PC
            return self._perf() - self._base_ns
        return self._now_us * 1000

    # -- join / events ------------------------------------------------------------------------------------------

    def join(self, ip: str, body: dict) -> dict:
        w = _int(body.get("w"), MIN_CANVAS[0], MAX_CANVAS[0])
        h = _int(body.get("h"), MIN_CANVAS[1], MAX_CANVAS[1])
        if w is None or h is None:
            return {"ok": False, "reason": "bad_canvas"}
        dpr = body.get("dpr", 1.0)
        dpr = float(dpr) if isinstance(dpr, (int, float)) and not isinstance(dpr, bool) and math.isfinite(dpr) else 1.0
        dpr = min(max(dpr, 0.25), 8.0)
        with self._lock:
            if self.state != WAITING:
                return {"ok": False, "reason": "busy" if self.state == ACTIVE else self.state}
            makcu = self.input_source == "makcu"
            self._base_ns = self._perf()
            try:
                self.session = RecorderSession(
                    theme=self.theme_key, duration_s=self.duration_s, px_per_count=self.px_per_count, width=w, height=h,
                    countdown_s=self.countdown_s, capture_mode="makcu_getpos" if makcu else CAPTURE_MODE,
                    clock=self._clock_ns, dpr=dpr, monitor=f"browser {w}x{h}", exact_start=True)
            except ValueError:
                return {"ok": False, "reason": "canvas_too_small"}
            self._now_us = 0
            self._last_event_us = 0
            if makcu:
                src = self._motion_factory(self._clock_ns)   # events must be stamped on the session's own clock
                if not src.start(self.session.buffer):
                    detail = str(getattr(src, "error", "") or "")
                    self.session = None
                    self.error = detail or "The MAKCU could not be read."
                    return {"ok": False, "reason": "input_failed", "detail": detail}
                self._motion = src
                self.error = ""
            self.session.start()
            self.state = ACTIVE
            self.client_ip = str(ip)
            self._key = secrets.token_hex(8)
            self._last_post = self._mono()
            self._client = {"dpr": dpr, "raw_update": bool(body.get("raw")), "unadjusted": bool(body.get("unadjusted")),
                            "canvas": [w, h]}
            return {"ok": True, "k": self._key, "theme": _theme_payload(self.theme_key), "w": w, "h": h,
                    "duration_s": self.duration_s, "countdown_s": self.countdown_s, "px_per_count": self.px_per_count,
                    "input": self.input_source}

    def post(self, ip: str, body: dict) -> dict:
        with self._lock:
            if self.state != ACTIVE or self.session is None:
                return {"ok": False, "reason": self.state}
            key = body.get("k")
            if not isinstance(key, str) or not secrets.compare_digest(key, self._key) or str(ip) != self.client_ip:
                return {"ok": False, "reason": "forbidden"}
            sess = self.session
            now_us = _int(body.get("now"), 0, 10 ** 12)
            if now_us is None:
                return {"ok": False, "reason": "bad_clock"}
            if self.input_source == "makcu":
                self._now_us = self._clock_ns() // 1000      # the movement is read here; the page only draws
            else:
                now_us = min(max(now_us, self._now_us), self._now_us + MAX_CLOCK_JUMP_US)
                self._append_events(sess, body.get("ev"), now_us)
                self._now_us = max(now_us, self._last_event_us)
            rtt = body.get("rtt")
            if isinstance(rtt, (int, float)) and not isinstance(rtt, bool) and math.isfinite(rtt) and 0 <= rtt < 10_000:
                self._rtts.append(float(rtt))
                del self._rtts[:-600]
            self._last_post = self._mono()
            self._advance()
            return self._snapshot()

    def _append_events(self, sess: RecorderSession, events: Any, now_us: int) -> None:
        if not isinstance(events, list):
            return
        buf = sess.buffer
        last = self._last_event_us
        for ev in events[:MAX_EVENTS_PER_POST]:
            if not isinstance(ev, (list, tuple)) or len(ev) != 5:
                self._bad += 1
                continue
            t = _int(ev[0], -10 ** 9, 10 ** 12)
            dx, dy = _int(ev[1], -32767, 32767), _int(ev[2], -32767, 32767)
            btn, et = _int(ev[3], 0, 31), _int(ev[4], 0, 2)
            if None in (t, dx, dy, btn, et) or et not in _EVENT_TYPES:
                self._bad += 1
                continue
            t = min(max(t, last, 0), now_us)          # never earlier than the previous event, never in the future
            last = t
            buf.append(t * 1000, dx, dy, btn, et)
        self._last_event_us = last

    def _advance(self) -> None:
        sess = self.session
        if sess is None:
            return
        st = sess.tick()
        if st == FINISHED:
            self._finish()

    def _release_input(self) -> None:
        src, self._motion = self._motion, None
        if src is not None:
            try:
                src.stop()
            finally:
                try:
                    self._motion_stats = dict(src.stats())
                except Exception:
                    self._motion_stats = {}
                if getattr(src, "error", ""):
                    self.error = str(src.error)

    def _finish(self) -> None:
        sess = self.session
        self._release_input()
        self.state = DONE
        if sess is not None:
            sess.extra_meta["remote"] = self._remote_meta()

    def _remote_meta(self) -> dict:
        meta = {"rtt_ms_median": round(statistics.median(self._rtts), 2) if self._rtts else None,
                "bad_events": int(self._bad), "input": self.input_source, **self._client}
        if self._motion_stats:
            meta["makcu"] = self._motion_stats
        return meta

    # -- control ------------------------------------------------------------------------------------------------

    def stop(self, ip: str, key: str, reason: str) -> dict:
        with self._lock:
            if self.state != ACTIVE or self.session is None:
                return {"ok": False, "reason": self.state}
            if not isinstance(key, str) or not secrets.compare_digest(key, self._key) or str(ip) != self.client_ip:
                return {"ok": False, "reason": "forbidden"}
            self.session.stop(STOP_REASONS.get(str(reason), "abort"))
            self._finish()
            return self._snapshot()

    def cancel(self) -> None:
        """Axiom's side (Cancel / Stop in the dialog, or the dialog closing)."""
        with self._lock:
            if self.state == ACTIVE and self.session is not None:
                self.session.stop("abort")
                self._finish()
            elif self.state == WAITING:
                self.state = CANCELLED

    def poll(self) -> str:
        """Called by Axiom's dialog timer: handles timeouts and a page that went silent. Returns the state."""
        with self._lock:
            now = self._mono()
            if self.state == WAITING and now - self._created > self.wait_timeout_s:
                self.state = CANCELLED
                self.error = "timeout"
            elif self.state == ACTIVE and self.session is not None:
                if now - self._last_post > self.silence_s:
                    self.session.stop("disconnected")
                    self._finish()
                elif self._motion is not None:
                    if not self._motion.alive():                 # the MAKCU stopped answering
                        self.session.stop("input_lost")
                        self._finish()
                    else:
                        self._now_us = self._clock_ns() // 1000
                        self._advance()
            return self.state

    # -- views --------------------------------------------------------------------------------------------------

    def _snapshot(self) -> dict:
        s = self.session
        if s is None:
            return {"ok": True, "st": self.state}
        field = s.field
        return {
            "ok": True, "st": self.state, "ph": s.state, "rem": round(s.remaining_s, 2), "hits": s.hits,
            "clicks": s.clicks, "hz": round(s.live_hz), "reason": s.reason if s.state == FINISHED else "",
            "cur": [round(s.cursor[0], 2), round(s.cursor[1], 2)], "ts": self._now_us,
            "tg": [[t.id, round(t.x, 1), round(t.y, 1), t.radius, round(t.vx, 1), round(t.vy, 1)] for t in field.targets],
        }

    def public_state(self) -> Optional[dict]:
        """What the WebSocket snapshot announces to every overlay page (no key, no address)."""
        with self._lock:
            if self.state in (WAITING, ACTIVE):
                return {"state": self.state, "theme": _theme_payload(self.theme_key), "duration_s": self.duration_s,
                        "input": self.input_source}
            return None

    def status(self) -> dict:
        """For Axiom's own dialog."""
        with self._lock:
            s = self.session
            out = {"state": self.state, "client_ip": self.client_ip, "phase": s.state if s else "", "remaining_s": 0.0,
                   "hits": 0, "clicks": 0, "hz": 0, "reason": "", "error": self.error}
            if s is not None:
                out.update(remaining_s=round(s.remaining_s, 2), hits=s.hits, clicks=s.clicks, hz=round(s.live_hz),
                           reason=s.reason if s.state == FINISHED else "")
            return out

    def result_session(self) -> Optional[RecorderSession]:
        with self._lock:
            return self.session if self.state == DONE else None


# ---------------------------------------------------------------------------------------------------------------------
# Registry + HTTP entry point (called by esp_server)
# ---------------------------------------------------------------------------------------------------------------------

_current: Optional[RemoteRecorder] = None
_reg_lock = threading.Lock()


def register(rec: RemoteRecorder) -> bool:
    """Make ``rec`` the one live session. False if another is still waiting or running."""
    global _current
    with _reg_lock:
        if _current is not None and _current.state in (WAITING, ACTIVE):
            return False
        _current = rec
        return True


def unregister(rec: RemoteRecorder) -> None:
    global _current
    with _reg_lock:
        if _current is rec:
            _current = None


def current() -> Optional[RemoteRecorder]:
    return _current


def public_state() -> Optional[dict]:
    rec = _current
    return rec.public_state() if rec is not None else None


def handle_http(method: str, path: str, body: bytes, client_ip: str) -> Tuple[int, dict]:
    """Route one request. Always returns ``(http_status, json_payload)``; refusals are 200 with ``ok: false``."""
    rec = _current
    if method == "GET" and path == "/api/rec/state":
        return 200, {"ok": True, "rec": rec.public_state() if rec else None}
    if method != "POST":
        return 405, {"ok": False, "reason": "method"}
    if len(body) > MAX_BODY_BYTES:
        return 413, {"ok": False, "reason": "too_large"}
    try:
        data = json.loads(body.decode("utf-8")) if body else {}
    except (ValueError, UnicodeDecodeError):
        return 400, {"ok": False, "reason": "bad_json"}
    if not isinstance(data, dict):
        return 400, {"ok": False, "reason": "bad_json"}
    if rec is None:
        return 200, {"ok": False, "reason": "no_session"}
    if path == "/api/rec/join":
        return 200, rec.join(client_ip, data)
    if path == "/api/rec/events":
        return 200, rec.post(client_ip, data)
    if path == "/api/rec/stop":
        return 200, rec.stop(client_ip, data.get("k", ""), data.get("reason", "abort"))
    return 404, {"ok": False, "reason": "not_found"}
