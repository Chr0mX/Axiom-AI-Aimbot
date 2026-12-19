"""MAKCU V4 movement source for the Mouse Profile recorder (estimated from ``km.getpos()``).

MAKCU V4 has no movement stream (only buttons). ``km.getpos()`` answers with the firmware's estimate of the pointer
position, "from every mouse report the PC accepted, clamped to the screen". Polling it back to back (a measured ~1.5 kHz
with a 0.65 ms round trip on a real V4) and differencing the answers gives the movement. It is an **estimate**:

* timestamps are the times the answers arrived, not the times of the mouse's own reports (up to one poll interval late);
* whether the position is raw counts or includes pointer scaling is not documented (``tools/makcu_getpos_probe.py``);
* the position is clamped to a virtual screen, so ``km.screen`` is enlarged to 32767 x 32767 for the run and the pointer is
  re-centred (``km.screen`` again) before it nears an edge; the movement lost in that one poll is counted in the stats;
* the recording says so (``capture_mode = "makcu_getpos"``).

Axiom's own MAKCU link has a stream reader that treats ``km.`` + a byte as a button frame, so a ``km.getpos(...)`` reply
would look like a button press to it. ``ExclusiveSerialLink`` therefore pauses that reader for the whole capture (the same
mechanism ``_query_info()`` uses), parses the wire itself with ``MixedParser`` (binary MAK_API frames + ASCII replies) and
hands the binary button frames it saw back to the reader afterwards, so a button held across the capture is still right.

Pure Python: the serial port is behind a tiny ``link`` interface (``open/write/read/close``), so everything is tested
against a fake device.
"""
from __future__ import annotations

import collections
import re
import statistics
import threading
import time
from typing import Callable, List, Optional, Tuple

from .mouse_profile import EVENT_DOWN, EVENT_MOVE, EVENT_UP

CAPTURE_MODE = "makcu_getpos"

SYNC = b"\xde\xad"
BTN_CMD = 0x53                 # button-change frame: [01 sub-type][button bit][state]
MAX_FRAME_LEN = 128            # the largest real frame is 105 bytes; anything bigger is a coincidental sync
VIRTUAL_SCREEN = 32767
RECENTRE_MARGIN = 12000        # re-centre when the estimate is this close to a 32767 edge (centre is 16383)
HANDBACK_MAX = 4096

_POS = re.compile(rb"km\.getpos\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")
_SCREEN = re.compile(rb"km\.screen\(\s*(\d+)\s*,\s*(\d+)\s*\)")


class MixedParser:
    """Incremental parser for the V4 wire while it carries both binary frames and ASCII replies.

    ``feed(bytes)`` returns a list of events: ``("pos", x, y)``, ``("screen", w, h)`` and
    ``("btn", bit, state, raw_frame_bytes)``. Anything else (echoes, prompts, other frames, noise) is dropped.
    Chunk boundaries never matter: feeding byte by byte gives the same events as feeding everything at once.
    """

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> list:
        self._buf.extend(data)
        out: list = []
        buf = self._buf
        while True:
            sync = buf.find(SYNC)
            km = buf.find(b"km.")
            if sync == -1 and km == -1:
                del buf[:max(0, len(buf) - 2)]          # keep a possible half sync / half prefix
                break
            use_sync = sync != -1 and (km == -1 or sync < km)
            if use_sync:
                if sync + 4 > len(buf):
                    del buf[:sync]
                    break
                length = buf[sync + 2] | (buf[sync + 3] << 8)
                if length > MAX_FRAME_LEN:
                    del buf[:sync + 2]
                    continue
                end = sync + 5 + length
                if end > len(buf):
                    del buf[:sync]
                    break
                cmd, payload = buf[sync + 4], bytes(buf[sync + 5:end])
                if cmd == BTN_CMD and length == 3 and payload[0] == 1 and payload[1] <= 7 and payload[2] in (0, 1):
                    out.append(("btn", int(payload[1]), int(payload[2]), bytes(buf[sync:end])))
                del buf[:end]
                continue
            # ASCII: wait for the closing parenthesis (a reply is short), then match getpos / screen
            close = buf.find(b")", km)
            if close == -1:
                if len(buf) - km > 40:                    # not a reply we know: skip this prefix
                    del buf[:km + 3]
                    continue
                del buf[:km]
                break
            text = bytes(buf[km:close + 1])
            m = _POS.fullmatch(text)
            if m:
                out.append(("pos", int(m.group(1)), int(m.group(2))))
            else:
                m = _SCREEN.fullmatch(text)
                if m:
                    out.append(("screen", int(m.group(1)), int(m.group(2))))
            del buf[:close + 1]
        return out


class PosTracker:
    """Turns successive position estimates into movement and says when the pointer needs re-centring."""

    def __init__(self, size: int = VIRTUAL_SCREEN, margin: int = RECENTRE_MARGIN) -> None:
        self.size = int(size)
        self.margin = int(margin)
        self.centre = self.size // 2
        self.x: Optional[int] = None
        self.y: Optional[int] = None

    def rebase(self) -> None:
        """Forget the last position: the next estimate is a new baseline (after a re-centre)."""
        self.x = self.y = None

    def update(self, x: int, y: int) -> Optional[Tuple[int, int]]:
        if self.x is None:
            self.x, self.y = x, y
            return None
        dx, dy = x - self.x, y - self.y
        self.x, self.y = x, y
        return (dx, dy) if (dx or dy) else None

    def needs_recentre(self) -> bool:
        if self.x is None:
            return False
        return abs(self.x - self.centre) > self.margin or abs(self.y - self.centre) > self.margin


def extract_ascii_replies(buf: bytearray) -> list:
    """Pull complete ``km.getpos(x,y)`` / ``km.screen(w,h)`` replies out of ``buf`` (removing exactly those bytes).

    Used by Axiom's own stream reader, which keeps running during a capture: binary button frames stay in the buffer for
    its normal parsing, the ASCII replies go to the capture. Returns ``[("pos", x, y) | ("screen", w, h), ...]``.
    """
    found = []
    for rx, kind in ((_POS, "pos"), (_SCREEN, "screen")):
        for m in rx.finditer(bytes(buf)):
            found.append((m.start(), m.end(), (kind, int(m.group(1)), int(m.group(2)))))
    found.sort(key=lambda t: t[0])
    for start, end, _ in reversed(found):
        del buf[start:end]
    return [ev for _, _, ev in found]


class SharedReaderLink:
    """Capture link that leaves Axiom's stream reader running, so the buttons are read by the *aim code itself*.

    The reader (``MakcuMouse._stream_reader``) keeps maintaining ``_btn_mask`` exactly as for aiming, and hands the ASCII
    ``km.getpos`` / ``km.screen`` replies it finds to ``set_reply_sink``. Nothing is paused, nothing is parsed twice.
    """

    def __init__(self, mouse) -> None:
        self._m = mouse
        self._q: "collections.deque" = collections.deque(maxlen=4096)
        self._open = False
        self.error = ""

    def check(self) -> str:
        reason = ExclusiveSerialLink(self._m).check()
        if reason:
            return reason
        thread = getattr(self._m, "_stream_thread", None)
        if thread is None or not thread.is_alive():
            return "The MAKCU button stream is not running."
        return ""

    def open(self) -> bool:
        reason = self.check()
        if reason:
            self.error = reason
            return False
        self._q.clear()
        self._m.set_reply_sink(self._q.append)
        self._open = True
        return True

    def write(self, data: bytes) -> None:
        m = self._m
        with m._lock:
            m._serial.write(data)

    def read_events(self) -> list:
        out = []
        while True:
            try:
                out.append(self._q.popleft())
            except IndexError:
                return out

    def button_mask(self) -> int:
        return int(self._m._btn_mask)

    def close(self, button_frames: bytes = b"") -> None:
        if self._open:
            self._open = False
            self._m.set_reply_sink(None)


def make_link(mouse):
    """The shared-reader link when the stream reader runs (the normal case), else the exclusive one."""
    shared = SharedReaderLink(mouse)
    return shared if not shared.check() else ExclusiveSerialLink(mouse)


class ExclusiveSerialLink:
    """Borrow Axiom's MAKCU serial port for a capture, without losing a button event or confusing the stream reader.

    ``mouse`` is the live ``win_utils.makcu_mouse.MakcuMouse`` (duck-typed: ``_connected``, ``_mak_api``, ``_serial``,
    ``_lock``, ``_stream_thread``, ``_stream_read_pause``, ``_stream_carry``, ``_stream_carry_lock``).
    """

    def __init__(self, mouse) -> None:
        self._m = mouse
        self._paused = False
        self._open = False
        self.error = ""

    def check(self) -> str:
        """Empty when usable, else the reason."""
        m = self._m
        if not getattr(m, "_connected", False):
            return "The MAKCU is not connected."
        if not getattr(m, "_mak_api", False):
            return "This needs MAKCU V4 firmware (km.getpos)."
        ser = getattr(m, "_serial", None)
        if ser is None or not getattr(ser, "is_open", True):
            return "The MAKCU serial port is not open."
        return ""

    def open(self) -> bool:
        reason = self.check()
        if reason:
            self.error = reason
            return False
        m = self._m
        thread = getattr(m, "_stream_thread", None)
        if thread is not None and thread.is_alive():
            m._stream_read_pause.set()
            time.sleep(0.03)                      # let a read already in flight finish
            self._paused = True
        self._open = True
        return True

    def write(self, data: bytes) -> None:
        m = self._m
        with m._lock:
            m._serial.write(data)

    def read(self) -> bytes:
        m = self._m
        with m._lock:
            n = m._serial.in_waiting
            return m._serial.read(n) if n else b""

    def close(self, button_frames: bytes = b"") -> None:
        """Give the reader the button frames seen meanwhile (so ``_btn_mask`` ends right) and let it run again."""
        if not self._open:
            return
        self._open = False
        m = self._m
        try:
            if button_frames:
                with m._stream_carry_lock:
                    m._stream_carry.extend(button_frames[-HANDBACK_MAX:])
        finally:
            if self._paused:
                m._stream_read_pause.clear()
                self._paused = False


class MakcuMotionSource:
    """Polls ``km.getpos()`` on its own thread and appends movement / button events to an ``EventBuffer``."""

    capture_mode = CAPTURE_MODE

    def __init__(self, link, clock: Callable[[], int] = time.perf_counter_ns, *, screen: int = VIRTUAL_SCREEN,
                 poll_timeout_s: float = 0.05, max_consecutive_failures: int = 300,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.link = link
        self._clock = clock
        self._screen = int(screen)
        self._timeout_ns = int(poll_timeout_s * 1e9)
        self._max_fail = int(max_consecutive_failures)
        self._sleep = sleep
        self.error = ""
        self._buf = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._parser = MixedParser()
        self._tracker = PosTracker(self._screen)
        self._mask = 0
        self._frames = bytearray()
        self._orig_screen: Optional[Tuple[int, int]] = None
        self._rtts: List[int] = []
        self._polls = 0
        self._failures = 0
        self._recentres = 0
        self._t_first = 0
        self._t_last = 0
        self._closed = False

    # -- lifecycle ----------------------------------------------------------------------------------------------

    def start(self, buf) -> bool:
        self._buf = buf
        if not self.link.open():
            self.error = getattr(self.link, "error", "") or "Could not open the MAKCU link."
            return False
        try:
            self.link.write(b"km.screen()\r\n")
            ev = self._wait_for(("screen",), 0.3)
            self._orig_screen = (ev[1], ev[2]) if ev else None
            self.link.write(f"km.screen({self._screen},{self._screen})\r\n".encode("ascii"))
            self._sleep(0.01)
            self.link.write(b"km.getpos()\r\n")
            ev = self._wait_for(("pos",), 0.3)
        except Exception as exc:                  # serial errors: say so instead of recording nothing
            self.error = f"MAKCU link error: {exc}"
            self._release()
            return False
        if ev is None:
            self.error = "The MAKCU did not answer km.getpos()."
            self._release()
            return False
        self._tracker.rebase()
        self._tracker.update(ev[1], ev[2])
        reader = getattr(self.link, "button_mask", None)
        if reader is not None:
            self._mask = int(reader()) & 0x1F          # a button already held is state, not an event
        self._t_first = self._clock()
        self._thread = threading.Thread(target=self._run, name="makcu-getpos", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        self._release()

    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _release(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._orig_screen:
                self.link.write(f"km.screen({self._orig_screen[0]},{self._orig_screen[1]})\r\n".encode("ascii"))
        except Exception:
            pass                                  # best-effort teardown
        self.link.close(bytes(self._frames))

    # -- helpers ------------------------------------------------------------------------------------------------

    def _drain(self) -> list:
        """New events from the link: parsed already (shared reader) or parsed here from raw bytes (exclusive link)."""
        if hasattr(self.link, "read_events"):
            return self.link.read_events()
        data = self.link.read()
        return self._parser.feed(data) if data else []

    def _sync_mask(self, buf, t_ns: int) -> None:
        """Button edges from the aim code's own mask (shared reader): one event per changed button."""
        reader = getattr(self.link, "button_mask", None)
        if reader is None:
            return
        new = int(reader()) & 0x1F
        if new == self._mask:
            return
        for bit in range(5):
            if (new ^ self._mask) & (1 << bit):
                self._button(buf, t_ns, bit, 1 if new & (1 << bit) else 0)

    def _wait_for(self, kinds, timeout_s: float):
        end = self._clock() + int(timeout_s * 1e9)
        while self._clock() < end:
            events = self._drain()
            if events:
                for ev in events:
                    if ev[0] == "btn":
                        self._frames.extend(ev[3])
                        self._mask = (self._mask | (1 << ev[1])) if ev[2] else (self._mask & ~(1 << ev[1]))
                    elif ev[0] in kinds:
                        return ev
            else:
                self._sleep(0.0002)
        return None

    def stats(self) -> dict:
        span = (self._t_last - self._t_first) / 1e9 if self._t_last > self._t_first else 0.0
        return {
            "polls": self._polls, "failed_polls": self._failures, "recentres": self._recentres,
            "poll_hz": round(self._polls / span, 1) if span > 0 else 0.0,
            "round_trip_ms_median": round(statistics.median(self._rtts) / 1e6, 3) if self._rtts else None,
            "estimate": True,
        }

    # -- poll loop ----------------------------------------------------------------------------------------------

    def _run(self) -> None:
        buf, link, tracker = self._buf, self.link, self._tracker
        consecutive = 0
        try:
            while not self._stop.is_set():
                t_send = self._clock()
                link.write(b"km.getpos()\r\n")
                got = None
                while not self._stop.is_set():
                    events = self._drain()
                    if events:
                        t_recv = self._clock()
                        for ev in events:
                            if ev[0] == "btn":
                                self._frames.extend(ev[3])
                                self._button(buf, t_recv, ev[1], ev[2])
                            elif ev[0] == "pos":
                                got = (ev[1], ev[2], t_recv)
                        if got:
                            break
                    elif self._clock() - t_send > self._timeout_ns:
                        break
                    else:
                        self._sleep(0.0002)
                if got is None:
                    if self._stop.is_set():
                        break
                    self._failures += 1
                    consecutive += 1
                    if consecutive >= self._max_fail:
                        self.error = "The MAKCU stopped answering km.getpos()."
                        break
                    continue
                consecutive = 0
                x, y, t = got
                self._sync_mask(buf, t)
                self._polls += 1
                self._t_last = t
                self._rtts.append(t - t_send)
                del self._rtts[:-2000]
                move = tracker.update(x, y)
                if move is not None:
                    buf.append(t, move[0], move[1], self._mask, EVENT_MOVE)
                if tracker.needs_recentre():
                    link.write(f"km.screen({self._screen},{self._screen})\r\n".encode("ascii"))
                    tracker.rebase()
                    self._recentres += 1
        except Exception as exc:
            self.error = f"MAKCU capture stopped: {exc}"

    def _button(self, buf, t_ns: int, bit: int, state: int) -> None:
        old = self._mask
        self._mask = (old | (1 << bit)) if state else (old & ~(1 << bit))
        if self._mask != old:
            buf.append(t_ns, 0, 0, self._mask, EVENT_DOWN if state else EVENT_UP)
