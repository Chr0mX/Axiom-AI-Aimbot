"""What the in-game overlay draws, and how fresh it is (pure: queues and a clock, no Qt).

``PyQtOverlay`` used to pop ONE item per tick from each of two queues. That had four problems:

* with ``max_queue_size`` > 1 the overlay always showed data N-1 frames old (it never caught up with the producer);
* boxes and confidences travel in two queues, so for one tick it could pair frame N+1's boxes with frame N's
  confidences;
* a non-finite coordinate (``int(nan)`` in ``paintEvent``) raised inside a Qt virtual override, which PyQt6 turns
  into an abort when no ``sys.excepthook`` is installed;
* if the producer stopped (AI loop crashed / stopped) the last boxes stayed on screen forever.

``OverlayFeed`` fixes those in one place and exposes the age of the data to the debug overlay.
"""
from __future__ import annotations

import math
import queue
import time
from typing import List, Optional, Sequence, Tuple

_NOTHING = object()

# A result is held back at most this many polls while its partner (boxes <-> confidences) catches up, then used
# anyway, so a producer whose two lists legitimately differ in length can never freeze the overlay.
MAX_HOLD_POLLS = 2


def drain_latest(q: "queue.Queue"):
    """Remove everything queued and return the NEWEST item, or ``_NOTHING`` when the queue was empty."""
    latest = _NOTHING
    while True:
        try:
            latest = q.get_nowait()
        except queue.Empty:
            return latest


def _finite(*values) -> bool:
    try:
        return all(math.isfinite(float(v)) for v in values)
    except (TypeError, ValueError, OverflowError):
        return False


def sanitize(boxes: Sequence, confidences: Sequence) -> Tuple[List[list], List[float], int]:
    """Drop boxes with a missing/non-finite coordinate (keeping the confidences aligned) and replace a
    non-finite confidence by 0. Returns ``(boxes, confidences, dropped)``."""
    out_b: List[list] = []
    out_c: List[float] = []
    dropped = 0
    for i, box in enumerate(boxes or ()):
        try:
            coords = [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
        except (TypeError, ValueError, IndexError, OverflowError):
            dropped += 1
            continue
        if not _finite(*coords):
            dropped += 1
            continue
        out_b.append(coords)
        if i < len(confidences or ()):
            c = confidences[i]
            out_c.append(float(c) if _finite(c) else 0.0)
    return out_b, out_c, dropped


class OverlayFeed:
    """Latest consistent (boxes, confidences) pair for the overlay, plus bookkeeping for the debug HUD."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self.boxes: List[list] = []
        self.confidences: List[float] = []
        self.updated_at: Optional[float] = None     # clock() of the last published pair
        self.updates = 0                            # pairs published (a data-rate counter for the debug HUD)
        self.dropped_boxes = 0                      # non-finite boxes removed so far
        self.torn_holds = 0                         # times a pair was held back because the halves disagreed
        self.expired = 0                            # times the boxes were dropped because the producer went quiet
        self._pb: Optional[list] = None
        self._pc: Optional[list] = None
        self._hold = 0

    def poll(self, boxes_queue: "queue.Queue", confidences_queue: "queue.Queue") -> bool:
        """Take the newest result of each queue. True when the published pair changed."""
        b = drain_latest(boxes_queue)
        c = drain_latest(confidences_queue)
        if b is not _NOTHING:
            self._pb = list(b) if b is not None else []
        if c is not _NOTHING:
            self._pc = list(c) if c is not None else []
        if self._pb is None and self._pc is None:
            return False                                # nothing new, nothing held back
        if self._pb is None or self._pc is None or len(self._pb) != len(self._pc):
            # One half is missing or the lengths disagree: its partner is probably one put() behind.
            if self._hold < MAX_HOLD_POLLS:
                self._hold += 1
                self.torn_holds += 1
                return False
        self._hold = 0
        boxes, confs, dropped = sanitize(self._pb or [], self._pc or [])
        self.dropped_boxes += dropped
        self.boxes, self.confidences = boxes, confs
        self.updated_at = self._clock()
        self.updates += 1
        self._pb = self._pc = None
        return True

    def age_s(self) -> Optional[float]:
        """Seconds since the last published pair, None before the first."""
        return None if self.updated_at is None else max(0.0, self._clock() - self.updated_at)

    def expire(self, max_age_s: float) -> bool:
        """Clear the pair when nothing new arrived for ``max_age_s`` (the producer stopped). True if it cleared."""
        age = self.age_s()
        if age is None or age <= max_age_s or not self.boxes:
            return False
        self.boxes, self.confidences = [], []
        self.expired += 1
        return True

    def clear(self) -> None:
        self.boxes, self.confidences = [], []
        self._pb = self._pc = None
        self._hold = 0


def stale_after_s(detect_interval) -> float:
    """How long without a new result before the overlay drops its boxes: generous against the configured
    inference interval, never under 1.5 s."""
    try:
        interval = float(detect_interval)
    except (TypeError, ValueError):
        interval = 0.0
    if not math.isfinite(interval) or interval < 0:
        interval = 0.0
    return max(1.5, 5.0 * interval)
