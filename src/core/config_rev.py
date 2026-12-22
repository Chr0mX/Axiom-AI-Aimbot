"""A revision number for "has any saved setting changed?", for clients that poll.

The web client used to re-read the visible tab's settings every three seconds whether or not anything had
changed, and a change made in the desktop app took up to three seconds to show. ``/api/status`` now carries
``config_rev``: a counter that goes up whenever the persisted settings (the text ``save_config`` would write)
differ from the last look. The client re-reads the visible tab as soon as the number moves, and only as a slow
safety net otherwise.

The settings are fingerprinted at most twice a second however many clients poll, so the cost is the same for one
viewer or ten. Pure Python; the clock and the fingerprint are injectable.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Optional


class RevisionTracker:
    def __init__(self, fingerprint_fn: Optional[Callable[[object], str]] = None, min_interval_s: float = 0.5,
                 clock: Callable[[], float] = time.monotonic):
        if fingerprint_fn is None:
            from .autosave import fingerprint as fingerprint_fn
        self._fingerprint = fingerprint_fn
        self._min_interval = min_interval_s
        self._clock = clock
        self._lock = threading.Lock()
        self._last_fp: Optional[str] = None
        self._last_look = float("-inf")
        self.rev = 1

    def current(self, config) -> int:
        """The revision now (re-fingerprinting only if the last look was more than ``min_interval_s`` ago)."""
        with self._lock:
            now = self._clock()
            if now - self._last_look < self._min_interval:
                return self.rev
            self._last_look = now
            try:
                fp = self._fingerprint(config)
            except Exception:                        # noqa: BLE001 - a value mutated mid-read: keep the old revision
                return self.rev
            if self._last_fp is not None and fp != self._last_fp:
                self.rev += 1
            self._last_fp = fp
            return self.rev
