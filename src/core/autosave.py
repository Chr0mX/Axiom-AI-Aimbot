"""Debounced autosave of config.json and state.json.

Settings used to reach disk only when Axiom exited cleanly (plus a few explicit spots). A native crash (ONNX
Runtime, TensorRT, DirectShow, ViGEm), End Task or a power cut lost every change made that session, and the web
client's changes were never written at all until then.

A background thread looks at what ``save_config`` would write every few seconds and saves it when it differs from
what was saved last. Two rules keep it cheap and safe:

* **Settled, not just changed.** A change is saved only when two consecutive looks agree on it, so a slider drag is
  one write after it stopped, and a setting that crashes the app within a few seconds is not written before the
  crash.
* **No change, no write.** The comparison is on the serialized text, so an idle session never touches the disk.

The very first look is the baseline (what was loaded from disk). The shutdown save in ``main.py`` still runs last.
Pure Python: the clock and the save function are injectable for tests.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)

DEFAULT_INTERVAL_S = 3.0
RETRY_AFTER_FAILURE_S = 30.0


def fingerprint(config) -> str:
    """Canonical text of everything ``save_config`` writes (settings + the state.json fields)."""
    from .config import STATE_FIELDS
    state = {name: getattr(config, name, None) for name in STATE_FIELDS}
    return json.dumps([config.to_dict(), state], sort_keys=True, ensure_ascii=False, default=str)


class AutoSaver:
    def __init__(self, config, save: Optional[Callable[..., bool]] = None,
                 fingerprint_fn: Callable[[object], str] = fingerprint, retry_after_s: float = RETRY_AFTER_FAILURE_S):
        if save is None:
            from .config import save_config
            save = save_config
        self._config = config
        self._save = save
        self._fingerprint = fingerprint_fn
        self._retry_after_s = retry_after_s
        self._saved: Optional[str] = None       # what is on disk, as far as we know
        self._pending: Optional[str] = None     # a changed state seen once, waiting for a second matching look
        self._blocked_until = 0.0
        self.saves = 0
        self.failures = 0

    def tick(self, now: Optional[float] = None) -> bool:
        """One look. Returns True when it wrote the files."""
        now = time.monotonic() if now is None else now
        try:
            fp = self._fingerprint(self._config)
        except Exception:                        # noqa: BLE001 - a value mutated mid-read, an unserializable runtime value
            logger.debug("autosave: could not fingerprint the config", exc_info=True)
            return False
        if self._saved is None:                  # the first look: what was loaded is what is on disk
            self._saved = fp
            return False
        if fp == self._saved:
            self._pending = None
            return False
        if fp != self._pending:                  # changed, but wait until it stays that way for one more look
            self._pending = fp
            return False
        if now < self._blocked_until:
            return False
        try:
            ok = bool(self._save(self._config, quiet=True))
        except TypeError:                        # a save function without the quiet option
            ok = bool(self._save(self._config))
        except Exception:                        # noqa: BLE001
            logger.warning("autosave: saving failed", exc_info=True)
            ok = False
        if ok:
            self._saved = fp
            self._pending = None
            self.saves += 1
            return True
        self.failures += 1
        self._blocked_until = now + self._retry_after_s
        return False

    def note_saved(self) -> None:
        """Something else just saved the current state (an explicit save): don't write it again."""
        try:
            self._saved = self._fingerprint(self._config)
            self._pending = None
        except Exception:                        # noqa: BLE001
            pass


class AutoSaveThread(threading.Thread):
    """Runs :meth:`AutoSaver.tick` every ``interval_s`` seconds until :meth:`stop`."""

    def __init__(self, saver: AutoSaver, interval_s: float = DEFAULT_INTERVAL_S):
        super().__init__(name="autosave", daemon=True)
        self._saver = saver
        self._interval = max(0.5, float(interval_s))
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.wait(self._interval):
            try:
                self._saver.tick()
            except Exception:                    # noqa: BLE001 - the loop must survive anything
                logger.warning("autosave tick failed", exc_info=True)

    def stop(self, join_timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout=join_timeout_s)
