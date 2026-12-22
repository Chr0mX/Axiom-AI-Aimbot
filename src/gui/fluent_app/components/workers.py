"""Background threads for the GUI, owned in one place.

Why: pages used to create ``QThread`` workers with the page as their parent and drop their Python reference
when the work was done. A finished thread parented to a page is never freed (the Keys page leaked one every 3 s:
about 100 MB a day), a thread destroyed while still running aborts the process ("QThread: Destroyed while thread
is still running"), and nothing could stop the running ones at exit. Every worker started through here

* has no Qt parent (so it can't pile up as a child of a long-lived page),
* is referenced from one registry until it has finished, then deleted with ``deleteLater``,
* can be interrupted and waited for at exit (:func:`stop_all`).

:func:`run_in_worker` is the shortcut for the common case of "call this blocking function off the GUI thread
and tell me the result": the callbacks run on the GUI thread.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from PyQt6.QtCore import QThread, Qt, pyqtSignal

logger = logging.getLogger(__name__)

_live: "set[QThread]" = set()


def live_count() -> int:
    """How many tracked workers have not finished yet (tests, diagnostics)."""
    return len(_live)


def track(thread: QThread) -> QThread:
    """Own ``thread`` until it finishes, then delete it. Call before ``thread.start()`` (it only connects signals)."""
    _live.add(thread)

    def _finished() -> None:
        # Delivered on the GUI thread. wait() returns at once for a finished thread and closes the tiny window in
        # which the OS thread is still leaving run(): deleting a QThread that is still running aborts the process.
        try:
            thread.wait(2000)
        except RuntimeError:
            pass
        _live.discard(thread)
        try:
            thread.deleteLater()
        except RuntimeError:                   # already deleted
            pass

    thread.finished.connect(_finished, Qt.ConnectionType.QueuedConnection)
    return thread


def stop_all(timeout_ms: int = 1500) -> int:
    """At exit: ask every tracked worker to stop and wait up to ``timeout_ms`` in total.

    Returns how many are still running afterwards. Workers that check ``isInterruptionRequested()`` end early;
    the rest are only waited for (a blocking call can't be cancelled from outside).
    """
    import time
    threads = list(_live)
    for th in threads:
        try:
            th.requestInterruption()
        except RuntimeError:
            pass
    deadline = time.monotonic() + max(0, timeout_ms) / 1000.0
    still = 0
    for th in threads:
        left = max(0, int((deadline - time.monotonic()) * 1000))
        try:
            if th.isRunning() and not th.wait(left):
                still += 1
                logger.warning("[Shutdown] worker %r is still running after %d ms", th.objectName() or th, timeout_ms)
        except RuntimeError:
            pass
    return still


class _FnWorker(QThread):
    done = pyqtSignal(object)
    failed = pyqtSignal(object)

    def __init__(self, fn: Callable[[], Any], name: str):
        super().__init__(None)
        self._fn = fn
        self.setObjectName(name)

    def run(self) -> None:
        try:
            result = self._fn()
        except Exception as exc:               # noqa: BLE001 - a worker always reports, it never dies silently
            logger.warning("[Worker:%s] failed: %s", self.objectName(), exc, exc_info=True)
            self.failed.emit(exc)
            return
        self.done.emit(result)


def run_in_worker(fn: Callable[[], Any], on_done: Optional[Callable[[Any], None]] = None,
                  on_error: Optional[Callable[[BaseException], None]] = None, name: str = "worker") -> QThread:
    """Run ``fn()`` on a background thread. ``on_done(result)`` / ``on_error(exc)`` run on the GUI thread.

    ``on_done`` may be a bound method of a page: Qt drops the call if that page was deleted meanwhile.
    """
    worker = _FnWorker(fn, name)
    if on_done is not None:
        worker.done.connect(on_done, Qt.ConnectionType.QueuedConnection)
    if on_error is not None:
        worker.failed.connect(on_error, Qt.ConnectionType.QueuedConnection)
    track(worker)
    worker.start()
    return worker
