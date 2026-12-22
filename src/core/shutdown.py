"""Orderly teardown with a deadline.

``main._shutdown`` used to stop everything one step after the other on the GUI thread with no overall limit: the AI
threads (3 s + 3 s of joins), the Web ESP server (three 2 s joins) and Web Control (3 s) could keep the window
frozen for about 15 s, and one step that never returned (a serial port that will not close) kept the process alive
and the settings unsaved. The steps now run in order on one helper thread and the caller waits for it only up to a
deadline; whatever is still stuck then is named in the log and the process goes on to the final save.

Pure Python: the clock is injectable for tests.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

Step = Tuple[str, Callable[[], object]]


@dataclass
class ShutdownReport:
    completed: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    timed_out: bool = False
    stuck_step: Optional[str] = None
    seconds: float = 0.0


def run_steps(steps: Sequence[Step], deadline_s: float = 12.0, log: Optional[logging.Logger] = None) -> ShutdownReport:
    """Run ``steps`` in order on a daemon thread; return after they finish or after ``deadline_s`` seconds.

    A step that raises is logged and the next one still runs. A step that hangs is reported as ``stuck_step``
    (the thread is a daemon, so it cannot keep the process alive).
    """
    lg = log or logger
    report = ShutdownReport()
    state = {"current": None}
    started = time.monotonic()

    def worker() -> None:
        for name, fn in steps:
            state["current"] = name
            t0 = time.monotonic()
            try:
                fn()
            except Exception:                    # noqa: BLE001 - shutdown must not be the thing that throws
                report.failed.append(name)
                lg.exception("Shutdown step %r failed", name)
            else:
                report.completed.append(name)
                took = time.monotonic() - t0
                if took > 2.0:
                    lg.info("Shutdown step %r took %.1f s", name, took)
        state["current"] = None

    thread = threading.Thread(target=worker, name="shutdown-steps", daemon=True)
    thread.start()
    thread.join(timeout=max(0.0, deadline_s))
    report.seconds = time.monotonic() - started
    if thread.is_alive():
        report.timed_out = True
        report.stuck_step = state["current"]
        lg.error("Shutdown did not finish within %.0f s; still running: %r. Continuing without it.",
                 deadline_s, report.stuck_step)
    return report
