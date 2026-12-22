"""A safety net for the whole process: a log file, hooks for uncaught exceptions, faulthandler and Qt messages.

Why this exists: Axiom runs with its console hidden (``show_console`` off), so everything that went to stderr
was lost, and PyQt6 *aborts the process* when an exception escapes a slot, a timer or a paint handler while
``sys.excepthook`` is still Python's default. A single typo in a rarely used slot therefore closed the app with
no trace. With a hook installed PyQt6 calls it instead of aborting, so the failure is logged (and shown once
as a non-blocking notice) and the window keeps working.

Everything here is fail-open: a problem installing a hook, opening the log file or showing the notice is
swallowed, because this module is the last thing that may be allowed to break start-up or make an error worse.

Pure stdlib (the Qt message handler imports PyQt6 lazily, after the app has decided to load Qt), so the
decision logic is unit-tested on Linux (``tests/test_crash_handlers.py``).
"""
from __future__ import annotations

import faulthandler
import logging
import logging.handlers
import os
import sys
import threading
import time
import traceback
from typing import Callable, Optional

from . import paths
from .logging_config import log_throttled

logger = logging.getLogger(__name__)

LOG_DIR_NAME = "logs"
LOG_FILE_NAME = "axiom.log"
CRASH_FILE_NAME = "crash.log"
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_MAX_LOG_BYTES = 2 * 1024 * 1024
_LOG_BACKUPS = 3
_MAX_CRASH_BYTES = 512 * 1024

# At most one notice every few seconds, the same problem once a minute, and a hard cap per run: an exception in
# a paint handler fires 60 times a second and must not bury the window in notices.
_NOTIFY_MIN_GAP_S = 8.0
_NOTIFY_SAME_KEY_S = 60.0
_NOTIFY_MAX = 20

_lock = threading.Lock()
_file_handler: Optional[logging.Handler] = None
_crash_file = None                       # kept open for the life of the process: faulthandler writes to its fd
_notifier: Optional[Callable[[str, str], None]] = None
_previous_hooks: dict = {}
_notify_state = {"last": 0.0, "count": 0, "keys": {}}
_qt_handler_installed = False


# ── where the files go ───────────────────────────────────────────────────────

def logs_dir(create: bool = False) -> str:
    """``<Axiom>/user/logs`` (follows ``AXIOM_USER_DIR``)."""
    path = paths.user_path(LOG_DIR_NAME)
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def log_file_path() -> str:
    return os.path.join(logs_dir(), LOG_FILE_NAME)


def crash_file_path() -> str:
    return os.path.join(logs_dir(), CRASH_FILE_NAME)


# ── the rotating log file ────────────────────────────────────────────────────

def add_file_logging(level: int | str = logging.INFO) -> Optional[str]:
    """Also write the root logger to ``user/logs/axiom.log`` (2 MiB x 3 files). Idempotent.

    Returns the log file path, or None when it cannot be opened (read-only folder, disk full): console
    logging keeps working either way.
    """
    global _file_handler
    with _lock:
        if _file_handler is not None:
            return getattr(_file_handler, "baseFilename", None)
        try:
            folder = logs_dir(create=True)
            handler = logging.handlers.RotatingFileHandler(
                os.path.join(folder, LOG_FILE_NAME), maxBytes=_MAX_LOG_BYTES, backupCount=_LOG_BACKUPS,
                encoding="utf-8", delay=False)
            handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
            root = logging.getLogger()
            if isinstance(level, str):
                level = logging.getLevelName(level.upper())
            handler.setLevel(level if isinstance(level, int) else logging.INFO)
            if root.level == logging.NOTSET or root.level > handler.level:
                root.setLevel(handler.level)
            root.addHandler(handler)
            _file_handler = handler
            return handler.baseFilename
        except Exception:                                   # noqa: BLE001 - logging must not stop the app
            return None


def remove_file_logging() -> None:
    """Detach and close the log file handler (tests, orderly exit)."""
    global _file_handler
    with _lock:
        handler, _file_handler = _file_handler, None
    if handler is not None:
        try:
            logging.getLogger().removeHandler(handler)
            handler.close()
        except Exception:                                   # noqa: BLE001
            pass


# ── faulthandler: native crashes (access violation in ORT / TensorRT / DirectShow / ViGEm) ──────────────

def install_faulthandler() -> Optional[str]:
    """Dump the Python stacks of every thread to ``user/logs/crash.log`` on a fatal signal / access violation.

    A crash inside a native library kills the process before any Python code can log, so this is the only
    trace such a crash leaves. The file stays open for the life of the process (faulthandler writes to its
    file descriptor from a signal handler).
    """
    global _crash_file
    with _lock:
        if _crash_file is not None:
            return _crash_file.name
        try:
            folder = logs_dir(create=True)
            path = os.path.join(folder, CRASH_FILE_NAME)
            try:
                if os.path.getsize(path) > _MAX_CRASH_BYTES:
                    os.replace(path, path + ".1")           # keep one older file instead of growing forever
            except OSError:
                pass
            handle = open(path, "a", encoding="utf-8")
            handle.write(f"\n===== Axiom started {time.strftime('%Y-%m-%d %H:%M:%S')} (pid {os.getpid()}) =====\n")
            handle.flush()
            faulthandler.enable(file=handle, all_threads=True)
            _crash_file = handle
            return path
        except Exception:                                   # noqa: BLE001
            return None


def remove_faulthandler() -> None:
    global _crash_file
    with _lock:
        handle, _crash_file = _crash_file, None
    if handle is not None:
        try:
            faulthandler.disable()
            handle.close()
        except Exception:                                   # noqa: BLE001
            pass


# ── uncaught exceptions ──────────────────────────────────────────────────────

def describe_exception(exc_type, exc_value, exc_tb) -> tuple[str, str]:
    """``(key, one_line)`` for an exception: a stable key for throttling and a short text for the user.

    The key is the exception class plus the innermost frame (file:line), so a failure repeating in a paint
    handler is one problem however often it fires, while two different bugs stay separate.
    """
    name = getattr(exc_type, "__name__", str(exc_type))
    where = ""
    try:
        frames = traceback.extract_tb(exc_tb)
        if frames:
            last = frames[-1]
            where = f"{os.path.basename(last.filename)}:{last.lineno}"
    except Exception:                                       # noqa: BLE001
        pass
    text = str(exc_value).strip().replace("\n", " ")
    if len(text) > 160:
        text = text[:157] + "..."
    line = f"{name}: {text}" if text else name
    return f"{name}@{where}", line


def notify_allowed(key: str, now: float, state: Optional[dict] = None) -> bool:
    """Whether a user-visible notice may be shown for ``key`` now (and records it when so)."""
    st = _notify_state if state is None else state
    with _lock:
        if st["count"] >= _NOTIFY_MAX:
            return False
        if now - st["last"] < _NOTIFY_MIN_GAP_S:
            return False
        seen = st["keys"].get(key)
        if seen is not None and now - seen < _NOTIFY_SAME_KEY_S:
            return False
        st["last"] = now
        st["count"] += 1
        st["keys"][key] = now
        return True


def set_notifier(callback: Optional[Callable[[str, str], None]]) -> None:
    """``callback(title, text)`` shows a non-blocking notice. It may be called from any thread, so it has to
    hand the work to the GUI thread itself (a Qt signal does)."""
    global _notifier
    _notifier = callback


def _report(exc_type, exc_value, exc_tb, where: str = "") -> None:
    key, line = describe_exception(exc_type, exc_value, exc_tb)
    try:
        log_throttled(logger, f"uncaught:{key}", logging.ERROR, "Uncaught exception%s: %s", where, line,
                      interval_s=30.0, exc_info=(exc_type, exc_value, exc_tb))
    except Exception:                                       # noqa: BLE001
        try:
            traceback.print_exception(exc_type, exc_value, exc_tb)
        except Exception:                                   # noqa: BLE001
            pass
    cb = _notifier
    if cb is None:
        return
    try:
        if notify_allowed(key, time.monotonic()):
            cb("Something went wrong", f"{line}\nDetails are in {log_file_path()}")
    except Exception:                                       # noqa: BLE001 - a broken notifier must not recurse
        pass


def _excepthook(exc_type, exc_value, exc_tb) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return
    _report(exc_type, exc_value, exc_tb)


def _threading_excepthook(args) -> None:
    if args.exc_type is SystemExit:
        return                                              # the default hook ignores it too
    name = getattr(args.thread, "name", "?")
    _report(args.exc_type, args.exc_value, args.exc_traceback, where=f" in thread {name!r}")


def _unraisablehook(unraisable) -> None:
    try:
        text = f"{unraisable.err_msg or 'Exception ignored'}: {unraisable.object!r}"
        log_throttled(logger, f"unraisable:{type(unraisable.exc_value).__name__}:{unraisable.err_msg}",
                      logging.WARNING, "%s (%s)", text, unraisable.exc_value, interval_s=60.0,
                      exc_info=(unraisable.exc_type, unraisable.exc_value, unraisable.exc_traceback))
    except Exception:                                       # noqa: BLE001
        pass


def install_exception_hooks() -> bool:
    """Route uncaught exceptions (main thread, worker threads, ignored-in-``__del__``) into the log.

    Installing ``sys.excepthook`` is also what stops PyQt6 aborting the process on an exception in a slot.
    Idempotent; returns True once the hooks are in place.
    """
    with _lock:
        if _previous_hooks:
            return True
        _previous_hooks["excepthook"] = sys.excepthook
        _previous_hooks["threading"] = threading.excepthook
        _previous_hooks["unraisable"] = sys.unraisablehook
    sys.excepthook = _excepthook
    threading.excepthook = _threading_excepthook
    sys.unraisablehook = _unraisablehook
    return True


def remove_exception_hooks() -> None:
    with _lock:
        prev = dict(_previous_hooks)
        _previous_hooks.clear()
    if prev:
        sys.excepthook = prev["excepthook"]
        threading.excepthook = prev["threading"]
        sys.unraisablehook = prev["unraisable"]


# ── Qt's own messages ────────────────────────────────────────────────────────

_QT_LEVELS = {
    "QtDebugMsg": logging.DEBUG,
    "QtInfoMsg": logging.INFO,
    "QtWarningMsg": logging.WARNING,
    "QtCriticalMsg": logging.ERROR,
    "QtFatalMsg": logging.CRITICAL,
}


def qt_level(mode) -> int:
    """Map a ``QtMsgType`` (enum member or its name) to a ``logging`` level."""
    name = getattr(mode, "name", None) or str(mode).rsplit(".", 1)[-1]
    return _QT_LEVELS.get(name, logging.WARNING)


def log_qt_message(mode, message: str, qt_logger: Optional[logging.Logger] = None) -> None:
    """Log one Qt message. Warnings repeat by the thousand (a font size of 0 in a paint handler), so each
    distinct text is logged at most once per 30 s; a fatal message is always logged."""
    level = qt_level(mode)
    lg = qt_logger or logging.getLogger("qt")
    text = str(message).rstrip()
    if level >= logging.CRITICAL:
        lg.log(level, "%s", text)
    else:
        log_throttled(lg, f"qt:{level}:{text[:80]}", level, "%s", text, interval_s=30.0)


def install_qt_message_handler() -> bool:
    """Send Qt's warnings ("QThread: Destroyed while thread is still running", ...) to the log file.

    Import PyQt6 only after the app has chosen to load Qt (main.py loads onnxruntime first on purpose).
    """
    global _qt_handler_installed
    if _qt_handler_installed:
        return True
    try:
        from PyQt6 import QtCore
    except Exception:                                       # noqa: BLE001 - no Qt, nothing to do
        return False

    def _handler(mode, _context, message):
        try:
            log_qt_message(mode, message)
        except Exception:                                   # noqa: BLE001
            pass

    try:
        QtCore.qInstallMessageHandler(_handler)
        globals()["_qt_handler_ref"] = _handler             # keep the callable alive
        _qt_handler_installed = True
        return True
    except Exception:                                       # noqa: BLE001
        return False


def remove_qt_message_handler() -> None:
    global _qt_handler_installed
    if not _qt_handler_installed:
        return
    try:
        from PyQt6 import QtCore
        QtCore.qInstallMessageHandler(None)
    except Exception:                                       # noqa: BLE001
        pass
    _qt_handler_installed = False
    globals().pop("_qt_handler_ref", None)


# ── one call for main.py ─────────────────────────────────────────────────────

def install_all(level: int | str = logging.INFO) -> dict:
    """File logging + exception hooks + faulthandler (not the Qt handler: that needs Qt loaded). Returns what worked."""
    return {
        "log_file": add_file_logging(level),
        "crash_file": install_faulthandler(),
        "hooks": install_exception_hooks(),
    }


def reset_for_tests() -> None:
    """Undo everything this module installed and clear its counters."""
    remove_exception_hooks()
    remove_file_logging()
    remove_faulthandler()
    remove_qt_message_handler()
    set_notifier(None)
    with _lock:
        _notify_state.update(last=0.0, count=0, keys={})
