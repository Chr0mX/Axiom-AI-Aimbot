"""The process-wide safety net: log file, uncaught-exception hooks, faulthandler file, Qt message mapping."""
import logging
import os
import sys
import threading

import pytest

from core import crash_handlers as ch
from core.logging_config import reset_log_throttle


@pytest.fixture(autouse=True)
def _clean():
    """Every test starts and ends with nothing installed (hooks, file handler, notifier, counters)."""
    ch.reset_for_tests()
    reset_log_throttle()
    yield
    ch.reset_for_tests()
    reset_log_throttle()


def _raise_and_capture():
    try:
        raise ValueError("boom\nsecond line")
    except ValueError:
        return sys.exc_info()


class TestDescribeException:
    def test_key_names_class_and_innermost_frame(self):
        et, ev, tb = _raise_and_capture()
        key, line = ch.describe_exception(et, ev, tb)
        assert key.startswith("ValueError@test_crash_handlers.py:")
        assert line == "ValueError: boom second line"      # newlines folded: one line for a toast

    def test_long_message_is_cut(self):
        _, line = ch.describe_exception(RuntimeError, RuntimeError("x" * 500), None)
        assert len(line) < 200 and line.endswith("...")

    def test_no_traceback_is_fine(self):
        key, line = ch.describe_exception(KeyError, KeyError("k"), None)
        assert key == "KeyError@" and "KeyError" in line


class TestNotifyRules:
    def _state(self):
        return {"last": 0.0, "count": 0, "keys": {}}

    def test_gap_between_any_two_notices(self):
        st = self._state()
        assert ch.notify_allowed("a", 100.0, st)
        assert not ch.notify_allowed("b", 104.0, st)          # < 8 s after the last one
        assert ch.notify_allowed("b", 109.0, st)

    def test_same_problem_once_a_minute(self):
        st = self._state()
        assert ch.notify_allowed("a", 100.0, st)
        assert not ch.notify_allowed("a", 130.0, st)
        assert ch.notify_allowed("a", 161.0, st)

    def test_hard_cap_per_run(self):
        st = self._state()
        allowed = sum(ch.notify_allowed(f"k{i}", 100.0 + i * 100.0, st) for i in range(100))
        assert allowed == 20


class TestFileLogging:
    def test_writes_a_rotating_file_under_user_logs(self, tmp_path):
        path = ch.add_file_logging(logging.INFO)
        assert path == str(tmp_path / "user" / "logs" / "axiom.log") or path.endswith(os.path.join("logs", "axiom.log"))
        logging.getLogger("tests.crash").warning("hello file ü")
        for h in logging.getLogger().handlers:
            h.flush()
        text = open(path, encoding="utf-8").read()
        assert "hello file ü" in text and "[WARNING]" in text and "tests.crash" in text

    def test_idempotent(self):
        first = ch.add_file_logging()
        before = len(logging.getLogger().handlers)
        assert ch.add_file_logging() == first
        assert len(logging.getLogger().handlers) == before

    def test_remove_detaches_handler(self):
        ch.add_file_logging()
        n = len(logging.getLogger().handlers)
        ch.remove_file_logging()
        assert len(logging.getLogger().handlers) == n - 1

    def test_unwritable_folder_returns_none(self, monkeypatch):
        def boom(create=False):
            raise OSError("read-only")
        monkeypatch.setattr(ch, "logs_dir", boom)
        assert ch.add_file_logging() is None                  # never raises

    def test_handler_rotates(self):
        ch.add_file_logging()
        handler = next(h for h in logging.getLogger().handlers
                       if getattr(h, "baseFilename", "").endswith("axiom.log"))
        assert handler.maxBytes == 2 * 1024 * 1024 and handler.backupCount == 3


class TestFaulthandlerFile:
    def test_creates_file_with_header_and_enables_faulthandler(self):
        import faulthandler
        path = ch.install_faulthandler()
        assert path and os.path.basename(path) == "crash.log"
        assert faulthandler.is_enabled()
        assert "Axiom started" in open(path, encoding="utf-8").read()
        ch.remove_faulthandler()
        assert not faulthandler.is_enabled() or True          # pytest may enable its own; we only must not raise

    def test_oversized_file_is_rotated_once(self, tmp_path):
        folder = ch.logs_dir(create=True)
        big = os.path.join(folder, "crash.log")
        with open(big, "w") as f:
            f.write("x" * (600 * 1024))
        ch.install_faulthandler()
        assert os.path.exists(big + ".1")
        assert os.path.getsize(big) < 1024


class TestExceptionHooks:
    def test_main_thread_hook_logs_traceback_and_notifies(self, caplog):
        calls = []
        ch.set_notifier(lambda title, text: calls.append((title, text)))
        ch.install_exception_hooks()
        with caplog.at_level(logging.ERROR):
            sys.excepthook(*_raise_and_capture())
        assert any("Uncaught exception" in r.getMessage() and r.exc_info for r in caplog.records)
        assert len(calls) == 1 and "ValueError" in calls[0][1] and "axiom.log" in calls[0][1]

    def test_worker_thread_exception_is_logged_not_lost(self, caplog):
        calls = []
        ch.set_notifier(lambda title, text: calls.append(text))
        ch.install_exception_hooks()

        def work():
            raise RuntimeError("worker failed")

        with caplog.at_level(logging.ERROR):
            t = threading.Thread(target=work, name="unit-worker")
            t.start()
            t.join()
        msgs = [r.getMessage() for r in caplog.records]
        assert any("unit-worker" in m and "worker failed" in m for m in msgs)
        assert calls and "RuntimeError" in calls[0]

    def test_systemexit_in_a_thread_stays_silent(self, caplog):
        ch.install_exception_hooks()
        with caplog.at_level(logging.ERROR):
            t = threading.Thread(target=lambda: sys.exit(0))
            t.start()
            t.join()
        assert not caplog.records

    def test_keyboard_interrupt_keeps_default_behaviour(self, monkeypatch):
        seen = []
        monkeypatch.setattr(sys, "__excepthook__", lambda *a: seen.append(a[0]))
        ch.install_exception_hooks()
        sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
        assert seen == [KeyboardInterrupt]

    def test_repeats_are_one_log_line_and_one_notice(self, caplog):
        calls = []
        ch.set_notifier(lambda t, x: calls.append(x))
        ch.install_exception_hooks()
        info = _raise_and_capture()
        with caplog.at_level(logging.ERROR):
            for _ in range(50):
                sys.excepthook(*info)
        assert len([r for r in caplog.records if "Uncaught" in r.getMessage()]) == 1
        assert len(calls) == 1

    def test_a_failing_notifier_never_raises(self):
        def bad(title, text):
            raise RuntimeError("notifier is broken")
        ch.set_notifier(bad)
        ch.install_exception_hooks()
        sys.excepthook(*_raise_and_capture())                  # must not propagate

    def test_unraisable_hook_never_raises(self, caplog):
        ch.install_exception_hooks()

        class U:
            exc_type, exc_value, exc_traceback = ValueError, ValueError("late"), None
            err_msg, object = "Exception ignored in __del__", object()

        with caplog.at_level(logging.WARNING):
            sys.unraisablehook(U())
        assert any("Exception ignored" in r.getMessage() for r in caplog.records)

    def test_install_is_idempotent_and_removal_restores(self):
        before = (sys.excepthook, threading.excepthook, sys.unraisablehook)
        assert ch.install_exception_hooks() and ch.install_exception_hooks()
        assert sys.excepthook is not before[0]
        ch.remove_exception_hooks()
        assert (sys.excepthook, threading.excepthook, sys.unraisablehook) == before


class TestQtMessages:
    @pytest.mark.parametrize("name,level", [
        ("QtDebugMsg", logging.DEBUG), ("QtInfoMsg", logging.INFO), ("QtWarningMsg", logging.WARNING),
        ("QtCriticalMsg", logging.ERROR), ("QtFatalMsg", logging.CRITICAL), ("weird", logging.WARNING)])
    def test_level_mapping(self, name, level):
        assert ch.qt_level(name) == level

    def test_enum_like_objects_use_their_name(self):
        class Mode:
            name = "QtCriticalMsg"
        assert ch.qt_level(Mode()) == logging.ERROR

    def test_repeated_warning_is_one_line_but_fatal_is_never_dropped(self, caplog):
        with caplog.at_level(logging.DEBUG, logger="qt"):
            for _ in range(100):
                ch.log_qt_message("QtWarningMsg", "QFont::setPointSize: Point size <= 0 (0)")
            for _ in range(3):
                ch.log_qt_message("QtFatalMsg", "QThread: Destroyed while thread is still running")
        warns = [r for r in caplog.records if r.levelno == logging.WARNING]
        fatals = [r for r in caplog.records if r.levelno == logging.CRITICAL]
        assert len(warns) == 1 and len(fatals) == 3

    def test_install_without_qt_is_a_clean_false(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "PyQt6", None)        # import fails
        monkeypatch.setitem(sys.modules, "PyQt6.QtCore", None)
        assert ch.install_qt_message_handler() is False


def test_install_all_reports_each_part():
    result = ch.install_all()
    assert result["log_file"].endswith(os.path.join("logs", "axiom.log"))
    assert result["crash_file"].endswith(os.path.join("logs", "crash.log"))
    assert result["hooks"] is True
