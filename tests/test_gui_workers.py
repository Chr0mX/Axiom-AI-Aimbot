"""GUI worker registry: results come back on the GUI thread, finished threads are freed, exit can stop them."""
import importlib.util
import os
import pathlib
import sys
import threading
import time

import pytest

pytest.importorskip("PyQt6.QtCore")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QCoreApplication, QEvent, QThread  # noqa: E402

# Loaded by file path: the components package imports qfluentwidgets (vendored, Windows build), the worker module
# itself needs nothing but PyQt6.QtCore.
_SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "gui" / "fluent_app" / "components" / "workers.py"
_spec = importlib.util.spec_from_file_location("axiom_gui_workers", _SRC)
workers = importlib.util.module_from_spec(_spec)
sys.modules["axiom_gui_workers"] = workers
_spec.loader.exec_module(workers)


@pytest.fixture(scope="module")
def app():
    inst = QCoreApplication.instance() or QCoreApplication(sys.argv[:1])
    yield inst


def _pump(app, until, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        if until():
            return True
        time.sleep(0.005)
    return False


def test_result_is_delivered_on_the_calling_thread(app):
    got = []
    main = threading.get_ident()
    where = []

    def on_done(value):
        got.append(value)
        where.append(threading.get_ident())

    workers.run_in_worker(lambda: 6 * 7, on_done=on_done, name="t-ok")
    assert _pump(app, lambda: got)
    assert got == [42] and where == [main]


def test_error_is_reported_not_swallowed(app):
    errors = []

    def boom():
        raise ValueError("no luck")

    workers.run_in_worker(boom, on_error=errors.append, name="t-err")
    assert _pump(app, lambda: errors)
    assert isinstance(errors[0], ValueError) and "no luck" in str(errors[0])


def test_finished_workers_are_released_and_deleted(app):
    start = workers.live_count()
    handles = [workers.run_in_worker(lambda: None, name=f"t-free-{i}") for i in range(20)]
    assert _pump(app, lambda: workers.live_count() == start)
    # deleteLater ran: the wrappers now point at deleted C++ objects
    assert _pump(app, lambda: all(_is_deleted(h) for h in handles))


def _is_deleted(thread) -> bool:
    try:
        thread.isRunning()
        return False
    except RuntimeError:
        return True


def test_stop_all_interrupts_a_cooperative_worker(app):
    started = threading.Event()

    def loop():
        started.set()
        while not QThread.currentThread().isInterruptionRequested():
            time.sleep(0.005)
        return "stopped"

    got = []
    workers.run_in_worker(loop, on_done=got.append, name="t-coop")
    assert started.wait(2.0)
    assert workers.stop_all(timeout_ms=1500) == 0
    assert _pump(app, lambda: got == ["stopped"])


def test_stop_all_counts_a_worker_that_ignores_the_request(app):
    release = threading.Event()
    th = workers.run_in_worker(lambda: release.wait(5.0), name="t-stubborn")
    time.sleep(0.05)
    try:
        assert workers.stop_all(timeout_ms=60) == 1
    finally:
        release.set()
    assert _pump(app, lambda: _is_deleted(th))


def test_no_parent_means_nothing_accumulates_under_a_page(app):
    from PyQt6.QtCore import QObject
    page = QObject()
    for _ in range(10):
        workers.run_in_worker(lambda: None, name="t-child")
    assert _pump(app, lambda: workers.live_count() == 0)
    assert page.findChildren(QThread) == []
