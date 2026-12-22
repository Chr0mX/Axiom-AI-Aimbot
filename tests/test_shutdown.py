import logging
import threading
import time

from core.shutdown import run_steps


def test_steps_run_in_order():
    order = []
    report = run_steps([("a", lambda: order.append("a")), ("b", lambda: order.append("b")),
                        ("c", lambda: order.append("c"))], deadline_s=2)
    assert order == ["a", "b", "c"]
    assert report.completed == ["a", "b", "c"] and report.failed == [] and not report.timed_out


def test_a_failing_step_does_not_stop_the_rest(caplog):
    order = []

    def bad():
        raise RuntimeError("serial port exploded")
    with caplog.at_level(logging.ERROR):
        report = run_steps([("first", lambda: order.append(1)), ("bad", bad), ("last", lambda: order.append(3))],
                           deadline_s=2)
    assert order == [1, 3] and report.failed == ["bad"] and report.completed == ["first", "last"]
    assert any("bad" in r.getMessage() for r in caplog.records)


def test_a_hung_step_is_named_and_the_caller_gets_control_back(caplog):
    release = threading.Event()
    later = []
    with caplog.at_level(logging.ERROR):
        t0 = time.monotonic()
        report = run_steps([("quick", lambda: None), ("serial close", lambda: release.wait(10)),
                            ("never reached", lambda: later.append(1))], deadline_s=0.3)
        elapsed = time.monotonic() - t0
    try:
        assert report.timed_out and report.stuck_step == "serial close"
        assert report.completed == ["quick"]
        assert elapsed < 1.5
        assert any("serial close" in r.getMessage() for r in caplog.records)
    finally:
        release.set()


def test_empty_list_is_fine():
    report = run_steps([], deadline_s=1)
    assert report.completed == [] and not report.timed_out
