import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from core import pipeline_stats as ps


def test_ring_wraps_and_keeps_the_latest():
    r = ps.StageRing(size=4)
    for i in range(10):
        r.add(float(i))
    assert r.snapshot() == [6.0, 7.0, 8.0, 9.0] and r.n == 10


def test_percentiles_match_numpy():
    vals = [0.001 * (i + 1) for i in range(100)]
    s = ps.summarize_values(vals)
    arr = np.array(vals) * 1000
    assert s["p50"] == pytest.approx(np.percentile(arr, 50))
    assert s["p95"] == pytest.approx(np.percentile(arr, 95))
    assert s["p99"] == pytest.approx(np.percentile(arr, 99))
    assert s["max"] == pytest.approx(100.0) and s["n"] == 100


def test_empty_and_single_sample():
    st = ps.StageStats()
    assert st.summarize() == {}
    st.add("infer", 0.002)
    assert st.summarize()["infer"]["p50"] == pytest.approx(2.0)


def test_disabled_is_a_noop_and_unknown_stage_ignored():
    st = ps.StageStats()
    st.enabled = False
    st.add("infer", 0.1)
    assert st.summarize() == {}
    st.enabled = True
    st.add("nope", 1.0)
    assert st.summarize() == {}


def test_slowest_ignores_waiting_stages():
    summ = {"queue_wait": {"p95": 50.0}, "infer": {"p95": 8.0}, "nms": {"p95": 12.0}, "loop_period": {"p95": 99.0}}
    assert ps.slowest(summ) == "nms"


def test_concurrent_reader_never_raises():
    st = ps.StageStats()
    stop = threading.Event()

    def writer():
        while not stop.is_set():
            st.add("grab", 0.001)

    t = threading.Thread(target=writer)
    t.start()
    try:
        for _ in range(200):
            st.summarize()
    finally:
        stop.set()
        t.join()


def test_publish_and_stale():
    cfg = SimpleNamespace()
    ps.STATS.reset()
    ps.STATS.add("infer", 0.003)
    ps.publish(cfg, force=True)
    assert "infer" in ps.fresh(cfg)
    cfg.pipeline_stats_t = time.perf_counter() - 10
    assert ps.fresh(cfg) == {}
    assert ps.fresh(SimpleNamespace()) == {}
    ps.STATS.reset()


def test_report_text():
    ps.STATS.reset()
    ps.STATS.add("infer", 0.004)
    ps.STATS.add("nms", 0.006)
    txt = ps.format_report(ps.STATS.summarize(), {"backend": "tensorrt"})
    assert "backend: tensorrt" in txt and "infer" in txt and "slowest work stage (p95): nms" in txt
    ps.STATS.reset()


def test_add_overhead_is_small():
    r = ps.StageStats()
    t0 = time.perf_counter()
    for _ in range(200_000):
        r.add("grab", 0.001)
    per_call_us = (time.perf_counter() - t0) / 200_000 * 1e6
    assert per_call_us < 5.0          # loose CI bound; typically well under 1 us on a desktop CPU


def test_log_line_format(caplog):
    import logging
    from core import pipeline_stats as ps
    with caplog.at_level(logging.INFO, logger="pipeline"):
        ps._log_line({"infer": {"n": 5, "p50": 4.0, "p95": 6.5}, "nms": {"n": 0, "p50": 0, "p95": 0}})
    assert "[Pipeline]" in caplog.text and "infer 4.0/6.5" in caplog.text and "nms" not in caplog.text


def test_gc_hook_records_pause_and_stages_ordered():
    import gc
    from core import pipeline_stats as ps
    ps.STATS.reset()
    ps.install_gc_hook()
    ps.install_gc_hook()                       # idempotent
    assert gc.callbacks.count(ps._gc_callback) == 1
    gc.collect()
    try:
        assert ps.STATS.summarize()["gc"]["n"] >= 1
    finally:
        gc.callbacks.remove(ps._gc_callback)
    assert ps.STAGES.index("infer_run") == ps.STAGES.index("infer") + 1
    assert ps.slowest({"gc": {"p95": 99.0}, "infer_run": {"p95": 50.0}, "infer": {"p95": 5.0}}) == "infer"


def test_watchdog_records_oversleep_with_fake_clock():
    from core import pipeline_stats as ps
    ps.STATS.reset()
    ticks = iter([0.0, 0.0035, 0.0035, 0.0045])      # 1st sleep returns 3.5 ms late-ish, 2nd on time-ish
    calls = {"n": 0}

    def clock():
        return next(ticks)

    def stop():
        calls["n"] += 1
        return calls["n"] > 2

    ps._watchdog_loop(sleep=lambda s: None, clock=clock, stop=stop)
    s = ps.STATS.summarize()["gil_lag"]
    assert s["n"] == 2 and abs(s["max"] - 2.5) < 1e-6          # (3.5 ms - 1 ms) = 2.5 ms


def test_switch_interval_env_parsing():
    from core.pipeline_stats import switch_interval_from_env as f
    assert f("1") == 0.001 and f("0.5") == 0.0005
    assert f(None) is None and f("abc") is None and f("0") is None and f("100") is None


def test_new_stages_are_not_counted_as_work():
    from core import pipeline_stats as ps
    assert ps.slowest({"gil_lag": {"p95": 99.0}, "qt_lag": {"p95": 80.0}, "qt_paint": {"p95": 70.0},
                       "postprocess": {"p95": 1.0}}) == "postprocess"
