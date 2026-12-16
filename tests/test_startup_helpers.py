"""Tests for the start-up helpers: core.dll_registry and the timing helpers mark_once / span."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from core import dll_registry  # noqa: E402
from core import startup_timing as st  # noqa: E402


@pytest.fixture
def fake_windows(monkeypatch):
    """Pretend to be Windows with an empty registry and a recording os.add_dll_directory."""
    calls = []

    def fake_add(path):
        calls.append(path)
        return object()

    monkeypatch.setattr(dll_registry.sys, "platform", "win32")
    monkeypatch.setattr(dll_registry.os, "add_dll_directory", fake_add, raising=False)
    monkeypatch.setenv("PATH", "C:\\orig")
    monkeypatch.setattr(dll_registry, "_registered", {})
    return calls


def test_directory_is_registered_once(fake_windows):
    assert dll_registry.add_dll_dir("C:\\nv\\cublas\\bin") is True
    assert dll_registry.add_dll_dir("C:\\nv\\cublas\\bin") is False
    assert fake_windows == ["C:\\nv\\cublas\\bin"]
    assert os.environ["PATH"].split(";").count("C:\\nv\\cublas\\bin") == 1
    assert dll_registry.is_registered("C:\\nv\\cublas\\bin")
    assert dll_registry.registered_count() == 1


def test_same_directory_different_case_is_one_registration(fake_windows):
    # normcase only folds case on Windows; elsewhere the two spellings are distinct paths, which is correct.
    first = dll_registry.add_dll_dir("C:\\NV\\bin")
    second = dll_registry.add_dll_dir("c:\\nv\\bin")
    if os.name == "nt":
        assert (first, second) == (True, False)
    else:
        assert first is True


def test_entry_already_on_path_is_still_prepended(fake_windows):
    os.environ["PATH"] = "C:\\other;C:\\nv\\bin"
    assert dll_registry.add_dll_dir("C:\\nv\\bin") is True
    assert os.environ["PATH"].startswith("C:\\nv\\bin;")


def test_failed_add_dll_directory_still_counts_as_registered(fake_windows, monkeypatch):
    def refuse(path):
        raise OSError("refused")

    monkeypatch.setattr(dll_registry.os, "add_dll_directory", refuse, raising=False)
    assert dll_registry.add_dll_dir("C:\\nv\\bin") is True
    assert dll_registry.add_dll_dir("C:\\nv\\bin") is False


def test_empty_path_and_non_windows_are_no_ops(monkeypatch):
    monkeypatch.setattr(dll_registry, "_registered", {})
    assert dll_registry.add_dll_dir("") is False
    monkeypatch.setattr(dll_registry.sys, "platform", "linux")
    assert dll_registry.add_dll_dir("/opt/nv/bin") is False
    assert dll_registry.registered_count() == 0


def test_mark_once_marks_a_label_only_the_first_time():
    seen = []
    st.set_listener(seen.append)
    try:
        st._marked_once.discard("test-once-label")
        st.mark_once("test-once-label")
        st.mark_once("test-once-label")
    finally:
        st.set_listener(None)
        st._marked_once.discard("test-once-label")
    assert seen == ["test-once-label"]


def test_span_does_not_fire_the_mark_listener():
    seen = []
    st.set_listener(seen.append)
    try:
        t0 = st.now()
        ms = st.span("test-span", t0)
    finally:
        st.set_listener(None)
    assert seen == []
    assert ms >= 0.0


# ── core.startup_profile ────────────────────────────────────────────────────────
from core import startup_profile as sp  # noqa: E402


def test_profile_is_a_no_op_when_disabled(monkeypatch, tmp_path):
    monkeypatch.delenv("AXIOM_PROFILE_STARTUP", raising=False)
    monkeypatch.setenv("AXIOM_USER_DIR", str(tmp_path))
    ran = []
    with sp.profile("noop"):
        ran.append(1)
    assert ran == [1]
    assert list(tmp_path.iterdir()) == []


def test_profile_writes_report_and_stats_when_enabled(monkeypatch, tmp_path):
    monkeypatch.setenv("AXIOM_PROFILE_STARTUP", "1")
    monkeypatch.setenv("AXIOM_USER_DIR", str(tmp_path))

    def busy():
        return sum(i * i for i in range(20000))

    with sp.profile("unit test/phase"):          # label is sanitised for the file name
        busy()
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["startup_profile_unit_test_phase.prof", "startup_profile_unit_test_phase.txt"]
    text = (tmp_path / "startup_profile_unit_test_phase.txt").read_text(encoding="utf-8")
    assert "top 40 by cumulative time" in text and "busy" in text


def test_profile_does_not_swallow_the_body_exception(monkeypatch, tmp_path):
    monkeypatch.setenv("AXIOM_PROFILE_STARTUP", "1")
    monkeypatch.setenv("AXIOM_USER_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        with sp.profile("boom"):
            raise ValueError("x")
    assert (tmp_path / "startup_profile_boom.txt").exists()      # the report is still written


# ---- perf_tuning.begin_startup_boost ---------------------------------------------------------------------------

class _Cfg:
    def __init__(self, ms=0):
        self.switch_interval_ms = ms


def test_startup_boost_sets_short_interval_and_restores():
    import sys
    from core import perf_tuning
    before = sys.getswitchinterval()
    try:
        assert perf_tuning.begin_startup_boost(_Cfg(0), environ={}) is True
        assert abs(sys.getswitchinterval() - perf_tuning.STARTUP_SWITCH_INTERVAL_S) < 1e-9
        perf_tuning.apply_switch_interval(_Cfg(0), environ={})          # restores the default
        assert abs(sys.getswitchinterval() - before) < 1e-9
    finally:
        sys.setswitchinterval(before)


def test_startup_boost_respects_saved_setting_and_env():
    import sys
    from core import perf_tuning
    before = sys.getswitchinterval()
    try:
        assert perf_tuning.begin_startup_boost(_Cfg(2), environ={}) is False
        assert perf_tuning.begin_startup_boost(_Cfg(0), environ={"AXIOM_SWITCH_INTERVAL_MS": "1"}) is False
        assert abs(sys.getswitchinterval() - before) < 1e-9
    finally:
        sys.setswitchinterval(before)
