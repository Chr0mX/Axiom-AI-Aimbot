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
