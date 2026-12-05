"""One place that adds DLL search directories, so each directory is registered once for the whole process.

main.py (before ORT is used) and core/session_utils.py (when it is imported) both used to register the same
NVIDIA / TensorRT wheel directories independently. That prepended every directory to PATH twice and called
``os.add_dll_directory`` twice per directory, and the handles were thrown away. Here a directory is
registered the first time it is seen and its handle is kept for the lifetime of the process.

Only duplicates created by registering the same directory twice are removed: a directory that is already on
PATH for another reason is still prepended, so DLL search precedence is unchanged.

Import-light on purpose (os, sys, threading): main.py imports this before onnxruntime.
"""
from __future__ import annotations

import os
import sys
import threading

_lock = threading.Lock()
# normcased absolute path -> handle from os.add_dll_directory (None when it was unavailable or refused)
_registered: dict[str, object | None] = {}


def add_dll_dir(path: str) -> bool:
    """Prepend ``path`` to PATH and register it with ``os.add_dll_directory`` (Windows only).

    Returns True when this call registered it, False when it was already registered, empty, or the platform
    is not Windows. Never raises: a failed registration must not stop start-up.
    """
    if not path or sys.platform != "win32":
        return False
    key = os.path.normcase(os.path.abspath(path))
    with _lock:
        if key in _registered:
            return False
        os.environ["PATH"] = f"{path};{os.environ.get('PATH', '')}"
        handle = None
        try:
            handle = os.add_dll_directory(path)
        except (AttributeError, OSError):
            pass
        _registered[key] = handle
        return True


def is_registered(path: str) -> bool:
    key = os.path.normcase(os.path.abspath(path))
    with _lock:
        return key in _registered


def registered_count() -> int:
    with _lock:
        return len(_registered)
