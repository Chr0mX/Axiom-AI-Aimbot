"""Spawn helper child processes without re-running ``main.py``.

A ``spawn`` child on Windows first re-imports the parent's ``__main__`` script by path (as ``__mp_main__``).
``main.py`` does its whole start-up (logging banner, onnxruntime, splash + QApplication, GUI imports) at module
level, so every OCR/HUD child used to show a second splash and load the full GUI stack - the app looked like it
relaunched. The two detector children import their entry point by module name and set up their own ``sys.path``,
so they never need ``__main__``.

``install_light_spawn()`` wraps ``multiprocessing.spawn.get_preparation_data`` and drops the "re-import main"
entries, but only for processes whose name is in ``LIGHT_NAMES``; any other multiprocessing user is untouched.
Pure Python, no Qt or Windows dependency.
"""

from __future__ import annotations

import multiprocessing as mp
import multiprocessing.spawn as _spawn

LIGHT_NAMES = frozenset({"OCRProcess", "HUDProcess"})
_MAIN_KEYS = ("init_main_from_path", "init_main_from_name")

_installed = False


def install_light_spawn() -> None:
    """Idempotently patch ``get_preparation_data`` so LIGHT_NAMES children don't re-import ``__main__``."""
    global _installed
    if _installed:
        return
    original = _spawn.get_preparation_data

    def get_preparation_data(name):
        data = original(name)
        if name in LIGHT_NAMES:
            for key in _MAIN_KEYS:
                data.pop(key, None)
        return data

    get_preparation_data._axiom_light = True          # type: ignore[attr-defined]
    _spawn.get_preparation_data = get_preparation_data
    _installed = True


def light_context():
    """The ``spawn`` context with the light-spawn patch installed. Name the Process one of LIGHT_NAMES."""
    install_light_spawn()
    return mp.get_context("spawn")
