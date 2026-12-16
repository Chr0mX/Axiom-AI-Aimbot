"""Start the AI loop when a usable model appears after start-up (pure Python, no Qt/onnxruntime).

Capture (screen / UVC / NDI / UDP) is created *inside* the AI loop, so with no loadable model nothing runs at all:
the UDP receiver never binds, no preview, no FPS. Axiom no longer ships models (they come from the Model
Library), so a fresh install, or a ``model_path`` pointing at a file that is not there, used to stay dead until the
app was restarted after downloading one.

``AiAutoStarter.tick()`` is called about once a second. It starts the loop when

* it is not running (``config.Running`` is false) and no start is in flight,
* ``config.model_path`` resolves to an existing file, and
* that exact file (path, size, mtime) has not been tried yet.

The last rule is what keeps it from fighting the user: a failed start is not retried every second, and a loop the
user stopped on purpose (``note_stopped``) stays stopped until the selection changes. Picking, downloading or
copying in a model changes the key, which starts it.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Callable

logger = logging.getLogger(__name__)

NO_MODEL_MESSAGE = "No model installed. Open Model > Model Library, download one and select it."


def file_key(path: str | None):
    """(path, size, mtime_ns) of an existing file, else None."""
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (os.path.normcase(os.path.normpath(path)), st.st_size, st.st_mtime_ns)


class AiAutoStarter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_key = None
        self._starting = False

    def note_attempt(self, resolved_path: str | None) -> None:
        """The start-up (or any other) code is trying this model now; don't start it a second time."""
        with self._lock:
            self._last_key = file_key(resolved_path)

    def note_stopped(self, resolved_path: str | None) -> None:
        """The loop was stopped on purpose: stay stopped until the selected model changes."""
        self.note_attempt(resolved_path)

    def tick(self, config, resolve: Callable[[str], tuple], start: Callable[[str], object],
             can_start: Callable[[str], bool] | None = None) -> bool:
        """Start the loop if the rules above say so. Returns True when a start was launched."""
        if getattr(config, 'Running', False) or getattr(config, 'inference_paused', False):
            return False
        model_path = str(getattr(config, 'model_path', '') or '')
        resolved, _reason = resolve(model_path)
        key = file_key(resolved)
        if key is None:
            return False
        with self._lock:
            if self._starting or key == self._last_key:
                return False
        try:
            # A model that still needs a TensorRT build is not started here (the Convert tab builds it); it is not
            # remembered either, so it starts once the build has produced the engine.
            if can_start is not None and not can_start(resolved):
                return False
        except Exception:
            logger.debug("[AI autostart] can_start check failed", exc_info=True)
            return False
        with self._lock:
            self._last_key = key
        with self._lock:
            self._starting = True

        def _run() -> None:
            try:
                ok = start(model_path)
                if ok and getattr(config, 'model_load_error', '') == NO_MODEL_MESSAGE:
                    config.model_load_error = ""
                if not ok:
                    logger.warning("[AI autostart] could not start with %s", model_path)
            except Exception:
                logger.exception("[AI autostart] start failed")
            finally:
                with self._lock:
                    self._starting = False

        logger.info("[AI autostart] model available, starting AI loop: %s", model_path)
        threading.Thread(target=_run, name="ai-autostart", daemon=True).start()
        return True


AUTOSTART = AiAutoStarter()
