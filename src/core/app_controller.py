"""Shared application-logic boundary between the Qt GUI and any other client.

Sandbox note: `stop_ai_threads`/`pause_ai_inference`/`resume_ai_inference`/
`start_ai_threads` depend (transitively, via `.ai_loop`/`.auto_fire`/
`.session_utils`) on `win32api`/`onnxruntime`/`cv2`, none of which are
installed on non-Windows dev boxes — the same constraint CLAUDE.md already
documents for `ai_loop.py` itself. Those imports are deferred to inside each
function body (not at module top level) specifically so this module stays
importable — and `set_always_aim`/the module import itself stay testable —
on a machine without those packages; only actually *calling* the
thread-lifecycle functions requires them, exactly like calling into
`ai_loop.py` already does.

Every function here is plain: it takes `config` (and whatever else it
genuinely needs) as an explicit argument, never imports anything from `gui`/
PyQt6, and never touches a QWidget. A Qt slot and a web API route handler
are both expected to call the *same* function here rather than duplicating
"decide what to do" logic on each side — see CLAUDE.md's Web Control section
for the split this was extracted from (e.g. keys_page.py's
`_onAlwaysAimChanged` used to inline the `always_aim` write and the widget
refresh in one method; the write now lives here as `set_always_aim()`).

Threading model
---------------
`Config` itself has no lock (see config.py) — every existing single-field
read/write in this codebase (GUI slots, ai_loop.py, esp_server.py,
key_listener.py) is a raw, unsynchronized `getattr`/`setattr`, relying on
CPython's GIL to make one scalar assignment atomic. That's still correct
here and is *not* what `_multi_field_lock` below is for.

The one real risk is a *multi-field* command — writing more than one
`Config` attribute as a single logical unit — being observed half-applied
by a concurrent reader (ai_loop.py's per-frame poll, esp_server.py's
broadcast tick). `_multi_field_lock` guards exactly those functions, and
only those.

It is a **module-level** lock, not a `Config` attribute, deliberately:
`ConfigManager.preview_config_changes()` does `copy.deepcopy(config_instance)`
(see config_manager.py) to build a dry-run preview without touching the
real config, and `copy.deepcopy()` on a raw `threading.Lock` raises
`TypeError: cannot pickle '_thread.lock' object` — confirmed directly
(`copy.deepcopy` walks into every instance attribute, and a lock has no
`__deepcopy__`/`__reduce__` of its own). Since there is exactly one live
`Config` instance for the app's whole lifetime today (created once in
main.py, shared by reference into every GUI page and the AI loop), a
module-level lock here is equivalent in practice to a per-instance one,
without that landmine.
"""
from __future__ import annotations

import logging
import os
import queue
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING

from . import paths as _paths

from . import startup_timing as _startup_timing   # light (logging/os/threading/time); marks fire once per process

if TYPE_CHECKING:
    from .config import Config

logger = logging.getLogger(__name__)

# .../src/core/app_controller.py -> .../src/core -> .../src -> repo root.
# Mirrors main.py's own `project_root = os.path.dirname(src_dir)` derivation,
# just computed one directory deeper.
_this_dir = os.path.dirname(os.path.abspath(__file__))
_src_dir = os.path.dirname(_this_dir)
project_root = os.path.dirname(_src_dir)

# ---------------------------------------------------------------------------
# AI thread lifecycle — moved verbatim from main.py (start_ai_threads,
# stop_ai_threads, pause_ai_inference, resume_ai_inference, and the lock/
# handles they share). Behavior is unchanged; only the location moved, so
# that a web route can call these the same way main.py's own startup/
# shutdown code already does — previously nothing outside main.py could,
# since these lived as module-private functions there.
# ---------------------------------------------------------------------------

ai_thread: threading.Thread | None = None
auto_fire_thread: threading.Thread | None = None

# Serializes every read-check-join-reassign sequence that touches ai_thread/
# auto_fire_thread. Without it, a GUI "reload model" call (start_ai_threads)
# racing a concurrent stop_ai_threads() call (e.g. from an installer worker
# thread, or now a web-triggered stop) — or two rapid reloads — could
# interleave: one caller's join() could observe a thread object the other
# had already replaced, leaving a stale handle abandoned without ever being
# joined, or briefly running two inference threads at once. Held across the
# whole lifecycle transition (including model load in start_ai_threads)
# rather than split into smaller critical sections — these calls are
# infrequent, not hot-path code, so serializing the full transition is the
# correct trade.
_ai_threads_lock = threading.Lock()

# Guards multi-field Config "commands" only — see the module docstring.
_multi_field_lock = threading.Lock()

# Guards connect_makcu() against two overlapping connect attempts racing on
# the same port (e.g. a double-click, or the Qt GUI and a web client both
# clicking connect within the same ~1-2s handshake window) — MakcuMouse's
# own connect() has no such guard. Not needed for disconnect_makcu(): its
# teardown path is idempotent-safe to call repeatedly.
_makcu_connect_lock = threading.Lock()

# Guards the single global TensorRT-conversion job's shared state (below) —
# unlike every other module-level lock here, this one protects a plain dict
# read/written from two different threads (the background subprocess-runner
# thread appending log lines, and any number of concurrent status-poll
# callers reading them), not just a multi-field Config write.
_convert_lock = threading.Lock()
_convert_state: dict = {
    "running": False,
    "log": [],                 # the most recent lines only (see _CONVERT_LOG_MAX_LINES)
    "log_base": 0,             # absolute index of log[0]: cursors keep their meaning when old lines are dropped,
                               # and across builds (a new build continues where the previous one's numbering ended)
    "done": False,
    "success": None,
    "message": "",
    "model_path": "",
    "cancelled": False,
    "source": "",              # who started it: "web" (Web Control) or "local" (the Convert page)
    "fp16": True,
    "workspace_mb": 2048,
}
_convert_proc = None           # the running convert_to_engine.py subprocess (guarded by _convert_lock)
_CONVERT_LOG_MAX_LINES = 4000  # a build prints a few hundred lines; a verbose one used to grow without limit
_WORKSPACE_CHOICES_MB = (1024, 2048, 4096, 8192)


def stop_ai_threads(config: "Config", join_timeout: float = 3.0) -> None:
    """Stop AI inference and auto-fire threads without closing the application.

    Safe to call from the GUI (e.g. before a CUDA installer runs in a worker
    thread) or from a web control route. The UI remains responsive because
    this only touches background daemon threads.

    After this call:
    - config.Running is False
    - Both AI threads have been joined (or timed out)
    - The ONNX session held by the AI thread goes out of scope and will be
      garbage-collected, releasing its GPU/CPU resources.
    """
    from .session_utils import inference_controller as _inference_controller

    global ai_thread, auto_fire_thread

    config.Running = False
    config.ai_idle_reason = "AI stopped"
    _inference_controller.request_stop()
    try:      # a loop stopped on purpose must not be auto-started again (core/ai_autostart.py)
        from .ai_autostart import AUTOSTART
        AUTOSTART.note_stopped(resolve_model_path(getattr(config, 'model_path', ''))[0])
    except Exception:
        logger.debug("autostart note_stopped failed", exc_info=True)

    with _ai_threads_lock:
        if ai_thread is not None and ai_thread.is_alive():
            ai_thread.join(timeout=join_timeout)
            if ai_thread.is_alive():
                logger.warning("AI thread did not stop within %.1fs", join_timeout)

        if auto_fire_thread is not None and auto_fire_thread.is_alive():
            auto_fire_thread.join(timeout=join_timeout)

    _inference_controller.clear_stop()


def pause_ai_inference(config: "Config") -> None:
    """Pause AI inference cooperatively without stopping threads.

    The inference loop will sleep on its next iteration. Call
    resume_ai_inference() to continue. Prefer stop_ai_threads() when you
    need to release GPU resources (e.g. before a CUDA upgrade install).
    """
    from .session_utils import inference_controller as _inference_controller

    config.inference_paused = True
    _inference_controller.pause()


def resume_ai_inference(config: "Config") -> None:
    """Resume AI inference after a pause_ai_inference() call."""
    from .session_utils import inference_controller as _inference_controller

    config.inference_paused = False
    _inference_controller.resume()


def inside_folder(path: str, folder: str) -> bool:
    """True when ``path`` lies inside ``folder``. Purely lexical (no filesystem access): a network path such as
    ``\\\\host\\share\\m.onnx`` is judged without Windows contacting that host."""
    try:
        a = os.path.normcase(os.path.normpath(os.path.abspath(path)))
        b = os.path.normcase(os.path.normpath(os.path.abspath(folder)))
        return os.path.commonpath([a, b]) == b
    except ValueError:                             # another drive
        return False


def resolve_model_path(model_path: str, confine: bool = False) -> tuple[str | None, str | None]:
    """Validate + resolve a model path exactly like start_ai_threads()'s own
    pre-flight checks: must end in .onnx, must exist once resolved relative
    to project_root.

    Pure os.path logic — no onnxruntime/win32api import — so unlike
    start_ai_threads() itself, this is fully unit-testable without any
    faking. Shared by start_ai_threads() and request_model_change() so both
    callers apply the identical validation.

    ``confine=True`` (used for every path that comes from a web request) accepts only files inside ``<Axiom>/Model``.
    Without it a token holder could point the model loader, the TensorRT builder or the model inspector at any
    ONNX file on the machine, or at a network path (Windows would then send the PC's credentials to that host).
    The check runs before the file is touched.

    Returns:
        (absolute_path, None) on success, or (None, reason) on failure,
        where reason is one of "no_model_path" / "invalid_model_path" /
        "outside_model_folder" / "not_found".
    """
    if not model_path:
        return None, "no_model_path"
    # Accept .onnx / .ONNX / mixed case — endswith('.onnx') alone rejects
    # uppercase extensions that still load fine under ORT.
    if not str(model_path).lower().endswith('.onnx'):
        return None, "invalid_model_path"
    resolved = model_path if os.path.isabs(model_path) else os.path.join(project_root, model_path)
    # config.model_path is stored portable ("Model/x.onnx"); without this the
    # result mixes separators on Windows and never string-compares equal to
    # the same path built any other way.
    resolved = os.path.normpath(resolved)
    if confine and not inside_folder(resolved, os.path.join(project_root, "Model")):
        return None, "outside_model_folder"
    if not os.path.exists(resolved):
        return None, "not_found"
    return resolved, None


def list_models() -> list[str]:
    """Sorted list of .onnx basenames in Model/.

    Mirrors model_page.py's _refreshModelList() listing logic
    conceptually — reimplemented here rather than imported, since
    model_page.py is a GUI file this module must not depend on, and
    per CLAUDE.md's Web Control section model_page.py itself stays
    untouched (same precedent as MAKCU/request_model_change).

    Case-insensitive on the extension so ``.ONNX`` files appear on
    case-sensitive filesystems (Linux), matching what the desktop Model
    page lists after the same fix.
    """
    model_dir = os.path.join(project_root, "Model")
    if not os.path.exists(model_dir):
        return []
    return sorted(
        name for name in os.listdir(model_dir)
        if name.lower().endswith(".onnx")
        and os.path.isfile(os.path.join(model_dir, name))
    )


def get_model_cache_status(config: "Config") -> dict:
    """Per-model TensorRT-engine-cached status for every name list_models()
    returns, plus whether TensorRT is the active backend right now.

    Mirrors model_page.py's own _computeEngineCacheStatus()/
    _isTensorRtActive() exactly (same session_utils functions, same
    "only meaningful while TensorRT is actually the effective backend"
    condition) so the web client's Model panel can show the identical
    ✓/⬇ badge instead of a plain filename list. Deferred import — same
    reasoning as every other session_utils use in this module.
    """
    from .session_utils import find_trt_engine_cache, effective_first_provider

    names = list_models()
    fp16 = bool(getattr(config, "trt_fp16_enabled", False))
    cached = {name: find_trt_engine_cache(name, fp16=fp16) is not None for name in names}
    cached_fp16 = {name: find_trt_engine_cache(name, fp16=True) is not None for name in names}
    cached_fp32 = {name: find_trt_engine_cache(name, fp16=False) is not None for name in names}
    try:
        trt_active = effective_first_provider(config) == "TensorrtExecutionProvider"
    except Exception:
        trt_active = False
    return {
        "cached": cached,
        "cached_fp16": cached_fp16,
        "cached_fp32": cached_fp32,
        "trt_active": trt_active,
    }


_REASON_TEXT = {
    "no_model_path": "no model selected. Open Model > Model Library",
    "invalid_model_path": "the selected file is not an .onnx model",
    "not_found": "no model installed. Open Model > Model Library, download one and select it",
}


def start_ai_threads(
    config: "Config",
    overlay_boxes_queue: queue.Queue,
    overlay_confidences_queue: queue.Queue,
    auto_fire_boxes_queue: queue.Queue,
    model_path: str,
) -> bool:
    """Load a model and start/restart the AI inference + auto-fire threads (see ``_start_ai_threads_impl``).

    Wraps it so the idle capture feed (core/idle_capture.py) lets go of the source before the loop opens its own, and
    so a failed start leaves the reason (``config.ai_idle_reason``) that the preview banner and Web Control show.
    """
    from .idle_capture import IDLE
    IDLE.suspend()
    try:
        ok = _start_ai_threads_impl(config, overlay_boxes_queue, overlay_confidences_queue,
                                    auto_fire_boxes_queue, model_path)
        if ok:
            config.ai_idle_reason = ""
        else:
            _resolved, why = resolve_model_path(model_path)
            config.ai_idle_reason = "AI off: " + _REASON_TEXT.get(why or "", "the model could not be loaded (see the log)")
        return ok
    finally:
        IDLE.resume()


def _start_ai_threads_impl(
    config: "Config",
    overlay_boxes_queue: queue.Queue,
    overlay_confidences_queue: queue.Queue,
    auto_fire_boxes_queue: queue.Queue,
    model_path: str,
) -> bool:
    """Load a model and start/restart the AI inference + auto-fire threads.

    Args:
        config: the live Config instance.
        overlay_boxes_queue / overlay_confidences_queue: feed the in-game
            overlay's detection-box rendering.
        auto_fire_boxes_queue: feeds auto_fire_loop.
        model_path: path to a .onnx model, absolute or relative to the
            project root.

    Returns:
        True if the threads started successfully.
    """
    from .session_utils import build_provider_list, optimize_onnx_session
    from .ai_loop import ai_logic_loop
    from .auto_fire import auto_fire_loop

    global ai_thread, auto_fire_thread

    with _ai_threads_lock:
        # Stop any existing threads first.
        if ai_thread is not None and ai_thread.is_alive():
            config.Running = False
            ai_thread.join(timeout=3.0)
            if auto_fire_thread is not None and auto_fire_thread.is_alive():
                auto_fire_thread.join(timeout=3.0)
            if ai_thread.is_alive():
                logger.warning("AI thread did not stop within 3s — continuing anyway")

        resolved_path, reason = resolve_model_path(model_path)
        if resolved_path is None:
            logger.error("Cannot start AI threads (%s): %s", reason, model_path)
            return False
        model_path = resolved_path

        model = None
        try:
            import onnxruntime as ort

            providers = build_provider_list(config)
            logger.info("Attempting to load ONNX providers: %s", providers)

            session_options = optimize_onnx_session(config)
            if session_options:
                model = ort.InferenceSession(model_path, providers=providers, sess_options=session_options)
            else:
                model = ort.InferenceSession(model_path, providers=providers)

            _startup_timing.mark_once("AI session created")
            actual_providers = model.get_providers()
            if actual_providers:
                config.current_provider = actual_providers[0]
                logger.info("Model loaded using provider: %s", actual_providers[0])

                requested_backend = getattr(config, "inference_backend", "auto")
                if requested_backend == "cuda" and config.current_provider != "CUDAExecutionProvider":
                    logger.warning(
                        "CUDA backend requested but actual provider is %s. Check "
                        "onnxruntime-gpu / NVIDIA driver / CUDA-cuDNN compatibility.",
                        config.current_provider,
                    )
            else:
                logger.warning("Could not determine active provider")
                config.current_provider = providers[0] if providers else 'CPUExecutionProvider'
        except Exception as e:
            logger.error("Failed to load ONNX model: %s", e)
            logger.error("Check that the matching ONNX Runtime backend (CUDA/DirectML/CPU) is installed")
            return False

        # Set only once the session has actually loaded successfully — every
        # earlier return above leaves config.Running at whatever it already
        # was (almost always False), instead of the previous behavior of
        # setting it True up front and leaving it wrong on any failure path.
        config.Running = True

        ai_thread = threading.Thread(
            target=ai_logic_loop,
            args=(config, model, 'onnx', overlay_boxes_queue, overlay_confidences_queue, auto_fire_boxes_queue),
            daemon=True,
        )
        auto_fire_thread = threading.Thread(
            target=auto_fire_loop,
            args=(config, auto_fire_boxes_queue),
            daemon=True,
        )

        ai_thread.start()
        auto_fire_thread.start()
        _startup_timing.mark_once("AI threads started")
        return True


# ---------------------------------------------------------------------------
# Single-field toggles that already have a real GUI control — exposed here
# unchanged in effect, just callable from anywhere (a web route included)
# instead of only from a Qt slot.
# ---------------------------------------------------------------------------

def set_always_aim(config: "Config", enabled: bool) -> None:
    """Enable/disable `always_aim` (callable from a Qt slot or a web route alike).

    It used to also force `idle_detect_enabled` off and never restore it, silently
    discarding the user's own "When Not Aiming" choice. That coupling is not needed:
    ai_loop already ignores the reduced detection rate while Always Aim is active
    (core/detect_mode.py), so now this is a plain write. It still takes
    `_multi_field_lock` so a concurrent multi-field command (request_model_change)
    never observes a half-applied state.
    """
    with _multi_field_lock:
        config.always_aim = bool(enabled)


# ---------------------------------------------------------------------------
# MAKCU device connect/disconnect — thin wrappers around already GUI-free
# win_utils.makcu_mouse functions, so a web route and keys_page.py's own
# Connect/Disconnect button share the exact same config-read/guard logic.
# ---------------------------------------------------------------------------

def connect_makcu(config: "Config") -> bool:
    """Connect to the MAKCU device using the configured transport.

    Serial reads `config.makcu_com_port`/`config.makcu_baud_rate`. UDP
    (`config.makcu_connection == "udp"`) reads `makcu_udp_host` /
    `makcu_udp_port` and calls `connect_makcu_udp`. A web caller has no
    combo boxes to read them from the way `keys_page.py`'s own
    `_onMakcuConnectToggle` does, so this is the one place both callers
    can share the same already-persisted values.

    `win_utils.makcu_mouse.connect_makcu()` is already GUI-free and
    documented as safe to call off the GUI thread (its own lock is never
    held across a sleep) — this wrapper exists only to own the config-read
    and the empty-port/host guard, and to serialize concurrent connect
    attempts via `_makcu_connect_lock`, not to add any new hardware logic.
    """
    # A manual connect re-enables the GUI's auto-connect/background retry.
    config.makcu_user_disconnected = False
    connection = str(getattr(config, "makcu_connection", "serial") or "serial")
    if connection == "udp":
        host = str(getattr(config, "makcu_udp_host", "") or "").strip()
        if not host:
            logger.warning("[MAKCU] UDP connect requested with no host configured")
            return False
        try:
            port = int(getattr(config, "makcu_udp_port", 8080) or 8080)
        except (TypeError, ValueError):
            port = 8080
        with _makcu_connect_lock:
            try:
                from win_utils.makcu_mouse import connect_makcu_udp as _connect_udp
            except ImportError:
                logger.error("[MAKCU] win_utils.makcu_mouse not importable")
                return False
            return bool(_connect_udp(host, port))

    com_port = str(getattr(config, "makcu_com_port", "") or "")
    baud = int(getattr(config, "makcu_baud_rate", 4_000_000) or 4_000_000)

    with _makcu_connect_lock:
        if not com_port:
            # No port chosen: probe the physical MAKCU and any virtual COM port the MAKCU Toolkit offers in
            # Forwarding mode (any COM number), the same automatic connect the Keys & HW page runs.
            try:
                from win_utils.makcu_mouse import connect_makcu_auto as _connect_auto
            except ImportError:
                logger.error("[MAKCU] win_utils.makcu_mouse not importable")
                return False
            ok = bool(_connect_auto(""))
            if ok:
                _remember_connected_port(config)
            return ok
        try:
            from win_utils.makcu_mouse import connect_makcu as _connect_makcu
        except ImportError:
            logger.error("[MAKCU] win_utils.makcu_mouse not importable")
            return False
        return bool(_connect_makcu(com_port, baud))


def _remember_connected_port(config: "Config") -> None:
    """After an automatic connect, keep the port that answered so the next start tries it first."""
    try:
        from win_utils.makcu_mouse import makcu_connection_info
        info = makcu_connection_info()
        if info.get("transport") == "serial" and info.get("port"):
            config.makcu_com_port = str(info["port"])
    except Exception:      # noqa: BLE001 - remembering the port is a convenience
        logger.debug("[MAKCU] could not read the connected port", exc_info=True)


def save_debug_snapshot(config: "Config") -> dict:
    """Write one visual-debug snapshot (config subset, viewport/DPI, raw inputs, transformed coordinates, filter
    decisions) to ``user/debug_snapshots/`` and return its path. Read-only: nothing live is touched."""
    from . import visual_debug
    try:
        return {"ok": True, "path": visual_debug.save_snapshot(config)}
    except OSError as exc:
        logger.warning("[Debug] Could not write the visual-debug snapshot: %s", exc)
        return {"ok": False, "reason": "write_failed", "detail": str(exc)}


def makcu_connect_error() -> str:
    """Why the last MAKCU connect failed, as a sentence ('' when unknown or win_utils is unavailable)."""
    try:
        from win_utils.makcu_mouse import makcu_last_error
        return str(makcu_last_error() or "")
    except Exception:      # noqa: BLE001
        return ""


def disconnect_makcu(config: "Config") -> None:
    """Disconnect the MAKCU device, if connected.

    Sets the runtime-only `config.makcu_user_disconnected`, so the GUI's
    auto-connect and background retry leave the device disconnected until
    a manual connect (either here or the Keys & HW button) clears it.
    """
    config.makcu_user_disconnected = True
    try:
        from win_utils.makcu_mouse import disconnect_makcu as _disconnect_makcu
    except ImportError:
        logger.error("[MAKCU] win_utils.makcu_mouse not importable")
        return
    _disconnect_makcu()


# ---------------------------------------------------------------------------
# ViGEm Network — remote virtual Xbox via TCP
# ---------------------------------------------------------------------------

def connect_vigem_network(config: "Config") -> dict:
    host = getattr(config, 'vigem_net_host', '').strip()
    port = getattr(config, 'vigem_net_port', 5555)
    token = getattr(config, 'vigem_net_token', '')
    if not host:
        return {"ok": False, "reason": "no_host"}
    if not token:
        return {"ok": False, "reason": "no_token"}
    try:
        from win_utils.vigem_network import connect_vigem_network as _connect
    except ImportError:
        logger.error("[VigemNet] win_utils.vigem_network not importable")
        return {"ok": False, "reason": "import_error"}
    ok = _connect(host, port, token, config)
    return {"ok": ok, "reason": "" if ok else "connect_failed"}


def disconnect_vigem_network(config: "Config") -> dict:
    try:
        from win_utils.vigem_network import disconnect_vigem_network as _disconnect
    except ImportError:
        logger.error("[VigemNet] win_utils.vigem_network not importable")
        return {"ok": False, "reason": "import_error"}
    _disconnect()
    return {"ok": True}


def is_vigem_network_connected() -> bool:
    try:
        from win_utils.vigem_network import is_vigem_network_connected as _is_connected
        return _is_connected()
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Model/provider switching — mirrors model_page.py's own decide logic
# (needs_trt_build(), the DirectML-crossing restart condition) with none of
# its GUI rendering: a web route can't switch tabs, show a progress bar, or
# restart the process, so both cases are refused outright here instead of
# handled the way the GUI handles them. model_page.py itself is untouched
# — same precedent as MAKCU, whose GUI button still calls
# win_utils.makcu_mouse directly rather than through this module.
# ---------------------------------------------------------------------------

# Mirrors config.py's _validate_inference_backend()'s own tuple exactly
# (config.py:983) — duplicated rather than imported, matching this
# module's existing tolerance for small duplicated constants (e.g.
# esp_server.py/web_control_server.py each keeping their own _lan_ip()).
_VALID_INFERENCE_BACKENDS = ("auto", "tensorrt", "cuda", "directml", "cpu")


def request_model_change(
    config: "Config",
    model_path: str,
    inference_backend: str | None = None,
    fp16: bool | None = None,
) -> dict:
    """Decide whether a model/backend switch can be applied right now.

    Returns a plain dict (not a bare bool/None like this module's other
    functions) because there's a real 4-way outcome space here — funneling
    that through a bool would just force the route to re-derive which
    reason applies by duplicating the same branching a second time. It's
    still exactly as Qt/HTTP-agnostic as everything else here: a dict of
    primitives, nothing FastAPI-specific touches it.

    - {"ok": True, "model_path": ..., "inference_backend": ...,
       "applied_live": bool} on success — config was written. If AI threads
       are currently running, ai_loop.py's own per-frame
       _try_hot_swap_model() picks this up on its very next iteration
       (applied_live=True); otherwise it only takes effect on the next
       start_ai_threads() call (applied_live=False).
    - {"ok": False, "reason": "no_model_path"|"invalid_model_path"|
       "not_found"|"invalid_backend"|"needs_restart"|"needs_conversion"}
       on refusal — config is left completely untouched.

    The "needs_restart"/"needs_conversion" refusals are the whole point of
    this function existing separately from model_page.py's own
    _onModelChanged()/_onInferenceBackendChanged(): those GUI methods
    handle exactly these two cases by switching tabs / kicking off a
    background build with a progress bar / restarting the app — none of
    which a headless web route can do. CLAUDE.md's ONNX/TensorRT section
    explains why the TensorRT build in particular must never run inline
    (a synchronous 1-5 minute call that would freeze this whole request).
    """
    resolved_path, reason = resolve_model_path(model_path, confine=True)
    if resolved_path is None:
        return {"ok": False, "reason": reason}

    current_backend = str(getattr(config, "inference_backend", "auto"))
    requested_backend = inference_backend if inference_backend is not None else current_backend
    if requested_backend not in _VALID_INFERENCE_BACKENDS:
        return {"ok": False, "reason": "invalid_backend"}

    # Mirrors model_page.py's _onInferenceBackendChanged() restart condition
    # in spirit, but stricter: that GUI condition fires whenever either side
    # of the comparison is "directml" at all (selected == "directml" or
    # prev == "directml"), with no requirement that they actually differ —
    # harmless there only because Qt's currentTextChanged doesn't fire on
    # an unchanged combo value. A web route has no such implicit guard, so
    # this requires an actual crossing, or a same-backend model-only switch
    # while already on DirectML would be wrongly refused.
    if requested_backend != current_backend and "directml" in (requested_backend, current_backend):
        return {"ok": False, "reason": "needs_restart"}

    from .session_utils import needs_trt_build  # deferred — same reason as every other heavy import in this module
    from .config import snapshot_copy

    with _multi_field_lock:
        # Simulate the requested backend against a throwaway copy rather
        # than the real config, so needs_trt_build() evaluates what WOULD
        # happen without ever mutating live state until we know it's safe
        # — same technique ConfigManager.preview_config_changes() already
        # uses on this exact Config class (see that method's own docstring
        # for why copy.deepcopy(config) is safe here: no lock lives on
        # Config itself; snapshot_copy() retries the rare "dictionary changed size" of a live instance).
        preview = snapshot_copy(config)
        preview.inference_backend = requested_backend
        if fp16 is not None:
            preview.trt_fp16_enabled = bool(fp16)
        if needs_trt_build(preview, resolved_path):
            return {"ok": False, "reason": "needs_conversion"}

        config.model_path = model_path
        config.inference_backend = requested_backend
        if fp16 is not None:
            config.trt_fp16_enabled = bool(fp16)

    return {
        "ok": True,
        "model_path": config.model_path,
        "inference_backend": config.inference_backend,
        "applied_live": bool(getattr(config, "Running", False)),
    }


_RESTART_DELAY_SECONDS = 5.0

# Single-flight guard for restart_axiom(): the monotonic time the scheduled restart fires, None while nothing is
# scheduled. Without it a double click, or two browser tabs answering the confirm dialog, spawned one new Axiom
# process per request (measured: 2 requests -> 2 new processes and 2 hard exits).
_restart_lock = threading.Lock()
_restart_due: float | None = None


def _exit_process() -> None:  # pragma: no cover - a real process exit isn't meaningfully testable
    """The actual hard-exit call, split into its own function purely so
    tests can monkeypatch just this one line rather than the stdlib's
    os._exit globally."""
    os._exit(0)


# main.py registers a thread-safe "ask Qt to quit" callable here. A restart then ends the process the way the
# Qt app's own restart does (QApplication.quit() -> aboutToQuit -> main._shutdown), instead of os._exit(0), which
# skipped the shutdown: the MAKCU / UVC devices were never released and nothing was saved after the last autosave.
_quit_handler = None
_GRACEFUL_EXIT_GRACE_S = 25.0     # then the old process is killed anyway; the new one is waiting for its lock


def set_quit_handler(handler) -> None:
    """Register ``handler()`` - callable from any thread - that makes the application quit gracefully."""
    global _quit_handler
    _quit_handler = handler


def _exit_for_restart() -> None:
    """End this process after a restart has started the new one: gracefully when a quit handler is registered,
    with a watchdog that falls back to the hard exit if the shutdown hangs."""
    handler = _quit_handler
    if handler is None:
        _exit_process()
        return
    try:
        handler()
    except Exception:
        logger.warning("[Restart] the GUI quit request failed; exiting directly", exc_info=True)
        _exit_process()
        return
    watchdog = threading.Timer(_GRACEFUL_EXIT_GRACE_S, _exit_process)
    watchdog.daemon = True
    watchdog.start()


def restart_axiom(config: "Config", delay_seconds: float = _RESTART_DELAY_SECONDS) -> dict:
    """Restarts the whole Axiom process — the same mechanism
    model_page.py's own _restartApp() uses (called from its
    _startRestartCountdown()/_onRestartTick() when crossing to/from
    DirectML locally): save config, spawn a fresh process with the same
    executable + argv, then hard-exit this one. Web control's version of
    that same DirectML-crossing restart, just triggered remotely instead
    of from a local countdown InfoBar.

    This is a real, unattended, irreversible process restart — only ever
    call it after the caller has already gotten an explicit human
    confirmation (the web client's own confirm dialog); nothing here asks
    again. It also tears down this very web-control server, same as
    exiting the app any other way — the new process's own normal startup
    brings it back up on its own once it re-reads
    config.web_control_enabled, so nothing further needs to be arranged
    here.

    Delayed on a background thread so this function — and the {"ok": True}
    response reporting it — can return to the caller (and that response
    can actually reach the client over the socket) before the process
    exits; an immediate exit would instead look like a connection reset,
    indistinguishable from a real failure.

    Single-flight: while a restart is already scheduled, further calls change
    nothing and answer ``{"ok": True, "restarting_in": <seconds left>,
    "already_scheduled": True}`` — the restart they asked for is coming, and a
    second one would start a second Axiom process.
    """
    global _restart_due
    with _restart_lock:
        if _restart_due is not None:
            left = max(0.0, _restart_due - time.monotonic())
            return {"ok": True, "restarting_in": round(left, 2), "already_scheduled": True}
        _restart_due = time.monotonic() + float(delay_seconds)

    def _do_restart():
        global _restart_due
        time.sleep(delay_seconds)
        try:
            from core.config import save_config
            if save_config(config) is False:
                logger.warning("[Restart] config.json could not be saved; the new process starts from the "
                               "last saved settings")
        except Exception:
            logger.warning("[Restart] saving config.json before the restart failed", exc_info=True)
        try:
            from .single_instance import ENV_RESTART
            # The new process starts while this one is still shutting down: it is told to wait for this one's
            # instance lock (core/single_instance.py) instead of treating it as a second copy.
            subprocess.Popen([sys.executable] + sys.argv, env={**os.environ, ENV_RESTART: "1"})
        except Exception:
            # No new process: stay up (exiting now would leave nothing running) and allow another attempt.
            logger.error("[Restart] could not start the new Axiom process; staying up", exc_info=True)
            with _restart_lock:
                _restart_due = None
            return
        _exit_for_restart()

    try:
        threading.Thread(target=_do_restart, daemon=True, name="webcontrol-restart").start()
    except BaseException:
        with _restart_lock:
            _restart_due = None
        raise
    return {"ok": True, "restarting_in": delay_seconds}


def confirm_model_change_with_restart(
    config: "Config",
    model_path: str,
    inference_backend: str | None = None,
    fp16: bool | None = None,
) -> dict:
    """The confirmed-restart counterpart to request_model_change(): call
    this only after that function has already refused the identical
    model_path/inference_backend with {"reason": "needs_restart"} AND the
    caller's own human has explicitly confirmed the restart (a
    window.confirm()-style dialog on the web client) — this function does
    not ask again, it just does it.

    request_model_change() leaves config completely untouched on a
    needs_restart refusal (restarting into the OLD config would be
    pointless), so this applies the pending model_path/inference_backend
    directly — bypassing that refusal, since accepting the restart is
    exactly what confirming means — then calls restart_axiom(). Still
    refuses outright (config untouched, no restart scheduled) for a
    genuinely bad model_path/backend, the same not_found/
    invalid_model_path/invalid_backend reasons resolve_model_path() and
    the backend-choice check would give — a confirmed restart is never a
    license to restart into a broken configuration.
    """
    resolved_path, reason = resolve_model_path(model_path, confine=True)
    if resolved_path is None:
        return {"ok": False, "reason": reason}

    if inference_backend is not None and inference_backend not in _VALID_INFERENCE_BACKENDS:
        return {"ok": False, "reason": "invalid_backend"}

    with _multi_field_lock:
        config.model_path = model_path
        if inference_backend is not None:
            config.inference_backend = inference_backend
        if fp16 is not None:
            config.trt_fp16_enabled = bool(fp16)

    return restart_axiom(config)


def set_web_esp_enabled(config: "Config", enabled: bool) -> bool:
    """Enable/disable the Web ESP overlay server, mirroring
    visuals_page.py's _onWebEspEnableChanged(): writes config.web_esp_enabled
    AND starts/stops the actual esp_server live, so the toggle takes effect
    immediately instead of only on the next app launch. Deliberately not a
    plain generic-schema field for this reason — see web_control_settings.py's
    _SCHEMA["visuals"] comment.

    Returns whether the server is running after this call.
    """
    from core import esp_server

    config.web_esp_enabled = bool(enabled)
    if enabled:
        esp_server.start(config)
        if not esp_server.is_running():
            # It did not come up (port taken, ...). The switch must not stay on over a server that is not there:
            # the saved flag would also retry (and fail) at every launch. web_esp_last_error() says why.
            config.web_esp_enabled = False
    else:
        esp_server.stop()
    return esp_server.is_running()


def web_esp_last_error() -> str:
    """Why the last Web ESP start failed, as a sentence ('' when it did not)."""
    try:
        from core import esp_server
        return str(getattr(esp_server, "last_error", lambda: "")() or "")
    except Exception:      # noqa: BLE001 - a diagnostic string must never raise
        return ""


def restart_web_esp_if_running(config: "Config") -> bool:
    """Mirrors visuals_page.py's _restartWebEspIfRunning(): Web ESP binds its
    HTTP/WS sockets once in esp_server.start(), so changing a port field
    while it's already running doesn't rebind on its own — this restarts it
    on the (already-written) new ports. A no-op if not currently running.

    Returns whether the server is running after this call.
    """
    from core import esp_server

    if esp_server.is_running():
        esp_server.stop()
        esp_server.start(config)
        if not esp_server.is_running():
            config.web_esp_enabled = False      # the new port could not be opened: same rule as set_web_esp_enabled()
    return esp_server.is_running()


def start_conversion(config: "Config", model_path: str, fp16: bool = True, workspace_mb: int = 2048,
                     source: str = "web") -> dict:
    """Start a background TensorRT engine build for `model_path`, mirroring
    convert_page.py's _ConvertWorker/_onConvert(): same convert_to_engine.py
    subprocess invocation (same --workspace/--no-fp16/--engine-prefix args,
    same python_exe resolution), but driven by a plain threading.Thread
    instead of a QThread, so a web route can start/poll it with no Qt
    dependency. Only one conversion can run at a time — the Qt page enforces
    this too (_onConvert() no-ops if self._worker.isRunning()).

    A build is a genuine 1-5 minute *subprocess*, so this returns
    immediately ({"ok": True}) once the background thread is launched; the
    caller polls get_conversion_status() for progress/completion, same
    "don't block the caller on a long-running job" shape as ai_start's own
    background thread.

    Returns {"ok": False, "reason": "already_running"} if a build is already
    in progress, or the same not_found/invalid_model_path/no_model_path
    reasons resolve_model_path() would give for a bad model_path.
    """
    with _convert_lock:       # cheap early answer, before any validation work (also re-checked when claiming below)
        if _convert_state["running"]:
            return {"ok": False, "reason": "already_running"}

    # A path that arrived in a web request must be inside Model/; the Convert page's Browse button (source "local")
    # may pick any ONNX file, as before.
    resolved_path, reason = resolve_model_path(model_path, confine=(source != "local"))
    if resolved_path is None:
        return {"ok": False, "reason": reason}

    try:
        workspace_mb = int(workspace_mb)
    except (TypeError, ValueError):
        workspace_mb = 2048
    if workspace_mb not in _WORKSPACE_CHOICES_MB:
        # Mirrors ConvertPage._onConvert()'s own graceful fallback on a bad
        # combo value — the web client's workspace select only ever offers
        # these same four choices, so this is a defensive default, not a
        # validation error worth rejecting the whole request over.
        workspace_mb = 2048

    cache_dir = os.path.join(project_root, "trt_cache")
    os.makedirs(cache_dir, exist_ok=True)

    # Claim the single build slot. The check at the top and this claim used to be two separate lock
    # blocks, so two requests arriving together both passed the check and both started a TensorRT
    # build (202 of 300 simultaneous pairs in a test); testing and setting `running` in one block
    # makes exactly one of them win and the other answer already_running.
    with _convert_lock:
        if _convert_state["running"]:
            return {"ok": False, "reason": "already_running"}
        _convert_state.update(
            running=True, log=[], done=False, success=None, message="",
            model_path=resolved_path, cancelled=False, source=str(source), fp16=bool(fp16),
            workspace_mb=workspace_mb,
            log_base=_convert_state.get("log_base", 0) + len(_convert_state.get("log", [])),
        )

    # Mirrors _onConvert()'s own `self._config.inference_paused = True` —
    # pause_ai_inference()/resume_ai_inference() themselves stay unwired
    # (see this module's docstring precedent), this is a direct flag write
    # exactly like the Qt page already does, not a call through those.
    config.inference_paused = True

    thread = threading.Thread(
        target=_run_conversion_worker,
        args=(config, resolved_path, cache_dir, bool(fp16), workspace_mb),
        daemon=True,
        name="webcontrol-convert",
    )
    try:
        thread.start()
    except BaseException:
        # The worker never ran, so nothing would ever clear the claim or un-pause inference.
        config.inference_paused = False
        with _convert_lock:
            _convert_state.update(running=False, done=True, success=False,
                                  message="could not start the build thread")
        raise
    return {"ok": True}


def _run_conversion_worker(config: "Config", onnx_path: str, cache_dir: str, fp16: bool, workspace_mb: int) -> None:
    """Runs on its own background thread — never call directly from a
    request handler. Streams convert_to_engine.py's stdout/stderr line by
    line into _convert_state["log"] under _convert_lock, exactly like
    _ConvertWorker.run()'s logLine signal does for the Qt log view."""
    global _convert_proc
    model_stem = os.path.splitext(os.path.basename(onnx_path))[0]
    # The embedded interpreter is <Axiom>/src/python/python.exe; this used to look in <Axiom>/python/ (which does not
    # exist), so the build only ran with the right interpreter because sys.executable happens to be the same one.
    python_exe = _paths.embedded_python()
    script_path = os.path.join(_src_dir, "core", "convert_to_engine.py")

    cmd = [
        python_exe, "-u", script_path,
        "--model", onnx_path,
        "--output", cache_dir,
        "--workspace", str(workspace_mb),
        "--method", "ort",
        "--engine-prefix", model_stem,
    ]
    if not fp16:
        cmd.append("--no-fp16")

    success = False
    message = ""
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        with _convert_lock:
            _convert_proc = proc
            cancel_requested = bool(_convert_state.get("cancelled"))
        if cancel_requested:                       # Cancel was pressed before the process existed
            _terminate_process(proc)
        for line in proc.stdout:
            _append_convert_log(line.rstrip())
        proc.wait()
        with _convert_lock:
            cancelled = bool(_convert_state.get("cancelled"))
        if cancelled:
            message = "Cancelled."
        elif proc.returncode == 0:
            success = True
            message = cache_dir
        else:
            message = f"Process exited with code {proc.returncode} — see log above."
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
    finally:
        with _convert_lock:
            _convert_proc = None
        config.inference_paused = False
        if success:
            # Mirrors _onConvertFinished()'s success branch: point the
            # running app at the model we just built an engine for, so
            # ai_loop.py's hot-swap (now a near-instant cache hit) picks it
            # up without the operator having to reselect it, and persist it
            # the same "Model/x.onnx" relative form model_page.py uses so
            # config.json/presets stay portable across machines.
            config.trt_fp16_enabled = fp16
            model_dir = os.path.normcase(os.path.normpath(os.path.join(project_root, "Model")))
            converted = onnx_path
            conv_dir = os.path.normcase(os.path.normpath(os.path.dirname(converted)))
            if os.path.isabs(converted) and conv_dir == model_dir:
                converted = "Model/" + os.path.basename(converted)
            elif not os.path.isabs(converted):
                converted = converted.replace("\\", "/")
            config.model_path = converted
            try:
                from core.config import save_config
                if save_config(config) is False:
                    logger.warning("[Convert] the engine was built, but config.json could not be saved; the model "
                                   "selection may not survive a restart")
            except Exception:
                logger.warning("[Convert] saving config.json after the build failed", exc_info=True)
        else:
            # Same as ConvertPage._onConvertFinished()'s failure branch: the
            # selection was already written to config.model_path, so roll it
            # back to the model the inference loop is actually running.
            from core.model_selection import rollback_failed_selection
            restored = rollback_failed_selection(config, onnx_path, project_root)
            if restored:
                message += f" Reverted selection to the running model: {os.path.basename(restored)}."
        with _convert_lock:
            _convert_state.update(running=False, done=True, success=success, message=message)


def _append_convert_log(line: str) -> None:
    """Add one line to the build log, keeping only the newest _CONVERT_LOG_MAX_LINES (cursors stay absolute)."""
    with _convert_lock:
        log = _convert_state["log"]
        log.append(line)
        extra = len(log) - _CONVERT_LOG_MAX_LINES
        if extra > 0:
            del log[:extra]
            _convert_state["log_base"] = _convert_state.get("log_base", 0) + extra


def _terminate_process(proc) -> None:
    """Stop a build subprocess: terminate now, kill if it is still there five seconds later."""
    try:
        proc.terminate()
    except Exception:                              # noqa: BLE001 - already gone
        return

    def _kill_if_alive() -> None:
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:                          # noqa: BLE001
            pass
    timer = threading.Timer(5.0, _kill_if_alive)
    timer.daemon = True
    timer.start()


def cancel_conversion() -> dict:
    """Stop the running TensorRT build (from the Convert page's Cancel button or POST /api/control/convert_cancel).

    The build thread notices, reports ``success: False`` with the message "Cancelled." and restores the model
    selection to the one that is running, exactly as for a failed build. A build that was only just requested is
    cancelled the moment its process exists.
    """
    with _convert_lock:
        if not _convert_state["running"]:
            return {"ok": False, "reason": "not_running"}
        _convert_state["cancelled"] = True
        proc = _convert_proc
    if proc is not None:
        _terminate_process(proc)
    return {"ok": True}


def get_conversion_status(since: int = 0) -> dict:
    """Poll the single global conversion job's state. `since` is the
    `next_since` value from a previous call — only log lines appended after
    that point are returned in `log_lines`, so a client polling every ~1s
    during a multi-minute build never re-fetches the whole log each tick.
    """
    with _convert_lock:
        log = _convert_state["log"]
        base = _convert_state.get("log_base", 0)
        # `since` is an absolute line number: lines dropped from the front of the (bounded) log, and earlier builds,
        # keep their numbering. A cursor behind the retained lines starts at the oldest one kept.
        start = max(0, min(int(since or 0) - base, len(log)))
        return {
            "running": _convert_state["running"],
            "done": _convert_state["done"],
            "success": _convert_state["success"],
            "message": _convert_state["message"],
            "model_path": _convert_state["model_path"],
            "cancelled": bool(_convert_state.get("cancelled")),
            "source": _convert_state.get("source", ""),
            "fp16": bool(_convert_state.get("fp16", True)),
            "workspace_mb": _convert_state.get("workspace_mb", 2048),
            "log_lines": log[start:],
            "next_since": base + len(log),
        }


# ---------------------------------------------------------------------------
# Model catalogue — list / download the models published in the models repo.
# Thin wrappers over core/model_catalog.py (pure, Qt-free), which owns the
# shared state; the Qt Model page and the Web Control routes both call these
# and poll, so there is one implementation of the job. A caller only ever
# names a catalogue *file*; it can never supply a URL or a path.
# ---------------------------------------------------------------------------

def get_model_catalog(auto_refresh: bool = False) -> dict:
    """The catalogue as the UIs show it: every entry with its local status
    (downloaded / available / differs / downloading), the last fetch time,
    any fetch error, whether a refresh is running, and the download job's
    state. ``auto_refresh=True`` starts a background refresh when the cached
    list is missing or older than model_catalog.STALE_AFTER_S (and no attempt
    was made in the last RETRY_AFTER_S, so being offline is cheap) — call it
    from page opens, never from a per-second tick."""
    from . import model_catalog
    if auto_refresh and model_catalog.should_auto_refresh():
        model_catalog.refresh_catalog()
    snapshot = model_catalog.catalog_snapshot()
    snapshot["download"] = model_catalog.download_status()
    return snapshot


def refresh_model_catalog() -> dict:
    """Fetch the manifest again on a background thread (poll get_model_catalog())."""
    from . import model_catalog
    return {"ok": True, "started": model_catalog.refresh_catalog()}


def start_model_download(file_name: str) -> dict:
    """Download one catalogue model into Model/ (or Model_Hud/). Returns
    {"ok": True} or {"ok": False, "reason": ...}: not_found, already_running,
    already_downloaded, name_conflict (a different file has that name) or
    needs_newer_app. Selecting the model afterwards is left to the user."""
    from . import model_catalog
    return model_catalog.start_download(str(file_name or ""))


def get_model_download_status() -> dict:
    from . import model_catalog
    return model_catalog.download_status()


def cancel_model_download() -> dict:
    from . import model_catalog
    return model_catalog.cancel_download()
