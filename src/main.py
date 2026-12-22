# main.py
"""Program entry point and startup logic"""

from __future__ import annotations

import sys
import os
import time

# Cap OpenMP / MKL / OpenBLAS thread pools to 1 before any DLL is loaded.
# PaddleOCR's cpu_threads=1 only limits Paddle's predictor; the underlying
# libopenblas / libomp the paddle wheel ships ignores that and uses all cores,
# starving the main inference loop and the Qt UI thread. These env vars are
# read at DLL load time so they must be set here, before any import.
# TensorRT / CUDA inference is unaffected — it runs on GPU.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# Qt must see relevant environment variables before any PyQt module is imported,
# otherwise scaling strategy will not take effect
if sys.platform == "win32":
    os.environ.setdefault('QT_ENABLE_HIGHDPI_SCALING', '0')
    os.environ.setdefault('QT_SCALE_FACTOR_ROUNDING_POLICY', 'PassThrough')

# Set DPI awareness before importing any Qt-related modules
if sys.platform == "win32":
    import ctypes
    try:
        # Priority: Consistent with Qt default: Per-Monitor V2
        _PM_V2 = ctypes.c_void_p(-4)  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(_PM_V2):
            pass
        else:
            raise OSError("SetProcessDpiAwarenessContext returned FALSE")
    except (AttributeError, OSError):
        try:
            # Fallback: System DPI aware (avoid permission errors if Qt tries to elevate later)
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # PROCESS_SYSTEM_DPI_AWARE
        except (AttributeError, OSError):
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except (AttributeError, OSError):
                pass  # DPI awareness setup failed, using system default

# Add src directory to Python path to import modules in the same directory
src_dir = os.path.dirname(os.path.abspath(__file__))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# Before any print/log. Clicking the console (Quick Edit selection) blocks
# WriteConsole, and a blocked log line holds the logging lock the UI thread
# needs. Load console.py directly so this does not import win_utils/__init__.py
# (that pulls win32api in before the dependency path and DLL preload below).
try:
    import importlib.util
    _console_path = os.path.join(src_dir, "win_utils", "console.py")
    _console_spec = importlib.util.spec_from_file_location(
        "_axiom_console_early", _console_path)
    if _console_spec is not None and _console_spec.loader is not None:
        _console_mod = importlib.util.module_from_spec(_console_spec)
        _console_spec.loader.exec_module(_console_mod)
        _console_mod.prepare_console()
except Exception as _console_exc:
    print(f"Warning: console freeze guard failed: {_console_exc}")

# Add dependencies directory to Python path (located in src/python/dependencies)
python_dir = os.path.join(src_dir, "python")
dependencies_dir = os.path.join(python_dir, "dependencies")
if dependencies_dir not in sys.path:
    sys.path.insert(0, dependencies_dir)

# Add extra paths for pywin32
win32_dir = os.path.join(dependencies_dir, "win32")
win32_lib_dir = os.path.join(win32_dir, "lib")
if win32_dir not in sys.path:
    sys.path.insert(0, win32_dir)
if win32_lib_dir not in sys.path:
    sys.path.insert(0, win32_lib_dir)

# Curated start-up items for the splash; flushed into core.startup_timing once that module is importable.
_pending_details: list = []

# Ensure DLLs in dependencies directory can be found (e.g., pythoncom311.dll)
if sys.platform == "win32":
    os.environ["PATH"] = f"{dependencies_dir};{os.environ.get('PATH', '')}"
    try:
        os.add_dll_directory(dependencies_dir)
    except (AttributeError, OSError):
        pass
    
    # Try to manually preload pywin32 DLLs to resolve ImportError
    _detail_names = []
    import ctypes
    import glob
    try:
        # Find and load pywintypesXXX.dll
        pywintypes_dlls = glob.glob(os.path.join(dependencies_dir, "pywintypes*.dll"))
        if pywintypes_dlls:
            ctypes.WinDLL(pywintypes_dlls[0])
            _detail_names.append(os.path.basename(pywintypes_dlls[0]))
            
        # Find and load pythoncomXXX.dll
        pythoncom_dlls = glob.glob(os.path.join(dependencies_dir, "pythoncom*.dll"))
        if pythoncom_dlls:
            ctypes.WinDLL(pythoncom_dlls[0])
            _detail_names.append(os.path.basename(pythoncom_dlls[0]))
    except Exception as e:
        print(f"Warning: Failed to preload pywin32 DLLs: {e}")
    _pending_details.append(("pywin32 DLLs", ", ".join(_detail_names) or "not found"))

# 初始化統一的 logging 設定
from core.logging_config import setup_logging


from version import __version__
logger = setup_logging("INFO")
# A log file (user/logs/axiom.log), hooks for uncaught exceptions and a faulthandler file (user/logs/crash.log).
# The console is hidden by default and PyQt6 aborts the process when an exception escapes a slot while
# sys.excepthook is still Python's default, so without this a crash left no trace at all (core/crash_handlers.py).
try:
    from core import crash_handlers as _crash
    _crash.install_all("INFO")
except Exception as _exc:  # diagnostics must never block start-up
    print(f"[Startup] crash handlers unavailable: {_exc}")
from core import startup_timing as _st
for _d in _pending_details:
    _st.detail(*_d)
_st.mark("logging ready")
from core import pipeline_stats as _ps_boot
_sw = _ps_boot.switch_interval_from_env(os.environ.get("AXIOM_SWITCH_INTERVAL_MS"))
if _sw is not None:                    # experiment knob: shorter GIL hand-over interval (default 5 ms)
    sys.setswitchinterval(_sw)
    logger.info("[Startup] sys.setswitchinterval(%.2f ms) from AXIOM_SWITCH_INTERVAL_MS", _sw * 1000.0)

logger.info(f"Axiom v{__version__} Starting...")

# 獲取項目根目錄（src 的父目錄）
project_root = os.path.dirname(src_dir)

import threading
import queue

# ── AppData GPU packages — inject BEFORE importing onnxruntime ───────────────
# Read the configured backend before any onnxruntime import so we can decide
# whether to inject the AppData GPU packages.
# DirectML users must NOT get the GPU build — it shadows DmlExecutionProvider.
import json as _json
# User files (config.json, state.json, presets/, configs/, ...) live in
# <Axiom>/user/. Move them there from the project root once, before anything
# reads them. Never overwrites; see core/paths.py.
from core.paths import migrate_root_user_files as _migrate_user_files, user_path as _user_path
try:
    for _moved in _migrate_user_files():
        print(f"[Axiom] Moved to user folder: {_moved}")
except Exception as _exc:  # never block startup over this
    print(f"[Axiom] Could not move user files into the user folder: {_exc}")
_cfg_path = _user_path("config.json")
try:
    with open(_cfg_path, "r", encoding="utf-8") as _f:
        _cfg_data = _json.load(_f)
    # v2 schema nests this under model.backend; fall back to legacy flat key.
    _early_backend = _cfg_data.get("model", {}).get("backend") \
        or _cfg_data.get("inference_backend", "auto")
except Exception:
    _early_backend = "auto"
os.environ.setdefault("AXIOM_BACKEND", _early_backend)

if _early_backend != "directml":
    _axiom_lad = os.environ.get("LOCALAPPDATA", "")
    if _axiom_lad:
        _axiom_pkg_dir = os.path.join(_axiom_lad, "AxiomAI", "site-packages")
        if os.path.isdir(_axiom_pkg_dir) and _axiom_pkg_dir not in sys.path:
            sys.path.insert(0, _axiom_pkg_dir)
            print(f"[ORT] Injected AppData packages path: {_axiom_pkg_dir}")
# ─────────────────────────────────────────────────────────────────────────────

# 初始化 pywin32 - 必須先導入 pywintypes
import pywintypes  # noqa: F401  (side effect: must load before any other pywin32 module)
_st.mark("onnxruntime import start")
import onnxruntime as ort
_st.mark("onnxruntime imported")
# The provider list (a cosmetic splash item) is queried further down, after the CUDA/TensorRT DLL directories
# are registered: the comment below requires that no ORT call precedes that registration.

# ── CUDA / cuDNN DLL pre-registration ────────────────────────────────────────
# MUST happen immediately after `import onnxruntime` and before ANY ort call
# (including ort.get_available_providers).  ORT probes for CUDA DLLs the first
# time it is touched; if the nvidia site-package bin dirs are not on the DLL
# search path by then, it silently falls back to CPU.
#
# Expected layout installed by pip (nvidia-cublas-cu12, nvidia-cudnn-cu12, …):
#   <site-packages>/nvidia/cuda_runtime/bin/  – cudart64_12.dll
#   <site-packages>/nvidia/cublas/bin/        – cublas64_12.dll, cublasLt64_12.dll
#   <site-packages>/nvidia/cudnn/bin/         – cudnn*.dll
# ---------------------------------------------------------------------------
from core import dll_registry as _dll_registry   # shared with core/session_utils.py: each dir registered once


def _register_nvidia_dll_dirs() -> None:
    """Add every nvidia sub-package bin/ dir to the Windows DLL search path."""
    if sys.platform != "win32":
        return
    try:
        import site
        all_site_dirs: list[str] = list(site.getsitepackages())
        try:
            all_site_dirs.append(site.getusersitepackages())
        except (AttributeError, NotImplementedError):
            pass

        # Also scan AppData packages dir (installed by install_tensorrt_local.py)
        _lad = os.environ.get("LOCALAPPDATA", "")
        if _lad:
            _axiom = os.path.join(_lad, "AxiomAI", "site-packages")
            if os.path.isdir(_axiom) and _axiom not in all_site_dirs:
                all_site_dirs.append(_axiom)

        nvidia_sub_packages = [
            "cuda_runtime",
            "cublas",       # ships cublasLt64_12.dll – the one ORT needs
            "cufft",
            "curand",
            "cusolver",
            "cusparse",
            "cudnn",
        ]

        registered: list[str] = []
        for sp in all_site_dirs:
            # CUDA runtime DLLs — installed by nvidia-* wheels under nvidia/<sub>/bin/
            for sub in nvidia_sub_packages:
                bin_dir = os.path.join(sp, "nvidia", sub, "bin")
                if not os.path.isdir(bin_dir):
                    continue
                # Both PATH and add_dll_directory are needed on Win 10+ (done once per directory, handle kept)
                _dll_registry.add_dll_dir(bin_dir)
                registered.append(bin_dir)

            # TensorRT DLLs — tensorrt-cu12-libs wheel puts nvinfer_10.dll and
            # nvonnxparser_10.dll directly in site-packages/tensorrt_libs/ (not
            # under nvidia/).  ORT's TensorRT EP probes for these at load time.
            trt_libs = os.path.join(sp, "tensorrt_libs")
            if os.path.isdir(trt_libs):
                _dll_registry.add_dll_dir(trt_libs)
                registered.append(trt_libs)

        _cuda_dirs = [d for d in registered if "tensorrt_libs" not in d]
        _trt_dirs = [d for d in registered if "tensorrt_libs" in d]
        _st.detail("CUDA / cuDNN libraries", f"{len(_cuda_dirs)} folders" if _cuda_dirs else "not installed")
        _st.detail("TensorRT libraries", "found" if _trt_dirs else "not installed")
        if registered:
            logger.info("[CUDA] Registered %d nvidia/TRT DLL dirs from site-packages", len(registered))
        else:
            logger.warning("[CUDA] No nvidia site-package bin dirs found — "
                           "install nvidia-cublas-cu12, nvidia-cudnn-cu12, tensorrt-cu12, etc.")
    except Exception as exc:
        logger.error("[CUDA] DLL pre-registration failed: %s", exc)

_register_nvidia_dll_dirs()
# ─────────────────────────────────────────────────────────────────────────────

# When bundled with PyInstaller, ensure native dependencies are discoverable.
_DLL_DIR_HANDLES = []
if sys.platform == "win32":
    def _maybe_add_dll_dir(path: str):
        if not path:
            return
        try:
            handle = os.add_dll_directory(path)
            _DLL_DIR_HANDLES.append(handle)
        except AttributeError:
            os.environ["PATH"] = f"{path};{os.environ.get('PATH', '')}"
        except (FileNotFoundError, NotADirectoryError):
            pass

    if getattr(sys, "frozen", False):
        base_dir = getattr(sys, '_MEIPASS', '')
        search_roots = [
            base_dir,
            os.path.join(base_dir, 'onnxruntime'),
            os.path.join(base_dir, 'onnxruntime', 'capi'),
        ]
        for candidate in search_roots:
            if candidate and os.path.isdir(candidate):
                _maybe_add_dll_dir(candidate)

        exe_dir = os.path.dirname(sys.executable)
        fallback_dirs = [
            os.path.join(exe_dir, 'onnxruntime'),
            os.path.join(exe_dir, 'onnxruntime', 'capi'),
        ]
        for candidate in fallback_dirs:
            if os.path.isdir(candidate):
                _maybe_add_dll_dir(candidate)

_st.mark("nvidia DLL dirs registered")

# First ORT provider query: only now, after every DLL directory above is registered (see the pre-registration
# comment). Cosmetic: it only feeds the splash item.
try:
    _pretty = {"Tensorrt": "TensorRT", "Cuda": "CUDA", "Dml": "DirectML", "CPU": "CPU"}
    _providers = [_pretty.get(p.replace("ExecutionProvider", ""), p.replace("ExecutionProvider", ""))
                  for p in ort.get_available_providers()]
    _st.detail("ONNX Runtime", f"{ort.__version__}  ({', '.join(_providers)})")
except Exception:  # noqa: BLE001 - cosmetic
    _st.detail("ONNX Runtime", "loaded")
_st.mark("onnxruntime providers queried")

# Splash: Qt must come up AFTER onnxruntime and the CUDA/TensorRT DLL registration (loading Qt first made
# onnxruntime's DLL initialisation fail on some machines), but before the first-party imports, config and
# window construction. AXIOM_NO_SPLASH=1 turns it off.
_splash = None
try:
    from gui import splash as _splash_mod
    if _splash_mod.enabled():
        from PyQt6.QtWidgets import QApplication as _QApp
        from PyQt6.QtCore import Qt as _Qt
        _QApp.setAttribute(_Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
        _qt_app = _QApp(sys.argv)
        _splash = _splash_mod.Splash(__version__, os.path.join(src_dir, "gui", "logo.png"))
        def _on_mark(label: str) -> None:
            _splash.set_status(_splash_mod.status_for(label))
            frac = _splash_mod.progress_for(label)
            if frac is not None:
                _splash.set_progress(frac)
        _st.set_listener(_on_mark)
        _st.set_detail_listener(_splash.add_item)       # replays pywin32 / ONNX Runtime / CUDA items logged earlier
except Exception as _exc:          # the splash is cosmetic: never block start-up
    _splash = None
    print(f"[Startup] splash unavailable: {_exc}")
# 從我們自己建立的模組中導入
from core.config import Config, load_config, save_config
from win_utils import check_and_request_admin, test_ddxoft_functions, ensure_ddxoft_ready
from core.key_listener import aim_toggle_key_listener
from gui.overlay import PyQtOverlay

from gui.status_panel import StatusPanel
from gui.disclaimer_dialog import DisclaimerDialog


# AI thread lifecycle (start_ai_threads/stop_ai_threads/pause_ai_inference/
# resume_ai_inference, plus the ai_thread/auto_fire_thread handles and the
# lock guarding them) now lives in core/app_controller.py — moved verbatim,
# no behavior change — so a web control route can call the exact same
# functions this file's own startup/shutdown code below does, instead of
# these being module-private to main.py with no other caller reachable.
from core.app_controller import (
    start_ai_threads,
    stop_ai_threads,
)


_st.mark("first-party imports")


def _acquire_single_instance() -> None:
    """Exit with a message when another Axiom already runs on this user folder (core/single_instance.py).

    Taken after the admin check on purpose: a non-elevated start hands over to an elevated copy of itself, and the
    elevated one must not meet the first one's lock. A restart passes AXIOM_RESTARTED so the new process waits for
    the old one to finish shutting down instead of refusing. Any failure of the guard itself starts Axiom anyway."""
    try:
        from core import single_instance as _si
        if not _si.guard_enabled():
            return
        lock = _si.InstanceLock(_si.lock_path())
        if lock.acquire(wait_s=_si.wait_seconds()):
            globals()["_instance_lock"] = lock          # kept for the life of the process; the OS frees it at exit
            return
        pid = lock.holder_pid()
    except Exception:
        logger.exception("Single-instance guard failed; starting anyway")
        return
    if _splash is not None:
        _splash.hide()
    _si.report_already_running(pid)
    sys.exit(0)


def main():
    """主程式入口"""
    # 檢查管理員權限
    check_and_request_admin()
    _st.mark("admin check")
    _acquire_single_instance()

    config = Config()
    load_config(config)
    from core import perf_tuning
    perf_tuning.apply_switch_interval(config)      # saved GIL switch interval (AXIOM_SWITCH_INTERVAL_MS still wins)
    # Startup only: a short GIL hand-over keeps the GUI thread from waiting out 5 ms slices of background threads
    # on every Qt call (about 7 s of signal connects in a profiled window build). Released below once the status
    # panel is up and the AI start has returned.
    _startup_boost = perf_tuning.begin_startup_boost(config)
    _boost_waiting = {"panel"}
    if config.model_path:
        _boost_waiting.add("ai")

    def _release_startup_boost(tag: str) -> None:
        _boost_waiting.discard(tag)
        if _startup_boost and not _boost_waiting:
            perf_tuning.apply_switch_interval(config)

    # Interface look ('glass' default / 'classic'): chosen once, before any GUI widget class is bound
    # (components/ui_kit locks it on first import); changing it in Visuals -> Appearance restarts Axiom.
    from core import ui_style
    ui_style.set_style(getattr(config, 'ui_style', ui_style.DEFAULT_STYLE))

    _st.mark("config loaded")

    # The provider list is only logged here (the session builds its own list later), so it is queried
    # off the start-up path: the first ORT provider probe can take a noticeable moment.
    def _log_providers() -> None:
        try:
            available_providers = ort.get_available_providers()
        except Exception as e:
            available_providers = ["CPUExecutionProvider"]
            logger.warning("取得可用 ONNX providers 失敗，預設為 CPUExecutionProvider：%s", e)
        logger.info("ONNX 可用 providers: %s", available_providers)
        logger.info("設定選擇推理後端: %s", getattr(config, "inference_backend", "auto"))
        logger.info("最終啟用 ONNX provider: 尚未載入模型")

    threading.Thread(target=_log_providers, name="ort-providers", daemon=True).start()
    
    # 調試：顯示載入的滑鼠移動方式
    logger.info("配置載入：滑鼠移動方式 %s", config.mouse_move_method)
    
    # 僅在使用者配置選擇 ddxoft 時才初始化/測試，避免啟動即載入高風險元件
    if config.mouse_move_method == 'ddxoft':
        try:
            if ensure_ddxoft_ready():
                test_ddxoft_functions()
                _st.detail("ddxoft driver", "ready")
            else:
                logger.warning("ddxoft 初始化失敗，已改用 mouse_event 以降低崩潰風險")
                config.mouse_move_method = 'mouse_event'
                config.mouse_click_method = 'mouse_event'
        except Exception as e:
            logger.warning("ddxoft 初始化/測試時發生例外，已改用 mouse_event：%s", e)
            config.mouse_move_method = 'mouse_event'
            config.mouse_click_method = 'mouse_event'
    
    # 優化：使用配置中的隊列大小設置
    overlay_boxes_queue: queue.Queue = queue.Queue(maxsize=config.max_queue_size)
    overlay_confidences_queue: queue.Queue = queue.Queue(maxsize=config.max_queue_size)
    auto_fire_boxes_queue: queue.Queue = queue.Queue(maxsize=config.max_queue_size)

    # 創建啟動函數的閉包
    def start_threads_callback(model_path: str) -> bool:
        return start_ai_threads(
            config,
            overlay_boxes_queue,
            overlay_confidences_queue,
            auto_fire_boxes_queue,
            model_path,
        )

    # 啟動快捷鍵監聽
    toggle_thread = threading.Thread(
        target=aim_toggle_key_listener, 
        args=(config,), 
        daemon=True
    )
    toggle_thread.start()

    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtCore import Qt, QTimer

    # The splash path (module top) may already have created the QApplication.
    app = QApplication.instance()
    if app is None:
        # 必須在 QApplication 建立前設定屬性
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
        app = QApplication(sys.argv)
    _st.mark("QApplication created")
    try:
        # A restart asked for from the web client ends the process through Qt, so _shutdown runs (core/app_controller.py).
        from PyQt6.QtCore import QMetaObject
        from core import app_controller as _app_controller
        _app_controller.set_quit_handler(
            lambda: QMetaObject.invokeMethod(app, "quit", Qt.ConnectionType.QueuedConnection))
    except Exception:  # noqa: BLE001
        logger.debug("Quit handler not registered", exc_info=True)
    try:
        _crash.install_qt_message_handler()      # Qt's own warnings ("QThread: Destroyed while ...") into the log file
    except Exception:  # noqa: BLE001
        logger.debug("Qt message handler not installed", exc_info=True)
    
    # 檢查免責聲明同意狀態
    if not config.disclaimer_agreed:
        if _splash is not None:
            _splash.hide()
        disclaimer = DisclaimerDialog()
        if disclaimer.exec() == 1:  # 1 = Accepted
            config.disclaimer_agreed = True
            save_config(config)
        else:
            sys.exit(0)

    # ── 首次啟動設置精靈 ──────────────────────────────
    if not config.first_run_complete:
        from gui.fluent_app.setup_wizard import SetupWizard
        if _splash is not None:
            _splash.hide()
        wizard = SetupWizard(config)
        wizard.exec()
        # 無論完成或跳過，都套用主題並標記完成
        config.dark_mode = wizard._isDark          # ← 同步暗色主題到 config
        wizard.applyChosenTheme()
        config.first_run_complete = True
        save_config(config)
    
    # 建立並顯示主要的繪圖覆蓋層 (人物框, FOV)
    main_overlay = PyQtOverlay(overlay_boxes_queue, overlay_confidences_queue, config)
    main_overlay.show()
    _st.mark("overlay shown")
    _st.detail("Overlay", "ready")

    # Web ESP overlay — stream detection state to a browser Canvas renderer (LAN)
    if getattr(config, 'web_esp_enabled', False):
        try:
            from core import esp_server
            esp_server.start(config)
        except Exception as exc:
            import logging as _logging
            _logging.getLogger(__name__).error("[WebESP] failed to start: %s", exc)

    # Web Control — control-plane LAN API (see core/web_control_server.py).
    # Unlike Web ESP above, this can mutate state, so it's gated by its own
    # flag and fails the same soft way if fastapi/uvicorn aren't vendored in
    # yet — one subsystem missing must never block the rest of the app.
    if getattr(config, 'web_control_enabled', False):
        # Started on its own thread: importing fastapi/uvicorn/pydantic would otherwise delay the window.
        def _start_web_control() -> None:
            try:
                from core import web_control_server
                _st.detail("Web Control server", f"port {getattr(config, 'web_control_port', '')}")
                web_control_server.start(
                    config,
                    overlay_boxes_queue=overlay_boxes_queue,
                    overlay_confidences_queue=overlay_confidences_queue,
                    auto_fire_boxes_queue=auto_fire_boxes_queue,
                )
            except Exception as exc:
                import logging as _logging
                _logging.getLogger(__name__).error("[WebControl] failed to start: %s", exc)

        threading.Thread(target=_start_web_control, name="web-control-start", daemon=True).start()

    # 根據配置控制終端視窗的顯示
    from win_utils import show_console, hide_console
    if config.show_console:
        show_console()
    else:
        hide_console()
    
    # 在主線程中創建設置 GUI（不使用線程）
    from gui.fluent_app.window import AxiomWindow, preapply_appearance
    from core.config_manager import ConfigManager
    
    _st.mark("window module imported")
    from core import startup_profile as _sprof     # AXIOM_PROFILE_STARTUP=1 profiles these two phases; else no-op
    with _sprof.profile("window-build"):
        # Activate the configured theme/accent while no widgets exist yet, so setConfig() does not
        # have to re-style all pages again (setTheme/setThemeColor touch every registered widget).
        _t_pre = _st.now()
        preapply_appearance(config)
        _st.span("preapply theme/accent", _t_pre)
        settings_window = AxiomWindow()
    _st.mark("AxiomWindow built")
    _st.detail("Settings pages", "10 pages built")
    try:
        from gui.fluent_app.components.crash_bridge import CrashNotifier
        _crash_notifier = CrashNotifier(settings_window)
        _crash.set_notifier(_crash_notifier.post)  # an uncaught exception shows one non-blocking notice (and is logged)
    except Exception:  # noqa: BLE001
        logger.debug("Crash notice bridge not installed", exc_info=True)
    _st.detail("Inference backend", str(getattr(config, "inference_backend", "auto")))
    
    # 注入配置實例給 GUI
    with _sprof.profile("window-setconfig"):
        _t_cfg = _st.now()
        settings_window.setConfig(config)
        _st.span("setConfig (whole call)", _t_cfg)       # span() returns elapsed ms, not a new start time
        _t_cfg = _st.now()
        settings_window.setConfigManager(ConfigManager())  # aim-only Preset manager (presets/)
        _st.span("setConfigManager (aim-only)", _t_cfg)
        _t_cfg = _st.now()
        settings_window.setFullConfigManager(ConfigManager(aim_only=False))
        _st.span("setFullConfigManager", _t_cfg)
    
    if _splash is not None:
        _st.set_listener(None)
        _st.set_detail_listener(None)
        _splash.finish(settings_window)        # close the splash first, then show the real window at its own size
    if settings_window:
        settings_window.show()
        settings_window.raise_()
        settings_window.activateWindow()
        settings_window.ensure_initial_geometry()
    _st.mark("settings window shown")

    # The Status Panel (always on top, draggable) is created only now, after the pages are built and the
    # window is up: while AxiomWindow was being constructed the GUI thread was busy, so pressing the panel
    # in that window hung it. singleShot(0) lets the window paint first; the reference is kept alive.
    status_panel_holder: list = []

    def _create_status_panel() -> None:
        try:
            panel = StatusPanel(config)
            status_panel_holder.append(panel)
            if config.show_status_panel:
                panel.show()
            else:
                panel.hide()
            _st.mark("status panel ready")
        except Exception:
            logger.exception("Status panel failed to start")
        finally:
            _release_startup_boost("panel")

    QTimer.singleShot(0, _create_status_panel)
    if _startup_boost:                              # safety net: never leave the startup interval on
        _boost_timer = threading.Timer(120.0, lambda: perf_tuning.apply_switch_interval(config))
        _boost_timer.daemon = True
        _boost_timer.start()

    # 啟動 AI 偵測線程（使用配置中的模型路徑）
    # Loading the model (an ORT session, or a cached TensorRT engine) takes a while and used to block the
    # GUI thread before the event loop ran, so the window sat unpainted. start_ai_threads() is already
    # called from Web Control's worker threads and guards itself with a lock, so it runs on its own thread.
    from core.ai_autostart import AUTOSTART as _AUTOSTART, NO_MODEL_MESSAGE as _NO_MODEL_MESSAGE
    from core.app_controller import resolve_model_path as _resolve_model_path
    from core.idle_capture import IDLE as _IDLE
    _startup_model, _ = _resolve_model_path(config.model_path)
    _AUTOSTART.note_attempt(_startup_model)
    if _startup_model is None:
        # Capture (incl. the UDP receiver) lives inside the AI loop, so without a model nothing runs. Say so
        # (shown once as a notice by window.py and in Web Control) and start by itself once one shows up.
        logger.warning("No model available (%s): the AI loop starts once a model is installed and selected",
                       config.model_path or "none selected")
        config.model_load_error = _NO_MODEL_MESSAGE
        config.ai_idle_reason = "AI off: " + _NO_MODEL_MESSAGE.rstrip(".").replace("No model installed. ", "no model installed. ")
    if config.model_path:
        def _start_ai_in_background() -> None:
            try:
                if not start_threads_callback(config.model_path):
                    logger.warning("AI 偵測線程啟動失敗，請檢查模型路徑")
            except Exception:
                logger.exception("AI start-up failed")
            _st.mark("AI start returned (background)")
            _release_startup_boost("ai")

        threading.Thread(target=_start_ai_in_background, name="ai-start", daemon=True).start()

    _autosave_threads: list = []                 # the autosave thread (started below), stopped first in _shutdown

    def _shutdown() -> None:
        """Release everything the OS won't clean up for us, before exit.

        Without this, quitting relied entirely on daemon threads being
        killed mid-step and the OS reclaiming the process. That left the
        capture worker's `finally` block — which calls `_cleanup_capture()`
        and restores the 1 ms multimedia timer resolution — unreachable, so
        an open UVC device was never released cleanly: on the native-DLL
        path `capture_stop`/`capture_close` never ran, meaning
        `IMediaControl::Stop()` was never issued and the DirectShow graph
        was torn down by process death rather than by us. Some UVC bridges
        need a re-plug to recover from that.

        Every step is independently guarded: shutdown must not be the thing
        that throws, and one subsystem failing to stop must not prevent the
        rest from trying.
        """
        logger.info("Shutting down…")
        for _t in _autosave_threads:             # the final save below is the authority; no autosave write may race it
            try:
                _t.stop()
            except Exception:
                logger.debug("autosave thread did not stop cleanly", exc_info=True)
        try:
            for _w in app.topLevelWidgets():     # nothing may look frozen while the (bounded) teardown runs
                _w.hide()
        except Exception:
            logger.debug("could not hide the windows", exc_info=True)

        def _stop_web_control() -> None:
            from core import web_control_server
            if web_control_server.is_running():
                web_control_server.stop()

        def _stop_web_esp() -> None:
            from core import esp_server
            if esp_server.is_running():
                esp_server.stop()

        def _release_devices() -> None:
            """Give every input device back, each one independently: an injected button must never stay held."""
            from win_utils import disconnect_makcu, disconnect_xbox
            from win_utils.arduino_mouse import disconnect_arduino
            from win_utils.vigem_network import disconnect_vigem_network
            for name, fn in (("MAKCU", disconnect_makcu), ("Arduino", disconnect_arduino),
                             ("Xbox", disconnect_xbox), ("ViGEm network", disconnect_vigem_network)):
                try:
                    fn()
                except Exception:
                    logger.warning("Could not release %s during shutdown", name, exc_info=True)

        def _stop_gui_workers() -> None:
            from gui.fluent_app.components import workers
            workers.stop_all(timeout_ms=1500)

        def _cancel_build() -> None:
            from core import app_controller
            app_controller.cancel_conversion()   # a TensorRT build must not outlive the app as an orphan process

        # The control plane first: it must not accept ai_start / model changes while the AI is being stopped.
        from core.shutdown import run_steps
        run_steps([
            ("web control", _stop_web_control),
            ("TensorRT build", _cancel_build),
            ("AI threads", lambda: stop_ai_threads(config)),
            ("web ESP", _stop_web_esp),
            ("input devices", _release_devices),
            ("GUI workers", _stop_gui_workers),
        ], deadline_s=15.0)
        try:
            save_config(config)
        except Exception:
            logger.exception("Error saving config during shutdown")
        logger.info("Shutdown complete")
        try:
            _crash.set_notifier(None)
            _crash.remove_qt_message_handler()   # Qt may still print while it tears down; never call into Python then
        except Exception:  # noqa: BLE001
            pass

    # aboutToQuit fires while the event loop is still alive, so Qt objects
    # are still usable here — unlike code after app.exec() returns, which
    # would run too late to stop anything cleanly.
    app.aboutToQuit.connect(_shutdown)
    # Debounced autosave (core/autosave.py): settings used to reach disk only at a clean exit, so a native crash or
    # End Task lost the whole session's changes (and everything changed from the web client). A change is written a
    # few seconds after it settled; nothing is written while nothing changes.
    try:
        from core.autosave import AutoSaver, AutoSaveThread
        _autosave_thread = AutoSaveThread(AutoSaver(config))
        _autosave_thread.start()
        _autosave_threads.append(_autosave_thread)
    except Exception:
        logger.exception("Autosave could not start; settings are still saved at exit")
    # 'qt_lag': how late an 8 ms timer fires on the Qt main thread (GUI/GIL busy-ness), shown in Pipeline Timing.
    from PyQt6.QtCore import QTimer as _QtLagTimer, Qt as _QtLagQt
    _qt_lag_state = [0.0]

    def _qt_lag_tick() -> None:
        t = time.perf_counter()
        if _qt_lag_state[0]:
            _ps_boot.add("qt_lag", max(0.0, t - _qt_lag_state[0] - 0.008))
        _qt_lag_state[0] = t

    _qt_lag_timer = _QtLagTimer()
    _qt_lag_timer.setTimerType(_QtLagQt.TimerType.PreciseTimer)
    _qt_lag_timer.timeout.connect(_qt_lag_tick)
    _qt_lag_timer.start(8)

    # Start the AI loop (and with it capture) when a model becomes usable after start-up: picked on the Model
    # page, downloaded from the Model Library, loaded from a preset, copied into Model/ ... (core/ai_autostart.py)
    def _can_autostart(resolved: str) -> bool:
        from core.session_utils import needs_trt_build
        return not needs_trt_build(config, resolved)       # a TensorRT build goes through the Convert tab

    def _autostart_tick() -> None:
        try:
            _IDLE.tick(config)           # keep UVC/NDI/UDP alive (preview, FPS, reason banner) while the loop is off
            _AUTOSTART.tick(config, _resolve_model_path, start_threads_callback, _can_autostart)
        except Exception:
            logger.exception("AI autostart tick failed")

    _autostart_timer = _QtLagTimer()
    _autostart_timer.timeout.connect(_autostart_tick)
    _autostart_timer.start(1000)
    _st.mark("event loop starting")

    # 啟動 PyQt 應用程式事件循環，這會管理所有 PyQt 視窗
    sys.exit(app.exec())


if __name__ == "__main__":
    # (OCR/HUD children are spawned via core.mp_spawn, which stops them re-importing this module.)
    # Required for multiprocessing 'spawn' (OCR child process) if this app is
    # ever frozen with PyInstaller; a harmless no-op when run from source.
    import multiprocessing
    multiprocessing.freeze_support()
    main()
