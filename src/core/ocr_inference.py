"""
Secondary OCR inference — PaddleOCR text extraction from the active capture frame.

PROCESS-ISOLATED DESIGN
-----------------------
PaddleOCR is CPU-heavy and does a lot of work in *Python* (pre/post-processing),
so running it in a thread inside the main process stalls the main inference loop
and the Qt UI every time it fires — the Python GIL lets only one thread run
bytecode at a time, and PaddleOCR holds it for the whole pass.

To guarantee OCR never hurts main inference or capture, the heavy work runs in a
separate child *process* (its own GIL, its own core, below-normal OS priority).
The main process only runs a tiny "feeder" thread that:
  * reads screen_capture.get_preview_frame() (shared capture, zero extra grab),
  * crops config.ocr_roi_coords from the shared frame, or - with
    config.ocr_udp_enabled - takes the frame from its own UDP stream (the
    OBS "Weapon HUD" filter already sends exactly the crop),
  * stores the crop for the GUI preview,
  * ships the crop to the child over a queue (keeps only the newest frame),
  * drains finished result lines back from the child.
That feeder work is microseconds per cycle, so the main loop is never blocked.

All scans (continuous and manual) use the same source.

Public API (unchanged):
  start(config)     — spawn the OCR process + feeder thread (no-op if running)
  stop()            — stop both and join within a few seconds
  trigger_scan()    — force an immediate ROI scan
  get_ocr_results() — current formatted result lines
  get_roi_image()   — last ROI crop (for the GUI preview)
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import queue
import re
import sys
import threading
import time
from typing import TYPE_CHECKING

import numpy as np

from .weapon_state import WeaponStateTracker

_EN_FILTER = re.compile(r"[^A-Za-z0-9 .,:;/\-_%()\[\]']")

if TYPE_CHECKING:
    from .config import Config

logger = logging.getLogger(__name__)

# Default crop (absolute pixel coords in the 1080p game frame) used when
# config.ocr_roi_coords is missing/invalid; the real value is config-driven.
_OCR_ROI: dict[str, int] = {"left": 1500, "top": 954, "width": 369, "height": 103}
_IDLE_TEARDOWN_S = 5.0  # seconds before releasing an idle child process
_OCR_RETRY_S = 30.0     # wait between PaddleOCR (re)load attempts after a failure
_OCR_MISSING_MSG = "OCR unavailable: PaddleOCR is not installed - run 'Install PaddleOCR.bat', then restart Axiom"

# ── Parent-side shared state ──────────────────────────────────────────────────
_results_lock = threading.Lock()
_ocr_results: list[str] = []

_roi_image_lock = threading.Lock()
_roi_image: np.ndarray | None = None        # last captured ROI crop (BGR/BGRA)

_scan_flag = threading.Event()              # set to force an immediate scan

_stop_event: threading.Event | None = None  # stops the feeder thread
_feeder_thread: threading.Thread | None = None

# ── Child-process plumbing ────────────────────────────────────────────────────
_proc: mp.Process | None = None
_proc_stop = None                           # mp.Event
_frame_q = None                             # mp.Queue(maxsize=1)  parent → child
_result_q = None                            # mp.Queue(maxsize=4)  child → parent


# ── Public API ────────────────────────────────────────────────────────────────

def get_ocr_results() -> list[str]:
    """Return current OCR results as a list of formatted strings (thread-safe)."""
    with _results_lock:
        return list(_ocr_results)


def get_roi_image() -> np.ndarray | None:
    """Return the last captured ROI crop as a numpy array (thread-safe)."""
    with _roi_image_lock:
        return _roi_image if _roi_image is None else _roi_image.copy()


def trigger_scan() -> None:
    """Force an immediate ROI scan on the next feeder iteration."""
    _scan_flag.set()


def _ensure_proc() -> None:
    """Spawn the OCR child process if not already alive. Called from the feeder."""
    global _proc, _proc_stop, _frame_q, _result_q
    if _proc is not None and _proc.is_alive():
        return
    try:
        from core.mp_spawn import light_context     # child must not re-run main.py (splash, GUI imports)
        ctx = light_context()
        _frame_q = ctx.Queue(maxsize=1)
        _result_q = ctx.Queue(maxsize=4)
        _proc_stop = ctx.Event()
        _proc = ctx.Process(
            target=_child_main, args=(_frame_q, _result_q, _proc_stop),
            name="OCRProcess", daemon=True,
        )
        _proc.start()
        logger.info("[OCR] child process started (pid=%s)", _proc.pid)
    except Exception as exc:
        logger.error("[OCR] Failed to start OCR process: %s", exc)
        _proc = None


def _kill_proc() -> None:
    """Tear down the OCR child process, leaving the feeder thread running."""
    global _proc, _proc_stop, _frame_q, _result_q
    if _proc_stop is not None:
        try:
            _proc_stop.set()
        except Exception:
            pass
    if _frame_q is not None:
        try:
            _frame_q.put_nowait(None)  # sentinel
        except Exception:
            pass
    if _proc is not None:
        try:
            _proc.join(timeout=1.0)
            if _proc.is_alive():
                _proc.terminate()
        except Exception:
            pass
        logger.info("[OCR] child process released")
    # Each mp.Queue owns a background feeder thread in this process; leaving
    # them for GC instead of closing explicitly works but can accumulate
    # fd/semaphore churn across frequent start/stop toggling in a long
    # session. cancel_join_thread() first so close() doesn't block waiting
    # to flush a queue whose reader (the child process) is already gone.
    for q in (_frame_q, _result_q):
        if q is not None:
            try:
                q.cancel_join_thread()
                q.close()
            except Exception:
                pass
    _proc = None
    _proc_stop = None
    _frame_q = None
    _result_q = None


def start(config: Config) -> None:
    """Start the OCR feeder thread. Child process is spawned lazily on first use. No-op if running."""
    global _stop_event, _feeder_thread
    if _feeder_thread is not None and _feeder_thread.is_alive():
        return

    _stop_event = threading.Event()
    _feeder_thread = threading.Thread(
        target=_feeder, args=(config, _stop_event), name="OCRFeeder", daemon=True,
    )
    _feeder_thread.start()


def stop() -> None:
    """Stop the feeder thread and OCR child process."""
    global _stop_event, _feeder_thread
    if _stop_event is not None:
        _stop_event.set()
    # Join the feeder before tearing down: mid-iteration it can still call
    # _ensure_proc(), respawning the child that was just killed.
    if _feeder_thread is not None and _feeder_thread.is_alive():
        _feeder_thread.join(timeout=2.0)
    _kill_proc()
    _kill_ocr_udp_receiver()
    _stop_event = None
    _feeder_thread = None


# ── Shared helpers (used by both parent feeder and child process) ─────────────

def _to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert BGRA or BGR frame to RGB for PaddleOCR."""
    if frame.ndim == 3 and frame.shape[2] == 4:
        return frame[:, :, :3][:, :, ::-1]   # BGRA → RGB
    return frame[:, :, ::-1]                  # BGR  → RGB


def _roi_from_config(config) -> dict[str, int]:
    """OCR1 crop from config.ocr_roi_coords ("x1,y1,x2,y2"); the default crop if unusable."""
    from .roi_utils import OCR_ROI_DEFAULT, parse_roi
    parsed = parse_roi(getattr(config, "ocr_roi_coords", None)) or parse_roi(OCR_ROI_DEFAULT)
    x1, y1, x2, y2 = parsed
    return {"left": x1, "top": y1, "width": x2 - x1, "height": y2 - y1}


def _crop_roi(frame: np.ndarray, roi: dict[str, int], log_once: list) -> np.ndarray | None:
    """Crop ``roi`` out of ``frame``, clamped to the frame; None if nothing is left."""
    from .roi_utils import clamp_roi
    h, w = frame.shape[:2]
    l, t = roi["left"], roi["top"]
    clamped = clamp_roi((l, t, l + roi["width"], t + roi["height"]), w, h)
    if clamped is None:
        if not log_once:
            logger.warning("[OCR] ROI %s lies outside the %dx%d frame - nothing to scan", roi, w, h)
            log_once.append(True)
        return None
    x1, y1, x2, y2 = clamped
    if not log_once:
        logger.info("[OCR] Frame %dx%d -> ROI crop [x:%d-%d, y:%d-%d]", w, h, x1, x2, y1, y2)
        log_once.append(True)
    return frame[y1:y2, x1:x2]


# ── Dedicated OCR1 UDP stream (config.ocr_udp_enabled) ───────────────────────
# The OBS "Weapon HUD" filter sends the weapon HUD crop on its own port, so
# OCR1 works even when the main stream is a pre-cropped 320/640 square. The
# frame is already the crop: ocr_roi_coords is not applied to it.

_ocr_udp_receiver = None                    # UdpJpegReceiver | None
_ocr_udp_signature: tuple | None = None     # (bind_ip, bind_port) the receiver was built with
_ocr_udp_last_id: int | None = None         # frame id of the last decoded frame (skip repeats)


def _ensure_ocr_udp_receiver(config: Config) -> None:
    """(Re)build the OCR1 UDP receiver when missing or when the bind address changed."""
    global _ocr_udp_receiver, _ocr_udp_signature
    bind_ip = str(getattr(config, "ocr_udp_bind_ip", "0.0.0.0"))
    bind_port = int(getattr(config, "ocr_udp_bind_port", 5602))
    signature = (bind_ip, bind_port)
    if _ocr_udp_receiver is not None and _ocr_udp_signature == signature:
        return
    _kill_ocr_udp_receiver()
    try:
        from .udp_receiver import UdpJpegReceiver
        _ocr_udp_receiver = UdpJpegReceiver(bind_ip=bind_ip, bind_port=bind_port)
        _ocr_udp_receiver.start()
        _ocr_udp_signature = signature
        logger.info("[OCR] dedicated UDP receiver bound to %s:%d", bind_ip, bind_port)
    except Exception as exc:
        logger.error("[OCR] Failed to start dedicated OCR UDP receiver: %s", exc)
        _ocr_udp_receiver = None
        _ocr_udp_signature = None


def _kill_ocr_udp_receiver() -> None:
    global _ocr_udp_receiver, _ocr_udp_signature, _ocr_udp_last_id
    if _ocr_udp_receiver is not None:
        try:
            _ocr_udp_receiver.stop()
        except Exception:
            pass
    _ocr_udp_receiver = None
    _ocr_udp_signature = None
    _ocr_udp_last_id = None


def _get_udp_ocr_frame() -> np.ndarray | None:
    """Decode the newest frame from the OCR1 stream, or None when there is no new one.

    Skipping an already-seen frame id avoids decoding and re-running OCR on an
    identical image while the sender is idle or slower than the scan rate.
    """
    global _ocr_udp_last_id
    import cv2
    rx = _ocr_udp_receiver
    if rx is None:
        return None
    jpeg_bytes, frame_id = rx.get_latest_frame_with_id()
    if jpeg_bytes is None or (frame_id is not None and frame_id == _ocr_udp_last_id):
        return None
    _ocr_udp_last_id = frame_id
    return cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)


def _box_xyxy(box):
    """Any PaddleOCR box shape (xyxy, 4-point polygon) -> ``(x1, y1, x2, y2)`` or None."""
    try:
        pts = np.asarray(box, dtype=float)
        if pts.ndim == 1 and pts.size == 4:
            return float(pts[0]), float(pts[1]), float(pts[2]), float(pts[3])
        if pts.ndim == 2 and pts.shape[1] == 2 and pts.shape[0] >= 3:
            return (float(pts[:, 0].min()), float(pts[:, 1].min()),
                    float(pts[:, 0].max()), float(pts[:, 1].max()))
    except (TypeError, ValueError):
        pass
    return None


def _extract_items(result) -> list[tuple[str, tuple | None]]:
    """``(clean text, xyxy box or None)`` per recognised token from a PaddleOCR result (new or old API)."""
    items: list[tuple[str, tuple | None]] = []
    if not result:
        return items
    for page in result:
        if isinstance(page, dict):
            rec_texts = page.get("rec_texts") or page.get("rec_text") or []
            if isinstance(rec_texts, str):
                rec_texts = [rec_texts]
            boxes = page.get("rec_boxes")
            if boxes is None or len(boxes) != len(rec_texts or []):
                boxes = page.get("rec_polys")
            if boxes is None or len(boxes) != len(rec_texts or []):
                boxes = page.get("dt_polys")
            for i, text in enumerate(rec_texts or []):
                clean = _EN_FILTER.sub("", str(text)).strip()
                if clean:
                    box = None
                    if boxes is not None and len(boxes) == len(rec_texts):
                        box = _box_xyxy(boxes[i])
                    items.append((clean, box))
        elif isinstance(page, list):
            for item in page:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    rec = item[1]
                    text = rec[0] if isinstance(rec, (list, tuple)) else str(rec)
                    clean = _EN_FILTER.sub("", str(text)).strip()
                    if clean:
                        items.append((clean, _box_xyxy(item[0])))
    return items


def _extract_texts(result) -> list[str]:
    """Extract raw text tokens from a PaddleOCR result (new or old API)."""
    return [t for t, _b in _extract_items(result)]


def _highlight_score(img, box) -> float | None:
    """Brightness (0-1) of the text inside ``box``: mean of the brightest fifth of its pixels.

    The in-hand weapon's row is drawn brighter/whiter than the others, so this separates them.
    ``None`` when the box is missing or outside the image.
    """
    if box is None or img is None:
        return None
    h, w = img.shape[:2]
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(w, int(np.ceil(box[2]))), min(h, int(np.ceil(box[3])))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    crop = img[y1:y2, x1:x2]
    gray = crop.astype(np.float32).mean(axis=2) if crop.ndim == 3 else crop.astype(np.float32)
    flat = np.sort(gray.ravel())
    top = flat[int(len(flat) * 0.8):]
    return float(top.mean() / 255.0) if top.size else None


_GLYPH_FILE = "held_glyph.png"
_glyph_cache: dict = {"mtime": None, "tpl": None, "t": 0.0}


def _load_glyph_template():
    """Optional swap-key glyph template ``user/held_glyph.png`` (BGR/gray), re-read when it changes."""
    now = time.monotonic()
    if now - _glyph_cache["t"] < 5.0:
        return _glyph_cache["tpl"]
    _glyph_cache["t"] = now
    try:
        from .paths import user_path
        path = user_path(_GLYPH_FILE)
        mtime = os.path.getmtime(path) if os.path.isfile(path) else None
        if mtime != _glyph_cache["mtime"]:
            _glyph_cache["mtime"] = mtime
            _glyph_cache["tpl"] = None
            if mtime is not None:
                import cv2
                _glyph_cache["tpl"] = cv2.imread(path, cv2.IMREAD_COLOR)
    except Exception:
        _glyph_cache["tpl"] = None      # optional cue: never break OCR because of it
    return _glyph_cache["tpl"]


def _line_name_boxes(items) -> list:
    """Name box per line ``_parse_ocr_result`` produces (same row / pairing rule)."""
    row = _boxed_row(items)
    if row is not None:
        return [r["box"] for r in row]
    out = []
    for i in range(0, len(items), 2):
        group = items[i:i + 2]
        out.append(next((it for it in group if not it[0].isdigit()), group[0])[1])
    return out


def _line_cues(result, img, template=None) -> list[dict]:
    """Per line ``_parse_ocr_result`` produces: ``{"text", "bar", "glyph"}`` cues for the held slot."""
    from . import held_slot
    out: list[dict] = []
    for box in _line_name_boxes(_extract_items(result)):
        cue: dict = {}
        for key, val in (("text", _highlight_score(img, box)),
                         ("bar", held_slot.bar_score(img, box)),
                         ("glyph", held_slot.glyph_score(img, box, template))):
            if val is not None:
                cue[key] = val
        out.append(cue)
    return out


def _build_meta(result, img, template=None) -> dict:
    """What the child sends next to the lines: per-line cues (compat) and the positional name row."""
    from . import held_slot
    row = held_slot.name_row(_extract_items(result))
    colours = held_slot.colour_scores(img, [r["box"] for r in row]) if row else []
    entries = []
    for r, col in zip(row, colours):
        cue = {}
        for key, val in (("colour", col), ("bar", held_slot.bar_score(img, r["box"])),
                         ("glyph", held_slot.glyph_score(img, r["box"], template)),
                         ("text", _highlight_score(img, r["box"]))):
            if val is not None:
                cue[key] = val
        entries.append({"text": r["text"], "slot": r["slot"], "x": (r["box"][0] + r["box"][2]) / 2, "cues": cue})
    from . import attachment_icons, attachment_slots
    return {"cues": _line_cues(result, img, template), "row": entries,
            "attach": attachment_slots.read_slots(img, attachment_icons.get_library())}


def _line_highlights(result, img) -> list[float | None]:
    """One highlight value per line ``_parse_ocr_result`` produces (the weapon-name token's box)."""
    return [_highlight_score(img, box) for box in _line_name_boxes(_extract_items(result))]


def _boxed_row(items):
    """Name-row entries when the OCR items carry boxes (``[]`` if no name qualifies), else ``None`` (legacy format)."""
    if not any(b is not None for _t, b in items):
        return None
    from . import held_slot
    return held_slot.name_row(items)


def _parse_ocr_result(result) -> list[str]:
    """Format OCR tokens as weapon lines: 'Weapon N: slot , name' (PC) or 'Weapon N: name'.

    With boxes, only the bottom name row is listed (left to right), so ammo, infinity and
    fire-mode tokens are never shown as weapons; a slot digit box preceding a name is its slot.
    Without boxes (old PaddleOCR format) tokens are paired as [slot, name, slot, name, ...]
    and a pair whose second token is purely numeric is swapped.
    """
    items = _extract_items(result)
    row = _boxed_row(items)
    if row is not None:
        return [f"Weapon {n}: {r['text']}" for n, r in enumerate(row, start=1)]
    tokens = [t for t, _b in items]
    lines: list[str] = []
    i = 0
    weapon = 1
    while i < len(tokens):
        if i + 1 < len(tokens):
            a, b = tokens[i], tokens[i + 1]
            if not a.isdigit() and b.isdigit():
                a, b = b, a
            lines.append(f"Weapon {weapon}: {a} , {b}")
            i += 2
        else:
            lines.append(f"Weapon {weapon}: {tokens[i]}")
            i += 1
        weapon += 1
    return lines


def _publish_lines(result_q, lines: list[str], highlights=None) -> None:
    """Put ``lines`` (or ``(lines, highlights)``) on the result queue, dropping the oldest entry if full."""
    payload = (lines, highlights) if highlights is not None else lines
    try:
        result_q.put_nowait(payload)
    except queue.Full:
        try:
            result_q.get_nowait()
            result_q.put_nowait(payload)
        except Exception:
            pass


def _build_ocr():
    """Construct a PaddleOCR instance with OneDNN disabled (child process only).

    PaddleOCR 3.x (PaddleX) runs inference through the Paddle Inference
    predictor, which enables OneDNN in its own config — the global
    paddle.set_flags / FLAGS_use_mkldnn are ignored by that path, so
    enable_mkldnn=False must be passed to the constructor. The OneDNN PIR
    instruction handler crashes on this model
    (ConvertPirAttribute2RuntimeAttribute / ArrayAttribute<DoubleAttribute>),
    so disabling it is required for CPU inference to work at all.

    The doc-orientation / unwarping / textline-orientation models are also
    disabled: they are useless for a single-line weapon-slot ROI and only add
    startup and per-frame cost.

    Constructor kwargs vary across PaddleOCR versions, so we try the full set
    first and drop unknown args progressively.
    """
    try:
        from paddleocr import PaddleOCR  # type: ignore[import]
    except Exception as exc:
        logger.error("[OCR] PaddleOCR import failed: %s", exc)
        return None

    kwarg_sets = [
        # PaddleOCR 3.x (PaddleX) — OneDNN off, extra models off, single thread.
        dict(lang="en", device="cpu", enable_mkldnn=False, cpu_threads=1,
             use_doc_orientation_classify=False, use_doc_unwarping=False,
             use_textline_orientation=False),
        # 3.x minimal — OneDNN off + single thread
        dict(lang="en", device="cpu", enable_mkldnn=False, cpu_threads=1),
        # 2.7.x legacy API
        dict(lang="en", use_gpu=False, use_angle_cls=False, show_log=False,
             cpu_threads=1),
        # last-resort minimal
        dict(lang="en"),
    ]
    last_exc = None
    for kwargs in kwarg_sets:
        try:
            ocr = PaddleOCR(**kwargs)
            logger.info("[OCR] PaddleOCR initialized (CPU, mkldnn=%s). ROI=%s",
                        kwargs.get("enable_mkldnn", "n/a"), _OCR_ROI)
            return ocr
        except Exception as exc:
            last_exc = exc
            logger.debug("[OCR] init kwargs %s rejected: %s", list(kwargs), exc)
    logger.error("[OCR] PaddleOCR initialization failed: %s", last_exc)
    return None


# ── Child process entry point ─────────────────────────────────────────────────

def _child_main(frame_q, result_q, proc_stop) -> None:
    """Run in a separate process: own GIL, own core, below-normal priority.

    Receives ROI crops on frame_q, runs PaddleOCR, returns formatted lines on
    result_q. Never touches the GPU (CPU PaddlePaddle build).
    """
    # Cap math-library thread pools BEFORE paddle's DLLs load. The bundled
    # libopenblas / libomp otherwise spawn one thread per core.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    # Defensive: ensure the shared AppData site-packages dir is importable even
    # if spawn did not carry it over in sys.path.
    la = os.environ.get("LOCALAPPDATA", "")
    if la:
        pkg = os.path.join(la, "AxiomAI", "site-packages")
        if os.path.isdir(pkg) and pkg not in sys.path:
            sys.path.insert(0, pkg)

    # Below-normal priority for the whole OCR process so the OS always schedules
    # the main app first when cores are contended.
    if sys.platform == "win32":
        try:
            import ctypes
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass
    else:
        try:
            os.nice(10)
        except Exception:
            pass

    ocr = None
    ocr_retry_at = 0.0
    logged_raw = False
    while not proc_stop.is_set():
        try:
            roi = frame_q.get(timeout=0.3)
        except queue.Empty:
            continue
        if roi is None:                      # sentinel → shutdown
            break
        if ocr is None:
            # A missing/broken install used to be retried (and logged) on every frame.
            # Retry at most every _OCR_RETRY_S and tell the GUI why there is no text.
            now = time.monotonic()
            if now < ocr_retry_at:
                continue
            ocr = _build_ocr()
            if ocr is None:
                ocr_retry_at = now + _OCR_RETRY_S
                _publish_lines(result_q, [_OCR_MISSING_MSG])
                continue
        try:
            img_rgb = _to_rgb(roi)
            result = ocr.ocr(img_rgb)

            if not logged_raw:
                if result and isinstance(result[0], dict):
                    print(f"[OCR child] page keys: {list(result[0].keys())}")
                    print(f"[OCR child] rec_texts: {result[0].get('rec_texts')!r}")
                else:
                    print(f"[OCR child] first result: {repr(result)[:300]}")
                logged_raw = True

            try:
                hls = _build_meta(result, roi, _load_glyph_template())
            except Exception:
                hls = None            # highlight is optional; never lose the text because of it
            _publish_lines(result_q, _parse_ocr_result(result), hls)
        except Exception as exc:
            print(f"[OCR child] frame error: {exc}")


# ── Parent feeder thread ──────────────────────────────────────────────────────

def _drain(q) -> None:
    """Empty a queue without blocking."""
    try:
        while True:
            q.get_nowait()
    except queue.Empty:
        pass


_last_highlights: list | None = None


def _collect_results() -> list[str] | None:
    """Pull the newest result list from the child and publish it; None if nothing new arrived.

    The child sends either ``lines`` or ``(lines, highlights)``; the highlights are kept in
    ``_last_highlights`` for the weapon-state step.
    """
    global _last_highlights
    latest = None
    try:
        while True:
            latest = _result_q.get_nowait()
    except queue.Empty:
        pass
    except Exception:
        return None
    if isinstance(latest, tuple) and len(latest) == 2:
        latest, _last_highlights = latest
    elif latest is not None:
        _last_highlights = None
    if latest is not None:
        with _results_lock:
            _ocr_results[:] = latest
    return latest


# ── Weapon state (OCR text -> confirmed weapon per slot; see core/weapon_state.py) ──
_weapon_lock = threading.Lock()
_weapon_tracker = WeaponStateTracker()


def get_weapon_state() -> dict:
    """Confirmed weapon state: ``{"weapons": {slot: name}, "active", "optic", "version"}`` (thread-safe)."""
    with _weapon_lock:
        return _weapon_tracker.snapshot()


def _step_weapon_state(config, lines: list[str] | None, unchanged: bool) -> None:
    """Feed new OCR lines (if any) and advance the clock; publish the snapshot to ``config.weapon_state``."""
    now = time.monotonic()
    with _weapon_lock:
        before = _weapon_tracker.version
        if lines is not None:
            meta = _last_highlights
            cues, row = (meta.get("cues"), meta.get("row")) if isinstance(meta, dict) else (meta, None)
            attach = meta.get("attach") if isinstance(meta, dict) else None
            _weapon_tracker.update(lines, now, cues, row, attach)
        _weapon_tracker.tick(now, unchanged=unchanged)
        changed = _weapon_tracker.version != before
        snap = _weapon_tracker.snapshot() if changed else None
    if snap is not None:
        try:
            config.weapon_state = snap          # runtime-only, never persisted
        except Exception:
            pass


def _feeder(config: Config, stop_event: threading.Event) -> None:
    """Lightweight parent thread: crop the ROI and shuttle it to the child.

    Does only trivial work (a numpy slice + a ~36 KB queue put) so it never
    blocks the main inference loop on the GIL.
    """
    from .screen_capture import get_preview_frame

    global _roi_image
    log_once: list = []
    _idle_since: float | None = None
    last_sent: np.ndarray | None = None   # last crop shipped to the child

    while not stop_event.is_set():
        t0 = time.perf_counter()

        enabled = getattr(config, "second_inference_mode", "off") == "v1_ocr"
        forced = _scan_flag.is_set()
        if forced:
            _scan_flag.clear()

        active = enabled or forced
        if not active:
            last_sent = None          # first scan after re-enabling always goes through

        if active:
            # Detect and log child crashes before respawning
            if _proc is not None and not _proc.is_alive():
                logger.warning("[OCR] child process died (exit=%s); respawning", _proc.exitcode)
                _kill_proc()
            _ensure_proc()
            _idle_since = None
        elif _proc is not None:
            # Release idle child after timeout
            if _idle_since is None:
                _idle_since = t0
            elif (t0 - _idle_since) > _IDLE_TEARDOWN_S:
                _kill_proc()
                _idle_since = None
                with _weapon_lock:
                    _weapon_tracker.reset()
                try:
                    config.weapon_state = _weapon_tracker.snapshot()
                except Exception:
                    pass

        use_udp = active and bool(getattr(config, "ocr_udp_enabled", False))
        if use_udp:
            _ensure_ocr_udp_receiver(config)
        elif _ocr_udp_receiver is not None:
            _kill_ocr_udp_receiver()

        unchanged = False
        if active:
            if use_udp:
                roi = _get_udp_ocr_frame()
            else:
                frame = get_preview_frame()
                roi = _crop_roi(frame, _roi_from_config(config), log_once) if frame is not None else None
            # An unchanged crop gives the same text, so don't re-run OCR on it
            # (a forced scan always goes through).
            if roi is not None and not forced and last_sent is not None and np.array_equal(roi, last_sent):
                roi = None
                unchanged = True
            if roi is not None:
                try:
                    last_sent = roi.copy()
                    with _roi_image_lock:
                        _roi_image = roi.copy()
                    # Keep only the freshest frame in the 1-slot queue.
                    if _frame_q is not None:
                        _drain(_frame_q)
                        try:
                            _frame_q.put_nowait(roi)
                        except queue.Full:
                            pass
                except Exception as exc:
                    logger.warning("[OCR] feed error: %s", exc)

        new_lines = _collect_results() if _result_q is not None else None
        if active or new_lines is not None:
            _step_weapon_state(config, new_lines, unchanged)

        fps = max(1, min(10, int(getattr(config, "second_inference_fps", 2))))
        elapsed = time.perf_counter() - t0
        interval = 0.2 if not active else max((1.0 / fps) - elapsed, 0.05)
        stop_event.wait(interval)
