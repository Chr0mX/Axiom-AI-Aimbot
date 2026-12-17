"""Data collection: save copies of the raw captured frame to ``user/data_collection/`` (pure Python + numpy, cv2 lazy).

While the AI loop runs, ``Collector.tick()`` is called once per detection frame. A pure ``Policy`` decides whether
this frame is saved (collection on, aiming, start delay, interval, minimum confidence, frame changed, image cap, free
disk space); only then is the frame copied and handed to one background writer thread, so aiming never waits on disk.

Layout: ``user/data_collection/<dd-mm-yy>/<name>_<HH-MM-SS>.png|jpg``. ``<name>`` is the user's variable (sanitized) or
a random token chosen when collection is switched on. The base folder is fixed: no setting can point it elsewhere.
Images are written to a temporary file and renamed, so a crash never leaves a half image. The frame saved is the
un-annotated detection-region frame (overlays are only baked into the preview copy).

Nothing here uploads anything; ``user/`` is git-ignored. See ``docs/DATA_COLLECTION.md``.
"""
from __future__ import annotations

import logging
import os
import queue
import secrets
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional

import numpy as np

from .logging_config import log_throttled

logger = logging.getLogger(__name__)

BASE_DIR_NAME = "data_collection"
FORMATS = ("png", "jpg")
SIG_SIZE = 24                      # change detection compares 24x24 grayscale thumbnails
EVAL_MIN_INTERVAL_S = 0.05         # the policy is evaluated at most 20 times a second
DISK_CHECK_S = 5.0
QUEUE_SIZE = 4
MAX_WRITE_FAILURES = 5             # consecutive failed writes before collection stops itself
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


def base_dir() -> str:
    from .paths import user_path
    return user_path(BASE_DIR_NAME)


# ── names and paths ─────────────────────────────────────────────────────────────────────────────

def sanitize_name(text: Any, max_len: int = 40) -> str:
    """ASCII letters, digits, ``-`` and ``_`` only (spaces become ``_``); never a path, a dot-name or a Windows device
    name. Empty in, empty out (the caller then picks a random name)."""
    s = "".join("_" if ch == " " else ch for ch in str(text or ""))
    s = "".join(ch for ch in s if ch.isascii() and (ch.isalnum() or ch in "-_"))
    s = s.strip("-_")[:max_len].strip("-_")
    if s.lower() in _RESERVED:
        s = "_" + s
    return s


def random_name() -> str:
    return secrets.token_hex(3)


def date_folder(when: datetime) -> str:
    return when.strftime("%d-%m-%y")


def target_path(base: str, when: datetime, name: str, ext: str,
                exists: Callable[[str], bool] = os.path.exists) -> str:
    """``<base>/<dd-mm-yy>/<name>_<HH-MM-SS>.<ext>``; a clash within the same second gets ``_2``, ``_3`` ..."""
    folder = os.path.join(base, date_folder(when))
    stem = f"{name}_{when.strftime('%H-%M-%S')}"
    path = os.path.join(folder, f"{stem}.{ext}")
    n = 2
    while exists(path):
        path = os.path.join(folder, f"{stem}_{n}.{ext}")
        n += 1
        if n > 9999:
            break
    return path


# ── change detection ────────────────────────────────────────────────────────────────────────────

def frame_signature(frame: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """A 24x24 grayscale thumbnail (block means of a 96x96 sample), or ``None`` for an unusable frame."""
    if frame is None or getattr(frame, "ndim", 0) < 2 or frame.shape[0] < 2 or frame.shape[1] < 2:
        return None
    ys = np.linspace(0, frame.shape[0] - 1, SIG_SIZE * 4).astype(np.intp)
    xs = np.linspace(0, frame.shape[1] - 1, SIG_SIZE * 4).astype(np.intp)
    sample = frame[np.ix_(ys, xs)].astype(np.float32)
    if sample.ndim == 3:
        sample = sample[:, :, :3].mean(axis=2)
    return sample.reshape(SIG_SIZE, 4, SIG_SIZE, 4).mean(axis=(1, 3))


def changed_pct(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference of two signatures as a percentage of the full 0-255 range."""
    return float(np.abs(a - b).mean() / 255.0 * 100.0)


# ── policy ──────────────────────────────────────────────────────────────────────────────────────

@dataclass
class Decision:
    save: bool
    reason: str
    stop: str = ""                 # non-empty: collection must stop now, this is the message for the user
    sig: Optional[np.ndarray] = None


def _free_gb(path: str) -> float:
    probe = path
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    return shutil.disk_usage(probe or ".").free / (1024.0 ** 3)


def _num(config: Any, name: str, default: float) -> float:
    try:
        v = float(getattr(config, name, default))
    except (TypeError, ValueError):
        return default
    return v if v == v and abs(v) != float("inf") else default


class Policy:
    """Decides, per detection frame, whether to save. Pure: the clock and the free-space probe are injected."""

    def __init__(self, free_gb: Callable[[], float] = None) -> None:
        self._free_gb = free_gb or (lambda: _free_gb(base_dir()))
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.last_save_t = float("-inf")
        self.last_sig: Optional[np.ndarray] = None
        self._last_eval_t = float("-inf")
        self._last_disk_t = float("-inf")

    def decide(self, config: Any, now: float, aiming: bool, aim_since: float, best_conf: float, n_boxes: int,
               sig_provider: Callable[[], Optional[np.ndarray]]) -> Decision:
        if not getattr(config, "data_collection_enabled", False):
            return Decision(False, "off")
        max_images = int(_num(config, "data_collection_max_images", 0))
        if max_images > 0 and self.count >= max_images:
            return Decision(False, "limit", stop=f"Stopped: reached the limit of {max_images} images.")
        if now - self._last_disk_t >= DISK_CHECK_S:
            self._last_disk_t = now
            min_free = _num(config, "data_collection_min_free_gb", 0.0)
            if min_free > 0:
                try:
                    free = self._free_gb()
                except OSError:
                    free = float("inf")
                if free < min_free:
                    return Decision(False, "disk", stop=f"Stopped: less than {min_free:g} GB free on the disk.")
        if getattr(config, "data_collection_only_while_aiming", True) and not aiming:
            return Decision(False, "not aiming")
        delay = _num(config, "data_collection_start_delay_s", 0.0)
        if aiming and delay > 0 and aim_since > 0 and now - aim_since < delay:
            return Decision(False, "start delay")
        if now < self.last_save_t:                     # the wall clock moved back: don't wait for it to catch up
            self.last_save_t = float("-inf")
        if now - self.last_save_t < max(0.0, _num(config, "data_collection_interval_ms", 1000.0)) / 1000.0:
            return Decision(False, "interval")
        if now - self._last_eval_t < EVAL_MIN_INTERVAL_S:
            return Decision(False, "interval")
        self._last_eval_t = now
        min_conf = _num(config, "data_collection_min_confidence", 0.0)
        if min_conf > 0 and (n_boxes <= 0 or best_conf * 100.0 + 1e-6 < min_conf):
            return Decision(False, "confidence")
        sig = None
        if getattr(config, "data_collection_skip_unchanged", True) and self.last_sig is not None:
            sig = sig_provider()
            if sig is None:
                return Decision(False, "no frame")
            if changed_pct(self.last_sig, sig) < _num(config, "data_collection_change_pct", 2.0):
                return Decision(False, "unchanged")
        return Decision(True, "ok", sig=sig)

    def commit(self, now: float, sig: Optional[np.ndarray]) -> None:
        self.last_save_t = now
        if sig is not None:
            self.last_sig = sig
        self.count += 1


# ── writer ──────────────────────────────────────────────────────────────────────────────────────

@dataclass
class _Job:
    frame: np.ndarray
    when: datetime
    name: str
    ext: str
    quality: int


def encode_image(frame: np.ndarray, ext: str, quality: int) -> Optional[bytes]:
    """BGRA/BGR ndarray -> PNG/JPG bytes (``cv2.imencode``, so non-ASCII paths are no problem on Windows)."""
    import cv2
    bgr = np.ascontiguousarray(frame[:, :, :3]) if frame.ndim == 3 and frame.shape[2] >= 3 else frame
    if ext == "jpg":
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    else:
        ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])   # level 1: fast, still lossless
    return buf.tobytes() if ok else None


class _Writer(threading.Thread):
    def __init__(self, config: Any, base: str) -> None:
        super().__init__(name="DataCollectionWriter", daemon=True)
        self.config = config
        self.base = base
        self.jobs: "queue.Queue[Optional[_Job]]" = queue.Queue(maxsize=QUEUE_SIZE)
        self.saved = 0
        self.failures = 0

    def run(self) -> None:
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                self._write(job)
                self.failures = 0
            except Exception:
                self.failures += 1
                log_throttled(logger, "data_collection_write", logging.WARNING,
                              "[DataCollection] could not save an image", exc_info=True)
                self.config.data_collection_status = "Could not save an image (see the log)"
                if self.failures >= MAX_WRITE_FAILURES:
                    self.config.data_collection_enabled = False
                    self.config.data_collection_status = "Stopped: saving keeps failing (see the log)."

    def _write(self, job: _Job) -> None:
        data = encode_image(job.frame, job.ext, job.quality)
        if data is None:
            raise ValueError("image encoding failed")
        path = target_path(self.base, job.when, job.name, job.ext)
        folder = os.path.dirname(path)
        os.makedirs(folder, exist_ok=True)
        tmp = os.path.join(folder, "." + os.path.basename(path) + ".part")
        try:
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        self.saved += 1
        self.config.data_collection_count = self.saved
        self.config.data_collection_folder = folder
        self.config.data_collection_status = f"Saved {self.saved} image(s), last: {os.path.basename(path)}"


# ── collector ───────────────────────────────────────────────────────────────────────────────────

class Collector:
    """Owned by ``ai_logic_loop``. ``tick()`` is cheap when nothing is to be saved."""

    def __init__(self, base: Optional[str] = None, policy: Optional[Policy] = None) -> None:
        self._base = base
        self.policy = policy or Policy()
        self._writer: Optional[_Writer] = None
        self._active = False
        self._name = ""

    @property
    def active(self) -> bool:
        return self._active

    # runtime status lives on the config so the GUI can read it (unpersisted)
    @staticmethod
    def _set_stat(config: Any, count: Optional[int] = None, status: Optional[str] = None,
                  folder: Optional[str] = None) -> None:
        if count is not None:
            config.data_collection_count = count
        if status is not None:
            config.data_collection_status = status
        if folder is not None:
            config.data_collection_folder = folder

    def _drain_writer(self) -> int:
        """Let the writer finish what is queued (a few images, well under a second) and stop it. Returns the saved count."""
        w, self._writer = self._writer, None
        if w is None:
            return 0
        if w.is_alive():
            try:
                w.jobs.put(None, timeout=1.0)
            except queue.Full:
                pass
            w.join(timeout=2.0)
        return w.saved

    def _start_session(self, config: Any) -> None:
        self._drain_writer()
        self._name = sanitize_name(getattr(config, "data_collection_name", "")) or random_name()
        self.policy.reset()
        self._writer = _Writer(config, self._base or base_dir())
        self._writer.start()
        self._active = True
        self._set_stat(config, 0, "Collecting. Waiting for the first image.", self._base or base_dir())
        logger.info("[DataCollection] started (name '%s')", self._name)

    def _end_session(self, config: Any, message: str = "") -> None:
        self._active = False
        saved = self._drain_writer()                       # the final status is written after the last image
        if not message:                                   # keep a stop reason the writer / policy already set
            current = str(getattr(config, "data_collection_status", ""))
            message = current if current.startswith("Stopped") else f"Stopped. {saved} image(s) saved."
        self._set_stat(config, count=saved, status=message)
        logger.info("[DataCollection] stopped, %d image(s) saved", saved)

    def tick(self, config: Any, aiming: bool, aim_since: float, confidences, now: float,
             with_frame: Callable[[Callable[[np.ndarray], Any]], Any]) -> Optional[Decision]:
        """One detection frame. ``with_frame(fn)`` runs ``fn(frame)`` on the frame these detections came from (under
        the capture lock) and returns its result, or ``None`` when that frame is gone."""
        enabled = bool(getattr(config, "data_collection_enabled", False))
        if enabled and not self._active:
            self._start_session(config)
        elif not enabled:
            if self._active:
                self._end_session(config)
            return None
        try:
            best = max((float(c) for c in confidences), default=0.0) if confidences is not None else 0.0
            n = len(confidences) if confidences is not None else 0
        except (TypeError, ValueError):
            best, n = 0.0, 0
        decision = self.policy.decide(config, now, aiming, aim_since, best, n,
                                      lambda: with_frame(frame_signature))
        if decision.stop:
            config.data_collection_enabled = False
            self._end_session(config, decision.stop)
            return decision
        if not decision.save:
            return decision
        sig = decision.sig if decision.sig is not None else with_frame(frame_signature)
        frame = with_frame(lambda f: f.copy())
        if frame is None or sig is None:
            return Decision(False, "no frame")
        job = _Job(frame, datetime.fromtimestamp(now), self._name,
                   "jpg" if str(getattr(config, "data_collection_format", "png")).lower() == "jpg" else "png",
                   int(_num(config, "data_collection_jpg_quality", 90)))
        try:
            self._writer.jobs.put_nowait(job)
        except queue.Full:                       # the disk is behind: skip this frame, never block the loop
            return Decision(False, "writer busy")
        self.policy.commit(now, sig)
        return decision

    def close(self, config: Any = None) -> None:
        """The AI loop is ending: finish what is queued and stop the writer."""
        if config is not None and self._active:
            self._end_session(config)
        else:
            self._drain_writer()
        self._active = False


__all__ = ["Collector", "Policy", "Decision", "sanitize_name", "random_name", "target_path", "frame_signature",
           "changed_pct", "encode_image", "base_dir", "FORMATS", "BASE_DIR_NAME"]
