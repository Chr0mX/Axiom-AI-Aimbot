"""Frame sources: a recorded file (OpenCV, ffmpeg fallback) or a UDP MJPEG stream.

Every source yields ``Frame(image_bgr, ts_s, index)``. For a file ``index`` is the
absolute frame number and the sampling grid is ``index % step == 0``, so a run
resumed at ``start_frame`` visits exactly the frames an uninterrupted run would.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Iterator, Optional

import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray   # BGR uint8
    ts_s: float         # position in the recording (stream: seconds since start)
    index: int          # absolute frame number (stream: running count)


def sample_step(fps: float, sample_fps: float, every_n: int) -> int:
    """Frames to advance per analysed sample."""
    if every_n and every_n > 0:
        return int(every_n)
    if not sample_fps or sample_fps <= 0 or fps <= 0:
        return 1
    return max(1, int(round(fps / sample_fps)))


def probe(path: str) -> dict:
    """ffprobe summary ({fps, duration_s, width, height}); empty dict if unavailable."""
    exe = shutil.which("ffprobe")
    if not exe or not os.path.isfile(path):
        return {}
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,r_frame_rate,duration:format=duration", "-of", "json", path],
            capture_output=True, text=True, timeout=30, check=True).stdout
        info = json.loads(out)
        st = (info.get("streams") or [{}])[0]
        num, _, den = str(st.get("r_frame_rate", "0/1")).partition("/")
        fps = float(num) / float(den or 1) if float(den or 1) else 0.0
        dur = st.get("duration") or (info.get("format") or {}).get("duration") or 0
        return {"fps": fps, "duration_s": float(dur), "width": int(st.get("width", 0)),
                "height": int(st.get("height", 0))}
    except (OSError, ValueError, subprocess.SubprocessError, ZeroDivisionError):
        return {}


def fingerprint(path: str) -> str:
    """Identify a recording for checkpoint validation (path + size + mtime)."""
    try:
        st = os.stat(path)
        return f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        return f"{os.path.abspath(path)}|?|?"


class FileSource:
    """Sequential, sampled reader for a recording."""

    def __init__(self, path: str, sample_fps: float = 5.0, every_n: int = 0,
                 start_frame: int = 0) -> None:
        self.path = path
        self.sample_fps = sample_fps
        self.every_n = every_n
        self.start_frame = max(0, int(start_frame))
        self.fps = 0.0
        self.total_frames = 0
        self.step = 1
        self._cap: Optional[cv2.VideoCapture] = None
        self._open()

    # -- setup ---------------------------------------------------------------
    def _open(self) -> None:
        if not os.path.isfile(self.path):
            raise FileNotFoundError(self.path)
        cap = cv2.VideoCapture(self.path)
        meta = probe(self.path)
        if cap.isOpened():
            self._cap = cap
            self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or float(meta.get("fps") or 0.0) or 30.0
            self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        else:
            cap.release()
            if not meta or not shutil.which("ffmpeg"):
                raise RuntimeError(f"cannot open video: {self.path}")
            self.fps = float(meta.get("fps") or 30.0)
            self._meta = meta
        self.step = sample_step(self.fps, self.sample_fps, self.every_n)

    @property
    def duration_s(self) -> float:
        return self.total_frames / self.fps if self.fps and self.total_frames else 0.0

    def fingerprint(self) -> str:
        return fingerprint(self.path)

    # -- iteration -----------------------------------------------------------
    def __iter__(self) -> Iterator[Frame]:
        if self._cap is not None:
            yield from self._iter_opencv()
        else:
            yield from self._iter_ffmpeg()

    def _iter_opencv(self) -> Iterator[Frame]:
        cap = self._cap
        assert cap is not None
        idx = self.start_frame
        if idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        while True:
            if idx % self.step != 0:
                if not cap.grab():          # skipped frames are only grabbed, not decoded to BGR
                    return
                idx += 1
                continue
            ok, img = cap.read()
            if not ok or img is None:
                return
            yield Frame(img, idx / self.fps, idx)
            idx += 1

    def _iter_ffmpeg(self) -> Iterator[Frame]:     # pragma: no cover - needs a codec OpenCV lacks
        meta = self._meta
        w, h = int(meta.get("width") or 0), int(meta.get("height") or 0)
        if not w or not h:
            raise RuntimeError(f"cannot determine size of {self.path}")
        out_fps = self.fps / self.step
        start_s = self.start_frame / self.fps
        cmd = [shutil.which("ffmpeg") or "ffmpeg", "-v", "error", "-ss", f"{start_s:.3f}", "-i", self.path,
               "-vf", f"fps={out_fps:.6f}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        size = w * h * 3
        n = 0
        try:
            while proc.stdout is not None:
                buf = proc.stdout.read(size)
                if len(buf) < size:
                    return
                img = np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
                idx = self.start_frame + n * self.step
                yield Frame(img, idx / self.fps, idx)
                n += 1
        finally:
            proc.kill()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class UdpSource:
    """Frames from an OBS ``udp_stream_filter``-style MJPEG-over-UDP stream.

    Timestamps are seconds since the first received frame. The stream ends when no
    frame arrives for ``idle_timeout_s`` or ``stop()`` is called.
    """

    def __init__(self, bind_ip: str = "0.0.0.0", bind_port: int = 5600, sample_fps: float = 5.0,
                 idle_timeout_s: float = 5.0, receiver=None) -> None:
        self.bind_ip, self.bind_port = bind_ip, bind_port
        self.sample_fps = sample_fps
        self.idle_timeout_s = idle_timeout_s
        self.fps = 0.0
        self.total_frames = 0
        self.duration_s = 0.0
        self._receiver = receiver
        self._stop = False

    def fingerprint(self) -> str:
        return f"udp://{self.bind_ip}:{self.bind_port}"

    def _ensure_receiver(self):
        if self._receiver is None:
            from core.udp_receiver import UdpJpegReceiver     # lazy: sockets only when used
            self._receiver = UdpJpegReceiver(self.bind_ip, self.bind_port)
            self._receiver.start()
        return self._receiver

    def stop(self) -> None:
        self._stop = True

    def __iter__(self) -> Iterator[Frame]:
        rx = self._ensure_receiver()
        interval = 1.0 / self.sample_fps if self.sample_fps and self.sample_fps > 0 else 0.0
        t0: Optional[float] = None
        last_id = None
        last_emit = -1e9
        last_rx = time.perf_counter()
        n = 0
        while not self._stop:
            jpeg, fid = rx.get_latest_frame_with_id(block=True, timeout=0.5)
            now = time.perf_counter()
            if jpeg is None or fid == last_id:
                if now - last_rx > self.idle_timeout_s:
                    return
                continue
            last_id, last_rx = fid, now
            if t0 is None:
                t0 = now
            ts = now - t0
            if interval and ts - last_emit < interval:
                continue
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            last_emit = ts
            yield Frame(img, ts, n)
            n += 1

    def close(self) -> None:
        self._stop = True
        if self._receiver is not None:
            try:
                self._receiver.stop()
            except Exception:                # best-effort teardown
                pass


def open_source(spec: str, cfg, start_frame: int = 0):
    """``udp://host:port`` -> UdpSource, anything else is a file path."""
    if spec.lower().startswith("udp://"):
        hostport = spec[6:]
        host, _, port = hostport.rpartition(":")
        return UdpSource(host or "0.0.0.0", int(port or 5600), cfg.sample_fps, cfg.udp_idle_timeout_s)
    return FileSource(spec, cfg.sample_fps, cfg.sample_every_n, start_frame)
