"""core.ocr_inference: a missing PaddleOCR install must not be retried (and logged) on every frame."""

import queue
import threading
import time

import numpy as np
import pytest

pytest.importorskip("cv2")

from core import ocr_inference as o  # noqa: E402


def test_publish_lines_drops_oldest_when_full():
    q = queue.Queue(maxsize=2)
    for i in range(4):
        o._publish_lines(q, [str(i)])
    assert list(q.queue) == [["2"], ["3"]]


def test_missing_paddleocr_is_tried_once_and_explained(monkeypatch):
    attempts = []
    monkeypatch.setattr(o, "_build_ocr", lambda: attempts.append(1))      # returns None = unavailable
    frames, results, stop = queue.Queue(), queue.Queue(maxsize=4), threading.Event()
    for _ in range(6):
        frames.put(np.zeros((29, 314, 3), np.uint8))
    t = threading.Thread(target=o._child_main, args=(frames, results, stop), daemon=True)
    t.start()
    deadline = time.time() + 5
    while frames.qsize() and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(0.2)
    stop.set()
    t.join(3)
    assert len(attempts) == 1
    assert results.get_nowait() == [o._OCR_MISSING_MSG]
