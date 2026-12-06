"""apex_detector: frame sources (file sampling/seek, UDP source with a fake receiver)."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from apex_detector.config import DetectorConfig  # noqa: E402
from apex_detector.video import FileSource, UdpSource, fingerprint, open_source, sample_step  # noqa: E402

FPS = 20
N = 60


@pytest.fixture()
def clip(tmp_path):
    """3 s, 20 fps clip; frame i has its index encoded in the top-left pixel value."""
    path = str(tmp_path / "clip.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (64, 48))
    if not w.isOpened():
        pytest.skip("no MJPG writer in this OpenCV build")
    for i in range(N):
        img = np.full((48, 64, 3), 0, np.uint8)
        img[:, :] = (i * 4, i * 4, i * 4)
        w.write(img)
    w.release()
    return path


def test_sample_step():
    assert sample_step(30, 5, 0) == 6
    assert sample_step(30, 0, 0) == 1
    assert sample_step(30, 5, 4) == 4          # every_n wins
    assert sample_step(0, 5, 0) == 1


def test_file_source_samples_on_absolute_grid(clip):
    src = FileSource(clip, sample_fps=5, every_n=0)
    frames = list(src)
    src.close()
    assert src.step == 4
    assert [f.index for f in frames] == list(range(0, N, 4))
    assert frames[1].ts_s == pytest.approx(4 / FPS)
    assert src.duration_s == pytest.approx(N / FPS, abs=0.1)


def test_resume_visits_the_same_frames(clip):
    full = [f.index for f in FileSource(clip, sample_fps=5)]
    src = FileSource(clip, sample_fps=5, start_frame=25)
    resumed = [f.index for f in src]
    src.close()
    assert resumed == [i for i in full if i >= 25]


def test_every_frame_when_sample_fps_zero(clip):
    src = FileSource(clip, sample_fps=0)
    assert len(list(src)) == N
    src.close()


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        FileSource(str(tmp_path / "nope.avi"))


def test_fingerprint_changes_with_file(clip, tmp_path):
    a = fingerprint(clip)
    with open(clip, "ab") as fh:
        fh.write(b"x")
    assert fingerprint(clip) != a


class _FakeReceiver:
    """Delivers a scripted list of (jpeg, id), then nothing."""

    def __init__(self, items):
        self.items = list(items)
        self.stopped = False

    def get_latest_frame_with_id(self, block=False, timeout=None):
        if self.items:
            return self.items.pop(0)
        return None, None

    def stop(self):
        self.stopped = True


def _jpeg(v):
    ok, buf = cv2.imencode(".jpg", np.full((16, 16, 3), v, np.uint8))
    assert ok
    return buf.tobytes()


def test_udp_source_decodes_dedupes_and_ends_on_idle():
    rx = _FakeReceiver([(_jpeg(10), 1), (_jpeg(10), 1), (_jpeg(200), 2), (b"not a jpeg", 3)])
    src = UdpSource(sample_fps=0, idle_timeout_s=0.05, receiver=rx)
    frames = list(src)
    assert [f.index for f in frames] == [0, 1]          # duplicate id and undecodable data skipped
    assert frames[0].image.shape == (16, 16, 3)
    assert frames[1].ts_s >= frames[0].ts_s
    src.close()
    assert rx.stopped


def test_open_source_dispatch(clip):
    cfg = DetectorConfig()
    udp = open_source("udp://127.0.0.1:5601", cfg)
    assert isinstance(udp, UdpSource) and udp.bind_port == 5601 and udp.fingerprint() == "udp://127.0.0.1:5601"
    f = open_source(clip, cfg)
    assert isinstance(f, FileSource)
    f.close()
