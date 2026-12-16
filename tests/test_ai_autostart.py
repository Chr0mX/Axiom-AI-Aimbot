"""core/ai_autostart.py: the AI loop (and with it capture / the UDP receiver) starts once a model shows up."""
import threading
import types


from core import ai_autostart as aa


def resolve(path):
    import os
    return (path, None) if path and os.path.exists(path) else (None, "not_found")


class Starter:
    def __init__(self, ok=True):
        self.calls = []
        self.ok = ok
        self.done = threading.Event()

    def __call__(self, path):
        self.calls.append(path)
        self.done.set()
        return self.ok


def cfg(path, running=False, **kw):
    return types.SimpleNamespace(Running=running, model_path=path, inference_paused=False, model_load_error="", **kw)


def wait(starter):
    assert starter.done.wait(2)


def test_no_model_file_does_nothing(tmp_path):
    a, s = aa.AiAutoStarter(), Starter()
    assert a.tick(cfg(str(tmp_path / "missing.onnx")), resolve, s) is False
    assert s.calls == []


def test_model_appearing_later_starts_once(tmp_path):
    m = tmp_path / "m.onnx"
    a, s, c = aa.AiAutoStarter(), Starter(), cfg(str(m))
    assert a.tick(c, resolve, s) is False
    m.write_bytes(b"x" * 10)                       # downloaded / copied in
    assert a.tick(c, resolve, s) is True
    wait(s)
    assert s.calls == [str(m)]
    assert a.tick(c, resolve, s) is False          # same file: not again


def test_running_loop_is_left_alone(tmp_path):
    m = tmp_path / "m.onnx"
    m.write_bytes(b"x")
    a, s = aa.AiAutoStarter(), Starter()
    assert a.tick(cfg(str(m), running=True), resolve, s) is False


def test_failed_start_is_not_retried_every_second(tmp_path):
    m = tmp_path / "m.onnx"
    m.write_bytes(b"x")
    a, s, c = aa.AiAutoStarter(), Starter(ok=False), cfg(str(m))
    assert a.tick(c, resolve, s) is True
    wait(s)
    for _ in range(20):
        assert a.tick(c, resolve, s) is False
    assert len(s.calls) == 1


def test_changed_model_file_is_tried_again(tmp_path):
    m = tmp_path / "m.onnx"
    m.write_bytes(b"x")
    a, s, c = aa.AiAutoStarter(), Starter(ok=False), cfg(str(m))
    a.tick(c, resolve, s)
    wait(s)
    import time
    time.sleep(0.05)
    while a._starting:                              # let the worker thread finish
        time.sleep(0.01)
    m.write_bytes(b"yy")                           # a different file now
    s.done.clear()
    assert a.tick(c, resolve, s) is True


def test_startup_attempt_is_not_repeated(tmp_path):
    m = tmp_path / "m.onnx"
    m.write_bytes(b"x")
    a, s = aa.AiAutoStarter(), Starter()
    a.note_attempt(str(m))                         # main.py is already starting it
    assert a.tick(cfg(str(m)), resolve, s) is False


def test_stopped_on_purpose_stays_stopped_until_the_model_changes(tmp_path):
    m = tmp_path / "m.onnx"
    m.write_bytes(b"x")
    a, s, c = aa.AiAutoStarter(), Starter(), cfg(str(m))
    a.note_stopped(str(m))
    assert a.tick(c, resolve, s) is False
    other = tmp_path / "other.onnx"
    other.write_bytes(b"z")
    c.model_path = str(other)                      # the user picks another model
    assert a.tick(c, resolve, s) is True
    wait(s)


def test_pending_tensorrt_build_is_not_started_nor_remembered(tmp_path):
    m = tmp_path / "m.onnx"
    m.write_bytes(b"x")
    a, s, c = aa.AiAutoStarter(), Starter(), cfg(str(m))
    building = [True]
    assert a.tick(c, resolve, s, lambda p: not building[0]) is False
    building[0] = False                            # engine now cached
    assert a.tick(c, resolve, s, lambda p: not building[0]) is True
    wait(s)


def test_conversion_in_progress_blocks_start(tmp_path):
    m = tmp_path / "m.onnx"
    m.write_bytes(b"x")
    c = cfg(str(m))
    c.inference_paused = True
    assert aa.AiAutoStarter().tick(c, resolve, Starter()) is False


def test_successful_start_clears_the_no_model_notice(tmp_path):
    m = tmp_path / "m.onnx"
    m.write_bytes(b"x")
    c = cfg(str(m))
    c.model_load_error = aa.NO_MODEL_MESSAGE
    s = Starter()
    aa.AiAutoStarter().tick(c, resolve, s)
    wait(s)
    import time
    for _ in range(100):
        if not c.model_load_error:
            break
        time.sleep(0.01)
    assert c.model_load_error == ""


def test_file_key_of_missing_or_empty():
    assert aa.file_key(None) is None and aa.file_key("/definitely/not/here.onnx") is None
