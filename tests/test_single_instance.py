"""One Axiom per user folder: the lock holds across processes, frees itself when its owner dies, and a restart waits."""
import os
import subprocess
import sys
import textwrap
import time

import pytest

from core import single_instance as si

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the cross-process cases use fcntl; Windows is covered by the fake-msvcrt tests")

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def _spawn_holder(path, hold_s):
    """A separate process that takes the lock, prints READY and keeps it for ``hold_s`` seconds."""
    code = textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {SRC!r})
        from core.single_instance import InstanceLock
        lock = InstanceLock({str(path)!r})
        assert lock.try_acquire() and lock.held
        print("READY", flush=True)
        time.sleep({hold_s})
    """)
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "READY"
    return proc


@pytest.fixture
def lock_file(tmp_path):
    return str(tmp_path / "axiom.lock")


class TestLockAcrossProcesses:
    def test_a_second_process_is_refused_while_the_first_runs(self, lock_file):
        holder = _spawn_holder(lock_file, 5)
        try:
            mine = si.InstanceLock(lock_file)
            assert mine.try_acquire() is False and not mine.held
            assert mine.holder_pid() == holder.pid                 # the message can name the other process
        finally:
            holder.kill(); holder.wait()

    def test_the_lock_is_free_again_when_the_owner_dies(self, lock_file):
        holder = _spawn_holder(lock_file, 60)
        holder.kill()                                              # End Task: no cleanup code runs
        holder.wait()
        mine = si.InstanceLock(lock_file)
        assert mine.try_acquire() is True and mine.held

    def test_waiting_acquires_once_the_owner_exits(self, lock_file):
        holder = _spawn_holder(lock_file, 1.0)                     # the old process finishing its shutdown
        try:
            mine = si.InstanceLock(lock_file)
            started = time.monotonic()
            assert mine.acquire(wait_s=10.0, poll_s=0.05) is True
            assert 0.5 < time.monotonic() - started < 6.0
        finally:
            holder.kill(); holder.wait()

    def test_waiting_gives_up_after_the_deadline(self, lock_file):
        holder = _spawn_holder(lock_file, 30)
        try:
            mine = si.InstanceLock(lock_file)
            started = time.monotonic()
            assert mine.acquire(wait_s=0.4, poll_s=0.05) is False
            assert time.monotonic() - started < 2.0
        finally:
            holder.kill(); holder.wait()

    def test_the_child_of_a_restart_does_not_inherit_the_lock(self, lock_file):
        """The restart path starts the new process from the old one: it must not keep the lock alive after the old
        one exits (a descriptor passed on to the child would)."""
        mine = si.InstanceLock(lock_file)
        assert mine.try_acquire()
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3)"])
        try:
            mine.release()                                         # the old process lets go (it is exiting)
            other = si.InstanceLock(lock_file)
            assert other.try_acquire() is True                     # the still-running child holds nothing
        finally:
            child.kill(); child.wait()


class TestSameProcess:
    def test_two_locks_on_one_file_exclude_each_other(self, lock_file):
        a, b = si.InstanceLock(lock_file), si.InstanceLock(lock_file)
        assert a.try_acquire() is True
        assert b.try_acquire() is False
        a.release()
        assert b.try_acquire() is True
        b.release()

    def test_acquire_is_idempotent_and_release_is_safe_twice(self, lock_file):
        a = si.InstanceLock(lock_file)
        assert a.try_acquire() and a.try_acquire()
        a.release(); a.release()
        assert not a.held

    def test_pid_is_written_for_the_message(self, lock_file):
        a = si.InstanceLock(lock_file)
        a.try_acquire()
        assert a.holder_pid() == os.getpid()

    def test_an_unwritable_location_fails_open(self, tmp_path):
        a = si.InstanceLock(str(tmp_path / "missing_dir" / "axiom.lock"))
        assert a.try_acquire() is True and a.failed_open is True and not a.held

    def test_waiting_uses_the_injected_clock(self, lock_file):
        holder, waiter = si.InstanceLock(lock_file), si.InstanceLock(lock_file)
        holder.try_acquire()
        now = [0.0]
        sleeps = []
        ok = waiter.acquire(wait_s=1.0, poll_s=0.25, sleep=lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s))[1],
                            clock=lambda: now[0])
        assert ok is False and sleeps == [0.25] * 4


class TestPolicy:
    def test_restart_waits_longer(self):
        assert si.wait_seconds({}) == si.DEFAULT_WAIT_S
        assert si.wait_seconds({si.ENV_RESTART: "1"}) == si.RESTART_WAIT_S > si.DEFAULT_WAIT_S

    def test_can_be_switched_off_for_development(self):
        assert si.guard_enabled({}) is True
        assert si.guard_enabled({si.ENV_ALLOW_MULTIPLE: "1"}) is False

    def test_lock_lives_in_the_user_folder(self, tmp_path):
        assert os.path.dirname(si.lock_path()) == str(tmp_path) or si.lock_path().endswith(si.LOCK_NAME)

    def test_message_names_the_other_process(self):
        assert "process 4242" in si.already_running_message(4242)
        assert "already running" in si.already_running_message(None)


class TestWindowsBranch:
    """msvcrt.locking raises OSError(EACCES) when another process holds the byte; faked here."""

    def _fake_msvcrt(self, monkeypatch, held):
        import types
        calls = []
        fake = types.SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0)

        def locking(fd, mode, nbytes):
            calls.append((mode, nbytes))
            if mode == fake.LK_NBLCK and held[0]:
                raise OSError(13, "Permission denied")
        fake.locking = locking
        monkeypatch.setitem(sys.modules, "msvcrt", fake)
        monkeypatch.setattr(si.os, "name", "nt")
        return calls

    def test_held_means_refused_and_free_means_acquired(self, lock_file, monkeypatch):
        held = [True]
        calls = self._fake_msvcrt(monkeypatch, held)
        a = si.InstanceLock(lock_file)
        assert a.try_acquire() is False
        held[0] = False
        assert a.try_acquire() is True and a.held
        a.release()
        assert (0, 1) in calls                                   # unlocked the same one byte

    def test_other_errors_fail_open(self, lock_file, monkeypatch):
        import types
        fake = types.SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0,
                                     locking=lambda fd, mode, n: (_ for _ in ()).throw(OSError(5, "I/O error")))
        monkeypatch.setitem(sys.modules, "msvcrt", fake)
        monkeypatch.setattr(si.os, "name", "nt")
        a = si.InstanceLock(lock_file)
        assert a.try_acquire() is True and a.failed_open
