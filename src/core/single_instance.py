"""Keep one Axiom running per user folder.

Two Axiom processes on the same ``user/`` folder fight over everything: the same config.json (each one's
shutdown save overwrites the other's), the UVC / NDI / UDP capture device, the MAKCU COM port, and the Web Control /
Web ESP ports (on Windows a second ``bind`` on a port another program listens on can *succeed*, so the second
server did not even report an error). Nothing used to prevent starting a second copy, by a double-clicked
launcher or by a restart that overlapped the old process.

The guard is an OS-level lock on ``user/axiom.lock`` (``msvcrt.locking`` on Windows, ``flock`` elsewhere), which the
OS drops when the process ends however it ends - a crash, End Task or ``os._exit`` cannot leave a stale lock. The
lock file holds the owner's process id for the message. ``AXIOM_USER_DIR`` gives separate user folders their own
lock, and ``AXIOM_ALLOW_MULTIPLE=1`` switches the guard off (development).

Restart: the restart paths start the new process *before* the old one has exited. The new one is told so
(``AXIOM_RESTARTED=1``) and waits for the lock instead of giving up, which also means it only starts working
once the old process has really released the ports, devices and files.

Pure stdlib; every failure of the guard itself fails open (a broken lock must never stop Axiom from starting).
"""
from __future__ import annotations

import logging
import os
import time
from typing import Callable, Optional

from . import paths

logger = logging.getLogger(__name__)

LOCK_NAME = "axiom.lock"
ENV_ALLOW_MULTIPLE = "AXIOM_ALLOW_MULTIPLE"
ENV_RESTART = "AXIOM_RESTARTED"
DEFAULT_WAIT_S = 3.0          # a plain second launch: long enough for an elevation relaunch hand-over
RESTART_WAIT_S = 30.0         # a restart: the old process still has to finish its shutdown
_LOCK_OFFSET = 1 << 20        # Windows: the byte that is locked lies beyond the pid text, so the pid stays readable


def lock_path() -> str:
    return paths.user_path(LOCK_NAME)


def wait_seconds(environ=None) -> float:
    env = os.environ if environ is None else environ
    return RESTART_WAIT_S if env.get(ENV_RESTART) else DEFAULT_WAIT_S


def guard_enabled(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return not env.get(ENV_ALLOW_MULTIPLE)


class InstanceLock:
    """An exclusive, process-lifetime lock on a file."""

    def __init__(self, path: str):
        self.path = path
        self._fd: Optional[int] = None
        self.failed_open = False            # True when the guard itself broke (the caller carries on without it)

    # ── one attempt ────────────────────────────────────────────────────────────────────────
    def try_acquire(self) -> bool:
        if self._fd is not None:
            return True
        try:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        except OSError as exc:
            logger.warning("[Instance] cannot open the lock file %s: %s - not guarding against a second copy",
                           self.path, exc)
            self.failed_open = True
            return True
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, _LOCK_OFFSET, 0)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if _is_held(exc):
                return False
            logger.warning("[Instance] locking %s failed unexpectedly: %s - not guarding", self.path, exc)
            self.failed_open = True
            return True
        self._fd = fd
        try:
            os.lseek(fd, 0, 0)
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        except OSError:
            pass                               # the pid is only informational
        return True

    # ── with waiting ───────────────────────────────────────────────────────────────────────
    def acquire(self, wait_s: float = 0.0, poll_s: float = 0.2,
                sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> bool:
        deadline = clock() + max(0.0, wait_s)
        while True:
            if self.try_acquire():
                return True
            if clock() >= deadline:
                return False
            sleep(poll_s)

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, _LOCK_OFFSET, 0)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass

    @property
    def held(self) -> bool:
        return self._fd is not None

    def holder_pid(self) -> Optional[int]:
        """The process id written by the current owner (None when unreadable)."""
        try:
            with open(self.path, "r", encoding="ascii", errors="ignore") as fh:
                text = fh.read(32).strip()
            return int(text) if text.isdigit() else None
        except OSError:
            return None


def _is_held(exc: OSError) -> bool:
    """True when ``exc`` means "someone else holds the lock" (as opposed to the lock call itself failing)."""
    import errno
    if isinstance(exc, BlockingIOError):
        return True
    return getattr(exc, "errno", None) in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, getattr(errno, "EDEADLK", -1))


def already_running_message(pid: Optional[int]) -> str:
    who = f" (process {pid})" if pid else ""
    return ("Axiom is already running" + who + ".\n\n"
            "Close the other Axiom window first (look in the taskbar, or end Axiom in Task Manager), "
            "then start it again.")


def report_already_running(pid: Optional[int]) -> None:
    """Tell the user. A message box on Windows (no Qt exists yet at this point), stderr elsewhere."""
    text = already_running_message(pid)
    logger.error("[Instance] %s", text.replace("\n", " "))
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text, "Axiom", 0x00000040 | 0x00040000)   # info icon, topmost
            return
    except Exception:                          # noqa: BLE001
        pass
    print(text)
