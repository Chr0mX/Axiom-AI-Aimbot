"""Find PaddleOCR (installed by Axiom's ``Install PaddleOCR.bat``) and offer to run that installer.

PaddleOCR is not bundled: the installer puts it in ``%LOCALAPPDATA%\\AxiomAI\\site-packages``, which Axiom's
``main.py`` adds to ``sys.path``. The standalone detector does the same here, and - only when OCR is actually
requested and the package is missing - can launch the installer itself. The installer needs administrator
rights (it self-elevates through UAC), network access and several minutes, so it is never started silently
from a non-interactive run: the default asks first, ``--install-ocr`` opts in, ``--no-auto-install`` opts out.
Windows only, and at most one attempt per process.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import subprocess
import sys
from typing import Callable, Optional

logger = logging.getLogger(__name__)

ASK = "ask"
ALWAYS = "always"
NEVER = "never"
MODES = (ASK, ALWAYS, NEVER)

INSTALLER_NAME = "Install PaddleOCR.bat"

_attempted = False          # the installer is started at most once per process


def is_windows() -> bool:
    return os.name == "nt"


def packages_dir() -> Optional[str]:
    """``%LOCALAPPDATA%\\AxiomAI\\site-packages`` (same place as ``main.py`` and the installer), or None."""
    base = os.environ.get("LOCALAPPDATA", "")
    return os.path.join(base, "AxiomAI", "site-packages") if base else None


def ensure_packages_on_path() -> bool:
    """Put the AppData packages dir on ``sys.path`` (idempotent). True when it exists and is on the path."""
    d = packages_dir()
    if not d or not os.path.isdir(d):
        return False
    if d not in sys.path:
        sys.path.insert(0, d)
    importlib.invalidate_caches()
    return True


def paddleocr_available() -> bool:
    """True when ``paddleocr`` can be imported (checked without importing it)."""
    ensure_packages_on_path()
    try:
        return importlib.util.find_spec("paddleocr") is not None
    except (ImportError, ValueError):
        return False


def installer_path() -> Optional[str]:
    from core.paths import project_root
    p = os.path.join(project_root(), INSTALLER_NAME)
    return p if os.path.isfile(p) else None


def run_installer(runner: Callable = subprocess.run) -> bool:
    """Run ``Install PaddleOCR.bat`` in this console and wait for it. Never raises; True if PaddleOCR is then available."""
    bat = installer_path()
    if not is_windows() or bat is None:
        return False
    try:
        # shell=False: cmd /c with the quoted path. The batch file self-elevates and ends with its own 'pause'.
        runner(["cmd", "/c", bat], cwd=os.path.dirname(bat), check=False)
    except Exception as exc:                                  # OSError, KeyboardInterrupt excluded on purpose
        logger.error("could not run %s: %s", INSTALLER_NAME, exc)
        return False
    return paddleocr_available()


def _ask(prompt: str) -> bool:
    try:
        return input(prompt + " [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _interactive() -> bool:
    try:
        return bool(sys.stdin and sys.stdin.isatty())
    except Exception:
        return False


def ensure_paddleocr(mode: str = ASK, confirm: Callable[[str], bool] = _ask,
                     installer: Callable[[], bool] = run_installer,
                     say: Callable[[str], None] = print) -> bool:
    """True when PaddleOCR is (now) importable. Offers/starts the installer according to ``mode``."""
    global _attempted
    if paddleocr_available():
        return True
    if mode == NEVER:
        say("PaddleOCR is not installed (auto-install disabled).")
        return False
    if not is_windows() or installer_path() is None:
        say(f"PaddleOCR is not installed and '{INSTALLER_NAME}' is not available here (Windows only); "
            "install paddlepaddle + paddleocr yourself or use --no-ocr.")
        return False
    if _attempted:
        return False
    if mode != ALWAYS:
        if not _interactive():
            say(f"PaddleOCR is not installed. Run '{INSTALLER_NAME}' (or pass --install-ocr), or use --no-ocr.")
            return False
        if not confirm(f"PaddleOCR is not installed. Run '{INSTALLER_NAME}' now? It needs administrator rights, "
                       "network access and takes several minutes."):
            say("Continuing without OCR.")
            return False
    _attempted = True
    say(f"Running {INSTALLER_NAME} ...")
    ok = installer()
    say("PaddleOCR is now available." if ok else
        "PaddleOCR is still not available after the installer; continuing without OCR.")
    return ok


def reset_attempts() -> None:
    """Forget that the installer was started (tests)."""
    global _attempted
    _attempted = False
