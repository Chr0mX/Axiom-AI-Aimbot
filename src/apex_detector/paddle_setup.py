"""Find PaddleOCR (installed by Axiom's ``Install PaddleOCR.bat``) and offer to run that installer.

PaddleOCR is not bundled: the installer puts it in ``%LOCALAPPDATA%\\AxiomAI\\site-packages``, which Axiom's
``main.py`` adds to ``sys.path``. The standalone detector does the same here, and - only when OCR is actually
requested and the package is missing - can launch the installer itself. The installer needs administrator
rights (it self-elevates through UAC), network access and several minutes, so it is never started silently
from a non-interactive run: the default asks first, ``--install-ocr`` opts in, ``--no-auto-install`` opts out.
Windows only, and at most one attempt per process.

That folder is shared with Axiom's own start-up (and the TensorRT installer) and holds packages built for
Axiom's embedded Python (3.11). It is therefore only *appended* to ``sys.path`` (the running interpreter's own
numpy/cv2 always win) and only when its compiled packages match this interpreter's ABI; run the detector with
``src\\python\\python.exe`` on Windows.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import re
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


_ABI_RE = re.compile(r"\.(?:cpython-|cp)(\d{2,3})-")
_PROBE_PACKAGES = ("numpy", "paddle", "cv2")


def python_tag() -> str:
    return f"cp{sys.version_info[0]}{sys.version_info[1]}"


def abi_mismatch(pkg_dir: Optional[str] = None, tag: Optional[str] = None) -> Optional[str]:
    """The foreign ABI tag (e.g. 'cp311') of compiled files in the packages dir, or None when they match,
    or there are none to judge by. Only a few big packages are probed (first compiled file each)."""
    pkg_dir = pkg_dir or packages_dir()
    tag = tag or python_tag()
    if not pkg_dir or not os.path.isdir(pkg_dir):
        return None
    for name in _PROBE_PACKAGES:
        top = os.path.join(pkg_dir, name)
        for _root, _dirs, files in os.walk(top):
            for f in files:
                m = _ABI_RE.search(f)
                if m:
                    found = f"cp{m.group(1)}"
                    if found != tag:
                        return found
                    break
            else:
                continue
            break
    return None


def ensure_packages_on_path() -> bool:
    """Append the AppData packages dir to ``sys.path`` (idempotent) when it exists and matches this Python's ABI."""
    d = packages_dir()
    if not d or not os.path.isdir(d) or abi_mismatch(d):
        return False
    if d not in sys.path:
        sys.path.append(d)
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
    foreign = abi_mismatch()
    if foreign:
        say(f"The packages in {packages_dir()} are built for {foreign}, but this is {python_tag()}. "
            "Run the detector with Axiom's own Python: src\\python\\python.exe tools\\apex_detector.py ...")
        return False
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
