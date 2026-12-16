"""Install PaddleOCR and PaddlePaddle 3.x (CPU) into the shared AxiomAI packages dir.

Packages are written to:
    %LOCALAPPDATA%\\AxiomAI\\site-packages

This location survives app reinstalls and is isolated from other Python
environments on the machine.  Axiom picks the packages up at startup via
sys.path injection in session_utils.py.

Usage (from project root): run 'Install PaddleOCR.bat', or
    src\\python\\python.exe src\\install_paddleocr_local.py

It must run under Axiom's embedded Python (src\\python\\python.exe): that folder
is put FIRST on sys.path by main.py, so every compiled package written there
(numpy, paddle, ...) has to match the embedded interpreter's ABI (cp311). If the
script is started with another Python it re-launches itself under the embedded
one, and packages left behind by a wrong-ABI run are removed before installing.
"""

from __future__ import annotations

__version__ = "1.0"

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

# ── Install target ────────────────────────────────────────────────────────────
_LOCALAPPDATA = os.environ.get("LOCALAPPDATA", "")
if not _LOCALAPPDATA:
    print("[ERROR] LOCALAPPDATA environment variable is not set.", file=sys.stderr)
    sys.exit(1)

PACKAGES_DIR = Path(_LOCALAPPDATA) / "AxiomAI" / "site-packages"

# paddlepaddle 3.3.0 CPU (PyPI) + latest paddleocr.
# CPU build has no CUDA dependency and is numpy-2.x compatible.
# OneDNN is disabled at runtime via paddle.set_flags (env vars are ignored
# by the PIR executor in 3.x).
# Do NOT use paddlepaddle==2.6.2: it requires numpy<2 and will downgrade
# numpy in the shared site-packages dir, breaking cv2 which needs numpy 2.x.
PADDLE_INDEX    = ""
PADDLE_PACKAGE  = "paddlepaddle==3.3.0"
PADDLEOCR_PACKAGES = [
    "paddleocr",
]


# ── Output helpers ────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    print(f"[INFO] {msg}")


def warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def error(msg: str) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)


def pause_exit() -> None:
    try:
        input("Press Enter to exit...")
    except EOFError:
        pass


def fail(msg: str, code: int = 1) -> None:
    error(msg)
    pause_exit()
    sys.exit(code)


# ── Interpreter / ABI guard ───────────────────────────────────────────────────
# Axiom's main.py puts PACKAGES_DIR FIRST on sys.path. Packages installed there by
# a different Python (3.12/3.13 instead of the embedded 3.11) shadow the vendored
# ones and crash start-up ("No module named numpy._core._multiarray_umath").

_RELAUNCH_ENV = "AXIOM_PADDLE_RELAUNCHED"
_ABI_RE = re.compile(r"\.(?:cpython-|cp)(\d{2,3})-")


def python_tag(version_info=None) -> str:
    vi = version_info or sys.version_info
    return f"cp{vi[0]}{vi[1]}"


def embedded_python() -> Optional[Path]:
    """<Axiom>/src/python/python.exe if it exists (this file lives in <Axiom>/src)."""
    p = Path(__file__).resolve().parent / "python" / "python.exe"
    return p if p.is_file() else None


def _same_exe(a: str, b: Path) -> bool:
    try:
        return os.path.normcase(str(Path(a).resolve())) == os.path.normcase(str(b.resolve()))
    except OSError:
        return False


def relaunch_under_embedded(runner: Callable = subprocess.run, argv=None,
                            current: Optional[str] = None) -> Optional[int]:
    """Re-run this script with the embedded Python when started by another interpreter.

    Returns the child's exit code, or None when no relaunch is needed/possible."""
    emb = embedded_python()
    if emb is None or os.environ.get(_RELAUNCH_ENV) == "1":
        return None
    if _same_exe(current or sys.executable, emb):
        return None
    warn(f"Started with {current or sys.executable}, not Axiom's embedded Python.")
    warn(f"Re-running under {emb} so the packages match Axiom's Python version.")
    env = dict(os.environ, **{_RELAUNCH_ENV: "1"})
    res = runner([str(emb), str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)], env=env)
    return int(getattr(res, "returncode", 1))


def _file_tag(name: str) -> Optional[str]:
    m = _ABI_RE.search(name)
    return f"cp{m.group(1)}" if m else None


def find_foreign_abi_packages(packages_dir: Path, tag: str) -> list:
    """Top-level entries of packages_dir (plus their .libs / .dist-info) holding compiled files built for
    another Python version than ``tag``. Pure-Python packages are never reported."""
    packages_dir = Path(packages_dir)
    if not packages_dir.is_dir():
        return []
    foreign: dict = {}                                         # top-level import name -> path
    for entry in sorted(packages_dir.iterdir()):
        if entry.name.endswith((".dist-info", ".libs", ".egg-info")) or entry.name == "__pycache__":
            continue
        if entry.is_file():
            t = _file_tag(entry.name)
            if t and t != tag:
                foreign[entry.name] = entry
            continue
        for _root, _dirs, files in os.walk(entry):
            if any((_file_tag(f) or tag) != tag for f in files):
                foreign[entry.name] = entry
                break
    if not foreign:
        return []
    out = list(foreign.values())
    for name in list(foreign):
        libs = packages_dir / f"{name}.libs"
        if libs.is_dir():
            out.append(libs)
    for info in sorted(packages_dir.glob("*.dist-info")):
        try:
            record = (info / "RECORD").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        tops = {line.split(",", 1)[0].replace("\\", "/").split("/", 1)[0] for line in record.splitlines() if line}
        if tops & set(foreign):
            out.append(info)
    return out


def remove_foreign_abi_packages(packages_dir: Path, tag: str) -> list:
    """Delete what find_foreign_abi_packages() reports. Returns the paths removed."""
    removed = []
    for p in find_foreign_abi_packages(packages_dir, tag):
        try:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            removed.append(p)
            warn(f"Removed {p.name} (built for another Python version than {tag})")
        except OSError as exc:
            warn(f"Could not remove {p}: {exc}")
    return removed


# ── Subprocess helpers ────────────────────────────────────────────────────────

def run(cmd: list) -> None:
    display = " ".join(f'"{c}"' if " " in str(c) else str(c) for c in cmd)
    log(f"Running: {display}")
    subprocess.run(cmd, check=True)


def _build_inject(snippet: str) -> str:
    return f"import sys; sys.path.insert(0, {str(PACKAGES_DIR)!r}); " + snippet


def _run_check(snippet: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", _build_inject(snippet)],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


# ── Detection ─────────────────────────────────────────────────────────────────

def is_paddleocr_importable() -> bool:
    out = _run_check("import paddleocr; print(paddleocr.__version__)")
    return bool(out)


def is_axiom_runtime_importable() -> bool:
    """numpy and cv2 must still import with PACKAGES_DIR first on sys.path (as main.py does)."""
    return bool(_run_check("import numpy, cv2; print(numpy.__version__)"))


def is_paddle_importable() -> bool:
    out = _run_check("import paddle; print(paddle.__version__)")
    return bool(out)


# ── Installation ──────────────────────────────────────────────────────────────

def _pip(packages: list, upgrade: bool = True, extra_index: str = "") -> None:
    # PyPI is the primary index for fast dependency resolution.
    # Paddle's CN CDN is added as an extra index only when needed for the CUDA wheel.
    cmd = [
        sys.executable, "-m", "pip", "install",
        "--target", str(PACKAGES_DIR),
        "-i", "https://pypi.org/simple",
    ]
    if upgrade:
        cmd.append("--upgrade")
    if extra_index:
        cmd += ["--extra-index-url", extra_index]
    cmd.extend(packages)
    run(cmd)


def install_paddleocr() -> None:
    log(f"Installing PaddlePaddle CPU ({PADDLE_PACKAGE})...")
    log("  Index : https://pypi.org/simple")
    _pip([PADDLE_PACKAGE])
    log(f"Installing: {', '.join(PADDLEOCR_PACKAGES)}")
    _pip(PADDLEOCR_PACKAGES)


# ── Verification ──────────────────────────────────────────────────────────────

def verify_installation() -> None:
    log("Verifying installation...")
    checks = [
        ("numpy + cv2 import (Axiom start-up)", is_axiom_runtime_importable, True),
        ("paddle importable",    is_paddle_importable,    True),
        ("paddleocr importable", is_paddleocr_importable, True),
    ]
    all_ok = True
    for name, fn, required in checks:
        ok = fn()
        if ok:
            log(f"  [OK]      {name}")
        else:
            log(f"  [MISSING] {name}")
            all_ok = False

    if not all_ok:
        warn("")
        warn("One or more required components are missing. Common causes:")
        warn("  1. Network error downloading packages")
        warn("  2. Axiom has not been restarted since installation")
        warn("  3. A package was built for another Python version than Axiom's (cp311).")
        warn(f"     Delete the affected folders in {PACKAGES_DIR} and run 'Install PaddleOCR.bat'.")
    else:
        log("PaddleOCR installation complete.")


def print_next_steps() -> None:
    log("")
    log("=== Next Steps ===")
    log(f"1. Packages installed to: {PACKAGES_DIR}")
    log("2. Restart Axiom")
    log("3. Inference page → General Parameters → enable 'Second Inference (OCR)'")
    log("4. Capture page → 'Inferred Text' section will show live OCR results")
    log("")


# ── Entry point ───────────────────────────────────────────────────────────────

def ensure_packages_dir() -> None:
    try:
        PACKAGES_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        fail(f"Cannot create packages directory {PACKAGES_DIR}: {e}")
    log(f"Install target  : {PACKAGES_DIR}")


def main() -> None:
    rc = relaunch_under_embedded()
    if rc is not None:
        sys.exit(rc)
    ensure_packages_dir()
    log(f"Python          : {sys.executable}")
    log("")
    # A previous run under a different Python leaves packages Axiom cannot load; clear them first.
    remove_foreign_abi_packages(PACKAGES_DIR, python_tag())

    paddle_ver = _run_check("import paddle; print(paddle.__version__)")
    ocr_ver    = _run_check("import paddleocr; print(paddleocr.__version__)")
    if paddle_ver and ocr_ver:
        is_gpu_build = _run_check("import paddle; print(paddle.is_compiled_with_cuda())") == "True"
        is_wrong_ver = not paddle_ver.startswith("3.")
        need_reinstall = is_wrong_ver or is_gpu_build
        if not need_reinstall:
            log("PaddleOCR is already installed at the correct versions.")
            log(f"  paddle version    : {paddle_ver}")
            log(f"  paddleocr version : {ocr_ver}")
            print_next_steps()
            return
        if is_gpu_build:
            warn(f"Installed paddle {paddle_ver} is the GPU build — switching to CPU.")
        else:
            warn(f"Installed paddle {paddle_ver} is not 3.x — reinstalling.")
        warn("Reinstalling...")

    install_paddleocr()
    log("")
    verify_installation()
    print_next_steps()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        error("Interrupted by user.")
        pause_exit()
        sys.exit(1)
    except Exception as exc:
        error(f"Unexpected error: {exc}")
        import traceback
        traceback.print_exc()
        pause_exit()
        sys.exit(1)
