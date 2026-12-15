# model_catalog.py
"""Model catalogue: list the detection models published in the models repository and download them.

The models live outside this repository, as assets of one rolling GitHub release (see
docs/MODEL_CATALOG.md), next to a ``manifest.json`` that describes them. This module fetches that
manifest, says which entries are already in ``Model/`` / ``Model_Hud/``, and downloads missing ones.

Pure Python (stdlib only, no Qt / onnxruntime / win32 imports), so the Qt page, the Web Control server
and the unit tests all use the same code. Both UIs *poll* the shared state below (the same
start-then-poll shape as the TensorRT conversion job in app_controller), so there is one threading
implementation, not one per UI.

Trust model: a model file is loaded by onnxruntime, so it is treated as untrusted input.
  * the source is hardcoded (``CATALOG_REPO``); the only override is the ``AXIOM_MODEL_CATALOG_URL``
    environment variable, which is honoured for loopback addresses only (tests / local development);
  * every URL, redirect hops included, must be https on an allow-listed GitHub host;
  * file names from the manifest must be bare ``*.onnx`` names (no paths, no Windows device names);
  * a download is written to a ``.part`` file, checked against the manifest's size and SHA-256, and
    only then renamed into place. An existing file is never overwritten;
  * callers pass a catalogue file name, never a URL or a path.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Callable

from .paths import hud_model_dir, model_dir, user_path
from .version_utils import parse_version

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Source
# --------------------------------------------------------------------------------------

CATALOG_REPO = "Chr0mX/axiom-models"
CATALOG_TAG = "models"                     # one rolling release that holds every asset + the manifest
MANIFEST_NAME = "manifest.json"
ENV_BASE_URL = "AXIOM_MODEL_CATALOG_URL"   # tests / local development only; loopback addresses only

ALLOWED_HOSTS = frozenset({
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

SCHEMA_VERSION = 1
KINDS = ("model", "hud")                   # model -> Model/, hud -> Model_Hud/

MAX_MANIFEST_BYTES = 1 << 20               # 1 MiB
MAX_MODEL_BYTES = 2 << 30                  # GitHub's per-asset limit
MAX_NAME_LEN = 128
FREE_SPACE_MARGIN = 64 << 20               # keep this much free on top of the model itself
CHUNK_BYTES = 256 * 1024
MANIFEST_TIMEOUT_S = 10.0
DOWNLOAD_TIMEOUT_S = 30.0                  # per socket read
STALE_AFTER_S = 6 * 3600                   # refresh a cached catalogue older than this
RETRY_AFTER_S = 300                        # ...but not again within this long after an attempt (offline)
_PROGRESS_INTERVAL_S = 0.1

CACHE_FILE = "model_catalog.json"

_RESERVED_WINDOWS = frozenset({"CON", "PRN", "AUX", "NUL"}
                              | {f"COM{i}" for i in range(1, 10)}
                              | {f"LPT{i}" for i in range(1, 10)})
_BAD_NAME_CHARS = re.compile(r'[\x00-\x1f<>:"/\\|?*]')
_ASSET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

STATUS_DOWNLOADED = "downloaded"
STATUS_AVAILABLE = "available"
STATUS_DIFFERS = "differs"
STATUS_DOWNLOADING = "downloading"


class CatalogError(Exception):
    """A catalogue problem that is shown to the user as plain text."""


class DownloadCancelled(CatalogError):
    """The user cancelled a running download."""


# --------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CatalogEntry:
    file: str                 # local file name, e.g. "Apex_16k_640_Y26s.onnx"
    asset: str                # release asset name (GitHub rewrites spaces etc., so it is stored separately)
    kind: str                 # "model" -> Model/, "hud" -> Model_Hud/
    size: int                 # bytes
    sha256: str               # lower-case hex
    game: str = ""
    input: str = ""           # e.g. "640" or "1280"
    precision: str = ""       # "FP16" / "FP32"
    classes: int | None = None
    description: str = ""
    min_app_version: str = ""

    def directory(self) -> str:
        return hud_model_dir() if self.kind == "hud" else model_dir()

    def to_dict(self) -> dict:
        return asdict(self)


def is_safe_file_name(name) -> bool:
    """True for a bare ``*.onnx`` file name that is safe to create inside Model/ on any OS."""
    if not isinstance(name, str) or not name or len(name) > MAX_NAME_LEN:
        return False
    if _BAD_NAME_CHARS.search(name) or name != name.strip() or name.startswith(".") or name.endswith("."):
        return False
    if os.path.basename(name) != name or not name.lower().endswith(".onnx"):
        return False
    return name.split(".")[0].upper() not in _RESERVED_WINDOWS


def default_asset_name(file_name: str) -> str:
    """The asset name used when a manifest entry has no ``asset``: letters, digits, ``.``, ``_``, ``-``."""
    return re.sub(r"[^A-Za-z0-9._-]", ".", file_name).lstrip(".")


def _text(value, limit: int = 200) -> str:
    return value.strip()[:limit] if isinstance(value, str) else ""


def _parse_entry(raw) -> CatalogEntry:
    """One manifest item -> CatalogEntry, or CatalogError saying what is wrong with it."""
    if not isinstance(raw, dict):
        raise CatalogError("entry is not an object")
    file_name = raw.get("file")
    if not is_safe_file_name(file_name):
        raise CatalogError(f"unsafe or invalid file name {str(file_name)[:60]!r}")
    asset = raw.get("asset") or default_asset_name(file_name)
    if not isinstance(asset, str) or not _ASSET_RE.match(asset) or len(asset) > 200:
        raise CatalogError(f"invalid asset name for {file_name}")
    kind = raw.get("kind", "model")
    if kind not in KINDS:
        raise CatalogError(f"unknown kind {str(kind)[:20]!r} for {file_name}")
    size = raw.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= MAX_MODEL_BYTES:
        raise CatalogError(f"invalid size for {file_name}")
    digest = raw.get("sha256")
    digest = digest.lower() if isinstance(digest, str) else ""
    if not _SHA256_RE.match(digest):
        raise CatalogError(f"invalid sha256 for {file_name}")
    classes = raw.get("classes")
    if isinstance(classes, bool) or not isinstance(classes, int) or classes < 0:
        classes = None
    input_px = raw.get("input", "")
    return CatalogEntry(
        file=file_name, asset=asset, kind=kind, size=size, sha256=digest,
        game=_text(raw.get("game"), 60),
        input=str(input_px)[:20] if isinstance(input_px, (int, str)) and not isinstance(input_px, bool) else "",
        precision=_text(raw.get("precision"), 10),
        classes=classes,
        description=_text(raw.get("description"), 300),
        min_app_version=_text(raw.get("min_app_version"), 20),
    )


def parse_manifest(data) -> tuple[list[CatalogEntry], list[str]]:
    """Validate a decoded manifest. Bad entries are skipped (and described in the returned warnings);
    a manifest that is not usable at all raises CatalogError."""
    if not isinstance(data, dict):
        raise CatalogError("manifest is not a JSON object")
    if data.get("schema") != SCHEMA_VERSION:
        raise CatalogError(f"unsupported manifest schema {data.get('schema')!r} (this app reads {SCHEMA_VERSION})")
    items = data.get("models")
    if not isinstance(items, list):
        raise CatalogError("manifest has no 'models' list")
    entries: list[CatalogEntry] = []
    warnings: list[str] = []
    seen: set[tuple[str, str]] = set()
    for raw in items:
        try:
            entry = _parse_entry(raw)
        except CatalogError as exc:
            warnings.append(str(exc))
            continue
        key = (entry.kind, entry.file.lower())
        if key in seen:
            warnings.append(f"duplicate entry {entry.file}")
            continue
        seen.add(key)
        entries.append(entry)
    return entries, warnings


# --------------------------------------------------------------------------------------
# URLs
# --------------------------------------------------------------------------------------

def _override_base() -> str | None:
    """The env override, but only when it points at a loopback address."""
    raw = os.environ.get(ENV_BASE_URL, "").strip()
    if not raw:
        return None
    parts = urllib.parse.urlsplit(raw)
    if parts.scheme in ("http", "https") and parts.hostname in _LOOPBACK_HOSTS:
        return raw.rstrip("/")
    logger.warning("[ModelCatalog] ignoring %s: only loopback addresses are accepted", ENV_BASE_URL)
    return None


def base_url() -> str:
    return _override_base() or f"https://github.com/{CATALOG_REPO}/releases/download/{CATALOG_TAG}"


def manifest_url() -> str:
    return f"{base_url()}/{MANIFEST_NAME}"


def asset_url(entry: CatalogEntry) -> str:
    return f"{base_url()}/{urllib.parse.quote(entry.asset)}"


def check_url(url: str) -> None:
    """Raise CatalogError unless ``url`` is https on an allow-listed host (or loopback with the override set)."""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    if parts.username or parts.password:
        raise CatalogError("URL with credentials refused")
    if _override_base() and host in _LOOPBACK_HOSTS and parts.scheme in ("http", "https"):
        return
    if parts.scheme != "https" or host not in ALLOWED_HOSTS:
        raise CatalogError(f"refused to contact {host or url[:40]!r}")


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Re-checks every redirect hop (GitHub redirects release downloads to a CDN host)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _app_version() -> str:
    try:
        from version import __version__
        return str(__version__)
    except Exception:
        return "0"


def _open(url: str, timeout: float):
    check_url(url)
    request = urllib.request.Request(url, headers={
        "User-Agent": f"Axiom-AI-Aimbot/{_app_version()}",
        "Accept": "application/octet-stream, application/json",
    })
    return urllib.request.build_opener(_SafeRedirect()).open(request, timeout=timeout)


def fetch_manifest(timeout: float = MANIFEST_TIMEOUT_S) -> tuple[list[CatalogEntry], list[str]]:
    """Download and validate the manifest. Raises CatalogError with a readable message on any failure."""
    try:
        with _open(manifest_url(), timeout) as response:
            body = response.read(MAX_MANIFEST_BYTES + 1)
    except CatalogError:
        raise
    except urllib.error.HTTPError as exc:
        raise CatalogError(f"catalogue not available (HTTP {exc.code})") from exc
    except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as exc:
        raise CatalogError(f"could not reach the catalogue: {getattr(exc, 'reason', exc)}") from exc
    if len(body) > MAX_MANIFEST_BYTES:
        raise CatalogError("manifest is too large")
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise CatalogError("manifest is not valid JSON") from exc
    return parse_manifest(data)


# --------------------------------------------------------------------------------------
# Cache (so the list still shows offline)
# --------------------------------------------------------------------------------------

def _cache_path() -> str:
    return user_path(CACHE_FILE)


def save_cache(entries: list[CatalogEntry], fetched_at: float, source: str) -> None:
    payload = {"schema": SCHEMA_VERSION, "fetched_at": fetched_at, "source": source,
               "models": [e.to_dict() for e in entries]}
    path = _cache_path()
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1)
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning("[ModelCatalog] could not write the catalogue cache: %s", exc)
        try:
            os.remove(tmp)
        except OSError:
            pass


def load_cache() -> tuple[list[CatalogEntry], float, str]:
    """(entries, fetched_at, source) from the cache; ([], 0.0, "") when there is none. The cached entries
    are validated again, so a hand-edited cache file cannot smuggle in an unsafe name."""
    try:
        with open(_cache_path(), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        entries, _ = parse_manifest(data)
        fetched_at = data.get("fetched_at")
        return entries, float(fetched_at) if isinstance(fetched_at, (int, float)) else 0.0, _text(data.get("source"))
    except (OSError, ValueError, CatalogError, TypeError):
        return [], 0.0, ""


# --------------------------------------------------------------------------------------
# Local status
# --------------------------------------------------------------------------------------

def entry_status(entry: CatalogEntry, directory: str | None = None) -> str:
    """downloaded: the file is in place with the catalogue's size. available: it is not. differs: a file
    with that name exists but has another size (not touched by the app). Only an ``os.stat``, so it is
    cheap enough for a UI refresh; the SHA-256 is checked when the file is downloaded."""
    path = os.path.join(directory or entry.directory(), entry.file)
    try:
        if not os.path.isfile(path):
            return STATUS_AVAILABLE
        return STATUS_DOWNLOADED if os.path.getsize(path) == entry.size else STATUS_DIFFERS
    except OSError:
        return STATUS_AVAILABLE


def is_compatible(entry: CatalogEntry, app_version: str | None = None) -> bool:
    """False when the entry needs a newer Axiom than the one running."""
    if not entry.min_app_version:
        return True
    return parse_version(app_version or _app_version()) >= parse_version(entry.min_app_version)


# --------------------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------------------

def download_entry(entry: CatalogEntry, directory: str | None = None,
                   progress: Callable[[int, int], None] | None = None,
                   cancel: threading.Event | None = None,
                   timeout: float = DOWNLOAD_TIMEOUT_S) -> str:
    """Download ``entry`` into ``directory`` and return the final path. Raises CatalogError (or
    DownloadCancelled). Writes ``.<file>.part`` first and renames it only after the size and SHA-256
    match, so a failed or cancelled download never leaves a half-written model behind."""
    directory = directory or entry.directory()
    os.makedirs(directory, exist_ok=True)
    dest = os.path.join(directory, entry.file)
    if os.path.exists(dest):
        if os.path.isfile(dest) and os.path.getsize(dest) == entry.size:
            return dest
        raise CatalogError(f"a different file named {entry.file} already exists")
    try:
        if shutil.disk_usage(directory).free < entry.size + FREE_SPACE_MARGIN:
            raise CatalogError("not enough free disk space")
    except OSError:
        pass  # cannot tell; the write itself reports a real shortage

    part = os.path.join(directory, f".{entry.file}.part")
    digest = hashlib.sha256()
    written = 0
    last_report = 0.0
    try:
        with _open(asset_url(entry), timeout) as response:
            declared = response.headers.get("Content-Length")
            if declared and declared.isdigit() and int(declared) != entry.size:
                raise CatalogError("the server's file size does not match the catalogue")
            with open(part, "wb") as out:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise DownloadCancelled("cancelled")
                    chunk = response.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > entry.size:
                        raise CatalogError("the server sent more data than the catalogue lists")
                    digest.update(chunk)
                    out.write(chunk)
                    now = time.monotonic()
                    if progress is not None and now - last_report >= _PROGRESS_INTERVAL_S:
                        last_report = now
                        progress(written, entry.size)
                out.flush()
                os.fsync(out.fileno())
        if written != entry.size:
            raise CatalogError("download incomplete")
        if digest.hexdigest() != entry.sha256:
            raise CatalogError("checksum mismatch: the downloaded file is not the catalogued one")
        if os.path.exists(dest):          # appeared while we were downloading
            raise CatalogError(f"a file named {entry.file} appeared during the download")
        os.replace(part, dest)
        if progress is not None:
            progress(written, entry.size)
        return dest
    except CatalogError:
        raise
    except urllib.error.HTTPError as exc:
        raise CatalogError(f"download failed (HTTP {exc.code})") from exc
    except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as exc:
        raise CatalogError(f"download failed: {getattr(exc, 'reason', exc)}") from exc
    finally:
        try:
            os.remove(part)               # gone already after a successful rename
        except OSError:
            pass


# --------------------------------------------------------------------------------------
# Shared state (polled by the Qt page and the Web Control routes)
# --------------------------------------------------------------------------------------

_lock = threading.Lock()
_cancel = threading.Event()
_catalog: dict = {"entries": [], "warnings": [], "error": "", "fetched_at": 0.0,
                  "source": "", "loading": False, "loaded_cache": False, "last_attempt": 0.0}
_download: dict = {"running": False, "done": False, "success": None, "message": "",
                   "file": "", "bytes": 0, "total": 0, "run_id": 0}


def _ensure_cache_loaded() -> None:
    with _lock:
        if _catalog["loaded_cache"]:
            return
        _catalog["loaded_cache"] = True
        if _catalog["entries"]:
            return
    entries, fetched_at, source = load_cache()
    with _lock:
        if not _catalog["entries"]:
            _catalog.update(entries=entries, fetched_at=fetched_at, source=source)


def catalog_is_stale() -> bool:
    _ensure_cache_loaded()
    with _lock:
        return _catalog["fetched_at"] <= 0 or time.time() - _catalog["fetched_at"] > STALE_AFTER_S


def should_auto_refresh() -> bool:
    """True when a page open should start a refresh by itself: the list is missing or stale *and* the
    last attempt (successful or not) was long enough ago, so being offline does not cost a failed
    request on every page open."""
    if not catalog_is_stale():
        return False
    with _lock:
        return time.time() - _catalog["last_attempt"] > RETRY_AFTER_S


def _refresh_worker() -> None:
    try:
        entries, warnings = fetch_manifest()
        now = time.time()
        for message in warnings:
            logger.warning("[ModelCatalog] skipped a manifest entry: %s", message)
        with _lock:
            _catalog.update(entries=entries, warnings=warnings, error="", fetched_at=now, source=base_url())
        save_cache(entries, now, base_url())
    except CatalogError as exc:
        with _lock:
            _catalog["error"] = str(exc)
    except Exception as exc:  # a catalogue problem must never take the app down
        logger.warning("[ModelCatalog] refresh failed", exc_info=True)
        with _lock:
            _catalog["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with _lock:
            _catalog["loading"] = False


def refresh_catalog(blocking: bool = False) -> bool:
    """Fetch the manifest. Returns False when a refresh is already running. With ``blocking=False`` the
    work happens on a daemon thread; poll :func:`catalog_snapshot` for the result."""
    _ensure_cache_loaded()
    with _lock:
        if _catalog["loading"]:
            return False
        _catalog["loading"] = True
        _catalog["last_attempt"] = time.time()
    if blocking:
        _refresh_worker()
    else:
        threading.Thread(target=_refresh_worker, daemon=True, name="model-catalog-refresh").start()
    return True


def catalog_snapshot() -> dict:
    """JSON-friendly view for the UIs: every entry with its local status, plus load state."""
    _ensure_cache_loaded()
    with _lock:
        entries = list(_catalog["entries"])
        state = {k: _catalog[k] for k in ("error", "fetched_at", "source", "loading")}
        state["warnings"] = list(_catalog["warnings"])
        busy = _download["file"] if _download["running"] else ""
    rows = []
    for entry in entries:
        status = entry_status(entry)
        if busy and busy == entry.file and status != STATUS_DOWNLOADED:
            status = STATUS_DOWNLOADING
        row = entry.to_dict()
        row.update(status=status, compatible=is_compatible(entry))
        rows.append(row)
    return {"entries": rows, **state}


def _find_entry(file_name: str) -> CatalogEntry | None:
    with _lock:
        for entry in _catalog["entries"]:
            if entry.file == file_name:
                return entry
    return None


def _download_worker(entry: CatalogEntry) -> None:
    def on_progress(done: int, total: int) -> None:
        with _lock:
            _download.update(bytes=done, total=total)

    success, message = False, ""
    try:
        download_entry(entry, progress=on_progress, cancel=_cancel)
        success, message = True, "downloaded"
    except DownloadCancelled:
        message = "cancelled"
    except CatalogError as exc:
        message = str(exc)
    except Exception as exc:
        logger.warning("[ModelCatalog] download failed", exc_info=True)
        message = f"{type(exc).__name__}: {exc}"
    finally:
        with _lock:
            _download.update(running=False, done=True, success=success, message=message)


def start_download(file_name: str) -> dict:
    """Start downloading one catalogue entry by file name. One download at a time.
    Returns ``{"ok": True}`` or ``{"ok": False, "reason": ...}`` (not_found / already_running /
    already_downloaded / name_conflict / needs_newer_app)."""
    _ensure_cache_loaded()
    entry = _find_entry(file_name)
    if entry is None:
        return {"ok": False, "reason": "not_found"}
    if not is_compatible(entry):
        return {"ok": False, "reason": "needs_newer_app"}
    status = entry_status(entry)
    if status == STATUS_DOWNLOADED:
        return {"ok": False, "reason": "already_downloaded"}
    if status == STATUS_DIFFERS:
        return {"ok": False, "reason": "name_conflict"}
    with _lock:
        if _download["running"]:
            return {"ok": False, "reason": "already_running"}
        _cancel.clear()
        _download.update(running=True, done=False, success=None, message="", file=entry.file,
                         bytes=0, total=entry.size, run_id=_download["run_id"] + 1)
    threading.Thread(target=_download_worker, args=(entry,), daemon=True, name="model-download").start()
    return {"ok": True}


def download_status() -> dict:
    with _lock:
        return dict(_download)


def cancel_download() -> dict:
    with _lock:
        running = _download["running"]
    if running:
        _cancel.set()
    return {"ok": running}


def reset_state() -> None:
    """Forget all in-memory state (tests)."""
    _cancel.clear()
    with _lock:
        _catalog.update(entries=[], warnings=[], error="", fetched_at=0.0, source="", loading=False,
                        loaded_cache=False, last_attempt=0.0)
        _download.update(running=False, done=False, success=None, message="", file="", bytes=0, total=0, run_id=0)
