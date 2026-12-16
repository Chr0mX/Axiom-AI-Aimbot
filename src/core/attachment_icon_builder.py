"""Build the attachment icon library (``user/attachment_icons/``) from the user's own icon pack.

Pure Python plus cv2/numpy; no Qt and no SVG library. The caller passes ``render(svg_bytes, size)``, a
function that draws one SVG and returns its opacity as a ``(size, size)`` uint8 mask (the glyph is the
opaque part) or ``None``. The GUI passes Qt's SVG renderer (``gui/.../attachment_icons_build.py``),
``tools/build_attachment_templates.py`` passes cairosvg; tests pass a fake.

The pack is a zip or an extracted folder holding ``metadata/manifest_audit.csv`` (columns ``file``,
``display_name``, ``category``, ``variant``, optional ``new_archive_path``) and ``icons/**/*.svg``. A zip
is read member by member and never extracted, so an archive cannot write outside the output folder.
``user/`` is not part of the repository: no artwork is ever committed or shipped.
"""
from __future__ import annotations

import csv
import io
import json
import os
import zipfile
from dataclasses import dataclass

import numpy as np

SIZE = 64
MAX_SVG_BYTES = 512 * 1024
MAX_SVGS = 400                     # a sane pack has a few dozen; refuse an archive bomb
_MANIFEST = "metadata/manifest_audit.csv"
_INDEX = "index.json"


class BuildError(Exception):
    """The pack cannot be used; ``str(e)`` is a message fit to show the user."""


@dataclass
class BuildResult:
    out_dir: str
    icons: int          # PNG masks listed in index.json
    items: int          # distinct attachments
    skipped: int        # manifest rows that could not be used
    written: int        # PNGs written this run (the rest were kept)


def _read_pack(source: str):
    """-> (manifest text, {relative svg path: bytes}) from a zip or a folder."""
    svgs: dict = {}
    if os.path.isdir(source):
        mpath = os.path.join(source, "metadata", "manifest_audit.csv")
        if not os.path.isfile(mpath):
            raise BuildError("metadata/manifest_audit.csv not found in that folder")
        with open(mpath, encoding="utf-8-sig") as f:
            manifest = f.read()
        for root, _dirs, files in os.walk(os.path.join(source, "icons")):
            for name in files:
                path = os.path.join(root, name)
                if name.lower().endswith(".svg") and os.path.getsize(path) <= MAX_SVG_BYTES and len(svgs) < MAX_SVGS:
                    with open(path, "rb") as f:
                        svgs[os.path.relpath(path, source).replace(os.sep, "/")] = f.read()
        return manifest, svgs
    if not os.path.isfile(source):
        raise BuildError("the icon pack was not found")
    try:
        z = zipfile.ZipFile(source)
    except (zipfile.BadZipFile, OSError):
        raise BuildError("that file is not a readable zip archive") from None
    with z:
        members = [(i.filename.replace("\\", "/"), i) for i in z.infolist()]
        found = next(((n, i) for n, i in members if n.endswith(_MANIFEST)), None)
        if found is None:
            raise BuildError("metadata/manifest_audit.csv not found in the archive")
        mname, minfo = found
        if minfo.file_size > 4 * 1024 * 1024:
            raise BuildError("the manifest is unreasonably large")
        prefix = mname[: -len(_MANIFEST)]
        try:
            manifest = z.read(minfo).decode("utf-8-sig")
        except (UnicodeDecodeError, zipfile.BadZipFile, OSError):
            raise BuildError("the manifest could not be read") from None
        for n, info in members:
            if (n.startswith(prefix + "icons/") and n.lower().endswith(".svg") and ".." not in n.split("/")
                    and info.file_size <= MAX_SVG_BYTES and len(svgs) < MAX_SVGS):
                try:
                    svgs[n[len(prefix):]] = z.read(info)
                except (zipfile.BadZipFile, OSError):
                    continue
    return manifest, svgs


def _safe_name(text: str) -> bool:
    """A folder or file stem that cannot leave the output folder."""
    return bool(text) and text not in (".", "..") and not any(c in text for c in "/\\:\0") and len(text) < 120


def build_library(source: str, out_dir: str, render, force: bool = False, progress=None) -> BuildResult:
    """Render every manifest icon into ``out_dir`` and write ``index.json``.

    Existing PNGs are kept unless ``force``. Raises ``BuildError`` for an unusable pack. ``progress`` is an
    optional ``callable(done, total)``.
    """
    import cv2

    manifest, svgs = _read_pack(source)
    rows = list(csv.DictReader(io.StringIO(manifest)))
    if not svgs or not rows:
        raise BuildError("the archive holds no icons or an empty manifest")
    entries: list = []
    skipped = written = 0
    for n, row in enumerate(rows):
        if progress:
            progress(n, len(rows))
        fname = (row.get("file") or "").strip()
        name = (row.get("display_name") or "").strip()
        cat = (row.get("category") or "").strip()
        rel = (row.get("new_archive_path") or "").strip().replace("\\", "/")
        stem = os.path.splitext(os.path.basename(fname.replace("\\", "/")))[0]
        data = svgs.get(rel) or next((v for k, v in svgs.items() if k.endswith("/" + fname)), None)
        if not (name and _safe_name(cat) and _safe_name(stem)) or data is None:
            skipped += 1
            continue
        png = os.path.join(out_dir, cat, stem + ".png")
        if force or not os.path.exists(png):
            try:
                mask = render(data, SIZE)
            except Exception:                 # one bad SVG must not sink the whole pack
                mask = None
            if mask is None or getattr(mask, "shape", None) != (SIZE, SIZE):
                skipped += 1
                continue
            os.makedirs(os.path.dirname(png), exist_ok=True)
            if not cv2.imwrite(png, np.ascontiguousarray(mask, dtype=np.uint8)):
                skipped += 1
                continue
            written += 1
        entries.append({"file": f"{cat}/{stem}.png", "name": name, "category": cat,
                        "variant": (row.get("variant") or "standard").strip() or "standard"})
    if progress:
        progress(len(rows), len(rows))
    if not entries:
        raise BuildError("none of the icons could be drawn")
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, _INDEX + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "icons": entries}, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, os.path.join(out_dir, _INDEX))
    return BuildResult(out_dir, len(entries), len({(e["category"], e["name"]) for e in entries}), skipped, written)


def library_status(directory: str) -> tuple[int, int]:
    """(icons, items) listed in ``directory``'s ``index.json``; (0, 0) when none was built."""
    try:
        with open(os.path.join(directory, _INDEX), encoding="utf-8") as f:
            icons = json.load(f).get("icons", [])
        return len(icons), len({(e.get("category"), e.get("name")) for e in icons})
    except (OSError, ValueError, AttributeError):
        return 0, 0
