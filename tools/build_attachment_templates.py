"""Build the attachment icon library from your own icon pack (dev tool, offline).

    pip install cairosvg            # only this tool needs it, the app never imports it
    python tools/build_attachment_templates.py --source Apex_Attachment_Icons_Categorized_v2.zip

``--source`` is the pack's zip or an extracted folder. It must hold ``icons/<Category>/*.svg`` and
``metadata/manifest_audit.csv`` (columns ``file, display_name, category, variant``). Each SVG is drawn
as a 64x64 mask (the glyph's opacity) into ``<Axiom>/user/attachment_icons/<Category>/<file>.png`` and
listed in ``index.json``; ``core/attachment_icons.py`` reads that folder to name the attachments in the
OCR1 HUD boxes. ``user/`` is not part of the repository: no artwork is ever committed or shipped.

The zip is read member by member (never extracted), only ``icons/**/*.svg`` and the manifest are
touched, and cairosvg is left at its safe default (no external resources). Existing PNGs are kept
unless ``--force``.
"""
import argparse
import csv
import io
import json
import os
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

SIZE = 64
MAX_SVG_BYTES = 512 * 1024


def _read_source(source: str):
    """-> (manifest text, {relative svg path: bytes})."""
    svgs: dict = {}
    if os.path.isdir(source):
        with open(os.path.join(source, "metadata", "manifest_audit.csv"), encoding="utf-8-sig") as f:
            manifest = f.read()
        for root, _dirs, files in os.walk(os.path.join(source, "icons")):
            for name in files:
                if name.lower().endswith(".svg"):
                    path = os.path.join(root, name)
                    if os.path.getsize(path) <= MAX_SVG_BYTES:
                        with open(path, "rb") as f:
                            svgs[os.path.relpath(path, source).replace(os.sep, "/")] = f.read()
        return manifest, svgs
    with zipfile.ZipFile(source) as z:
        names = z.namelist()
        mname = next((n for n in names if n.replace("\\", "/").endswith("metadata/manifest_audit.csv")), None)
        if mname is None:
            raise SystemExit("manifest_audit.csv not found in the archive")
        manifest = z.read(mname).decode("utf-8-sig")
        prefix = mname[: -len("metadata/manifest_audit.csv")]
        for info in z.infolist():
            n = info.filename.replace("\\", "/")
            if (n.startswith(prefix + "icons/") and n.lower().endswith(".svg")
                    and ".." not in n.split("/") and info.file_size <= MAX_SVG_BYTES):
                svgs[n[len(prefix):]] = z.read(info)
    return manifest, svgs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="icon pack zip or extracted folder")
    ap.add_argument("--out", help="output folder (default: user/attachment_icons)")
    ap.add_argument("--force", action="store_true", help="overwrite PNGs that already exist")
    a = ap.parse_args()
    try:
        import cairosvg
    except ImportError:
        print("cairosvg is needed to draw the SVGs: pip install cairosvg")
        return 1
    import numpy as np

    from core.paths import user_path

    out_dir = a.out or user_path("attachment_icons")
    manifest, svgs = _read_source(a.source)
    entries = []
    skipped = 0
    for row in csv.DictReader(io.StringIO(manifest)):
        fname, name, cat = (row.get("file") or "").strip(), (row.get("display_name") or "").strip(), (row.get("category") or "").strip()
        rel = (row.get("new_archive_path") or "").strip().replace("\\", "/")
        data = svgs.get(rel) or next((v for k, v in svgs.items() if k.endswith("/" + fname)), None)
        if not (fname and name and cat) or data is None or not cat.replace("_", "").isalnum():
            skipped += 1
            continue
        sub = os.path.join(out_dir, cat)
        png = os.path.join(sub, os.path.splitext(os.path.basename(fname))[0] + ".png")
        if a.force or not os.path.exists(png):
            os.makedirs(sub, exist_ok=True)
            raw = cairosvg.svg2png(bytestring=data, output_width=SIZE, output_height=SIZE)
            import cv2
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
            if img is None or img.ndim != 3 or img.shape[2] != 4:
                skipped += 1
                continue
            cv2.imwrite(png, img[:, :, 3])          # the glyph's opacity is the mask
        entries.append({"file": os.path.relpath(png, out_dir).replace(os.sep, "/"), "name": name,
                        "category": cat, "variant": (row.get("variant") or "standard").strip()})
    if not entries:
        print("no icons were built")
        return 1
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"version": 1, "icons": entries}, f, indent=1)
    print(f"{len(entries)} icons ({len({e['name'] for e in entries})} items) in {out_dir}; skipped {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
