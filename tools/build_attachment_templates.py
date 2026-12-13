"""Build the attachment icon library from your own icon pack (dev tool, offline).

    pip install cairosvg            # only this tool needs it, the app never imports it
    python tools/build_attachment_templates.py --source Apex_Attachment_Icons_Categorized_v2.zip

The app can do the same without a terminal or cairosvg: Other page -> Attachment Icons -> Build.
This command line version is for machines without the GUI (it needs cairosvg to draw the SVGs).

``--source`` is the pack's zip or an extracted folder. It must hold ``icons/<Category>/*.svg`` and
``metadata/manifest_audit.csv`` (columns ``file, display_name, category, variant``). Each SVG is drawn
as a 64x64 mask (the glyph's opacity) into ``<Axiom>/user/attachment_icons/<Category>/<file>.png`` and
listed in ``index.json``; ``core/attachment_icons.py`` reads that folder to name the attachments in the
OCR1 HUD boxes. ``user/`` is not part of the repository: no artwork is ever committed or shipped.

The zip is read member by member (never extracted), only ``icons/**/*.svg`` and the manifest are
touched, and cairosvg is left at its safe default (no external resources). Existing PNGs are kept
unless ``--force``. The reading and writing live in ``core/attachment_icon_builder.py``.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def _cairo_renderer():
    import cairosvg
    import cv2
    import numpy as np

    def render(data: bytes, size: int):
        raw = cairosvg.svg2png(bytestring=data, output_width=size, output_height=size)
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None or img.ndim != 3 or img.shape[2] != 4:
            return None
        return img[:, :, 3]                       # the glyph's opacity is the mask

    return render


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="icon pack zip or extracted folder")
    ap.add_argument("--out", help="output folder (default: user/attachment_icons)")
    ap.add_argument("--force", action="store_true", help="overwrite PNGs that already exist")
    a = ap.parse_args()
    try:
        render = _cairo_renderer()
    except ImportError:
        print("cairosvg is needed to draw the SVGs: pip install cairosvg")
        return 1

    from core import attachment_icon_builder as builder
    from core.paths import user_path

    out_dir = a.out or user_path("attachment_icons")
    try:
        res = builder.build_library(a.source, out_dir, render, force=a.force)
    except builder.BuildError as e:
        print(f"no icons were built: {e}")
        return 1
    print(f"{res.icons} icons ({res.items} items) in {res.out_dir}; skipped {res.skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
