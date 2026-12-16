"""Crop the swap-key glyph template (the small "Y"/key icon beside the holstered weapon's name).

    python tools/make_held_glyph.py --image roi.png --box 912,683,934,703

Saves ``<Axiom>/user/held_glyph.png``. Offline; reads one image, writes one file.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="saved ROI image (Capture > ROI Preview)")
    ap.add_argument("--box", required=True, help="x1,y1,x2,y2 of the glyph inside that image")
    ap.add_argument("--out", help="output path (default: user/held_glyph.png)")
    a = ap.parse_args()
    import cv2

    from core.paths import user_path
    img = cv2.imread(a.image, cv2.IMREAD_COLOR)
    if img is None:
        print(f"cannot read {a.image}")
        return 1
    try:
        x1, y1, x2, y2 = (int(v) for v in a.box.split(","))
    except ValueError:
        print("--box must be x1,y1,x2,y2")
        return 1
    crop = img[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0 or min(crop.shape[:2]) < 4:
        print("the box is empty or smaller than 4 px")
        return 1
    out = a.out or user_path("held_glyph.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    cv2.imwrite(out, crop)
    print(f"saved {out} ({crop.shape[1]}x{crop.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
