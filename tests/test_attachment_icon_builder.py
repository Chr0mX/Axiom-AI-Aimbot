"""One-click attachment icon library build (core/attachment_icon_builder.py) with a fake SVG renderer
and synthetic packs: no game artwork, no Qt. The Qt renderer itself is not covered here (no PyQt6 in CI)."""
import io
import json
import os
import zipfile

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from core import attachment_icon_builder as b  # noqa: E402
from core import attachment_icons as ai  # noqa: E402

KINDS = {"ring": ("Ring Scope", "Optics"), "cross": ("Cross Scope", "Optics"), "bar": ("Long Barrel", "Barrels_and_Lasers")}


def _glyph(kind: str, n: int = 64) -> np.ndarray:
    m = np.zeros((n, n), np.uint8)
    c = n // 2
    if kind == "ring":
        cv2.circle(m, (c, c), n // 3, 255, max(2, n // 8))
    elif kind == "cross":
        cv2.line(m, (c, 8), (c, n - 8), 255, max(2, n // 8))
        cv2.line(m, (8, c), (n - 8, c), 255, max(2, n // 8))
    else:
        cv2.rectangle(m, (6, c - n // 8), (n - 6, c + n // 8), 255, -1)
    return m


def fake_render(data: bytes, size: int):
    """The 'SVG' is just the glyph kind; ``broken`` fails like an undrawable SVG."""
    kind = data.decode()
    if kind == "broken":
        return None
    if kind == "boom":
        raise RuntimeError("renderer crashed")
    return _glyph(kind, size)


def _manifest(rows):
    out = io.StringIO()
    out.write("file,display_name,category,variant,new_archive_path\n")
    for r in rows:
        out.write(",".join(r) + "\n")
    return out.getvalue()


def _rows(kinds=("ring", "cross", "bar")):
    rows = []
    for k in kinds:
        name, cat = KINDS[k]
        rows.append((f"{k}.svg", name, cat, "standard", f"icons/{cat}/{k}.svg"))
    return rows


def make_zip(path, rows, svgs, prefix="Pack/", manifest=True):
    with zipfile.ZipFile(path, "w") as z:
        if manifest:
            z.writestr(prefix + "metadata/manifest_audit.csv", _manifest(rows))
        for rel, data in svgs.items():
            z.writestr(prefix + rel, data)
    return str(path)


def good_svgs():
    return {f"icons/{KINDS[k][1]}/{k}.svg": k for k in KINDS}


def test_builds_a_loadable_library_from_a_zip(tmp_path):
    src = make_zip(tmp_path / "pack.zip", _rows(), good_svgs())
    out = str(tmp_path / "out")
    res = b.build_library(src, out, fake_render)
    assert (res.icons, res.items, res.skipped, res.written) == (3, 3, 0, 3)
    assert os.path.isfile(os.path.join(out, "Optics", "ring.png"))
    lib = ai.load_library(out)
    assert lib is not None and len(lib) == 3
    patch = cv2.cvtColor(cv2.resize(_glyph("bar"), (26, 26), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    m = ai.match_icon(patch, lib)
    assert m is not None and (m["name"], m["category"]) == ("Long Barrel", "Barrels_and_Lasers")
    assert b.library_status(out) == (3, 3)


def test_builds_from_an_extracted_folder(tmp_path):
    root = tmp_path / "pack"
    (root / "metadata").mkdir(parents=True)
    (root / "metadata" / "manifest_audit.csv").write_text(_manifest(_rows()), encoding="utf-8-sig")
    for rel, data in good_svgs().items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(data, encoding="utf-8")
    res = b.build_library(str(root), str(tmp_path / "out"), fake_render)
    assert res.icons == 3


def test_png_is_a_64px_mask(tmp_path):
    b.build_library(make_zip(tmp_path / "p.zip", _rows(), good_svgs()), str(tmp_path / "o"), fake_render)
    img = cv2.imread(str(tmp_path / "o" / "Optics" / "ring.png"), cv2.IMREAD_UNCHANGED)
    assert img.shape == (b.SIZE, b.SIZE) and img.max() == 255


def test_rows_that_cannot_be_used_are_skipped_not_fatal(tmp_path):
    rows = _rows() + [("broken.svg", "Broken", "Optics", "standard", "icons/Optics/broken.svg"),
                      ("boom.svg", "Boom", "Optics", "standard", "icons/Optics/boom.svg"),
                      ("gone.svg", "Gone", "Optics", "standard", "icons/Optics/gone.svg")]
    svgs = {**good_svgs(), "icons/Optics/broken.svg": "broken", "icons/Optics/boom.svg": "boom"}
    res = b.build_library(make_zip(tmp_path / "p.zip", rows, svgs), str(tmp_path / "o"), fake_render)
    assert (res.icons, res.skipped) == (3, 3)


def test_unsafe_category_or_name_never_leaves_the_output_folder(tmp_path):
    rows = _rows(("ring",)) + [("x.svg", "Evil", "../escape", "standard", "icons/Optics/x.svg"),
                               ("../y.svg", "Evil2", "Optics", "standard", "icons/Optics/y.svg")]
    svgs = {**good_svgs(), "icons/Optics/x.svg": "ring", "icons/Optics/y.svg": "ring"}
    out = tmp_path / "o"
    res = b.build_library(make_zip(tmp_path / "p.zip", rows, svgs), str(out), fake_render)
    # the unsafe category row is skipped; a "../y.svg" file name is cut to its basename and stays inside
    assert res.icons == 2 and res.skipped == 1
    assert not (tmp_path / "escape").exists() and not (tmp_path / "y.png").exists()
    assert (out / "Optics" / "y.png").is_file()


def test_zip_members_with_parent_paths_and_huge_svgs_are_ignored(tmp_path):
    svgs = {**good_svgs(), "icons/../evil.svg": "ring", "icons/Optics/huge.svg": "x" * (b.MAX_SVG_BYTES + 1)}
    rows = _rows(("ring",)) + [("evil.svg", "Evil", "Optics", "standard", "icons/../evil.svg"),
                               ("huge.svg", "Huge", "Optics", "standard", "icons/Optics/huge.svg")]
    res = b.build_library(make_zip(tmp_path / "p.zip", rows, svgs), str(tmp_path / "o"), fake_render)
    assert res.icons == 1


def test_a_pack_without_a_manifest_or_icons_raises_a_readable_error(tmp_path):
    with pytest.raises(b.BuildError, match="manifest"):
        b.build_library(make_zip(tmp_path / "a.zip", [], good_svgs(), manifest=False), str(tmp_path / "o"), fake_render)
    with pytest.raises(b.BuildError):
        b.build_library(make_zip(tmp_path / "b.zip", _rows(), {}), str(tmp_path / "o"), fake_render)
    with pytest.raises(b.BuildError, match="zip"):
        (tmp_path / "c.zip").write_bytes(b"not a zip")
        b.build_library(str(tmp_path / "c.zip"), str(tmp_path / "o"), fake_render)
    with pytest.raises(b.BuildError):
        b.build_library(str(tmp_path / "missing.zip"), str(tmp_path / "o"), fake_render)
    assert not (tmp_path / "o" / "index.json").exists()


def test_nothing_drawable_raises_and_leaves_no_index(tmp_path):
    src = make_zip(tmp_path / "p.zip", _rows(("ring",)), {"icons/Optics/ring.svg": "broken"})
    with pytest.raises(b.BuildError):
        b.build_library(src, str(tmp_path / "o"), fake_render)
    assert b.library_status(str(tmp_path / "o")) == (0, 0)


def test_force_rewrites_existing_pngs_and_default_keeps_them(tmp_path):
    src = make_zip(tmp_path / "p.zip", _rows(), good_svgs())
    out = str(tmp_path / "o")
    b.build_library(src, out, fake_render)
    png = os.path.join(out, "Optics", "ring.png")
    cv2.imwrite(png, np.zeros((b.SIZE, b.SIZE), np.uint8))            # a user-edited file
    assert b.build_library(src, out, fake_render).written == 0
    assert cv2.imread(png, cv2.IMREAD_UNCHANGED).max() == 0
    assert b.build_library(src, out, fake_render, force=True).written == 3
    assert cv2.imread(png, cv2.IMREAD_UNCHANGED).max() == 255


def test_index_is_written_atomically_and_progress_reports(tmp_path):
    seen = []
    out = str(tmp_path / "o")
    b.build_library(make_zip(tmp_path / "p.zip", _rows(), good_svgs()), out, fake_render, progress=lambda d, t: seen.append((d, t)))
    assert seen[-1] == (3, 3)
    assert not os.path.exists(os.path.join(out, "index.json.tmp"))
    data = json.load(open(os.path.join(out, "index.json"), encoding="utf-8"))
    assert data["version"] == 1 and len(data["icons"]) == 3


def test_library_status_without_a_library_or_with_a_broken_index(tmp_path):
    assert b.library_status(str(tmp_path / "nope")) == (0, 0)
    (tmp_path / "index.json").write_text("{not json", encoding="utf-8")
    assert b.library_status(str(tmp_path)) == (0, 0)
    (tmp_path / "index.json").write_text("[]", encoding="utf-8")
    assert b.library_status(str(tmp_path)) == (0, 0)
