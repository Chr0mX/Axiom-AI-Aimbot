#!/usr/bin/env python3
"""Start and check the data for supporting another game (recoil patterns, attachment icons, weapon names).

    python tools/game_data.py init MY_GAME_FOLDER          # copy the templates from docs/templates/
    python tools/game_data.py check-profile  weapon_profiles.json
    python tools/game_data.py check-recoil   trajectories.json [--profile weapon_profiles.json]
    python tools/game_data.py check-pack     MY_ICON_PACK[.zip|folder]

The checks never write anything and never need Qt, OpenCV or a renderer: they report what the app's own importers
would skip, with the reason, before you import. Exit 0 = usable (warnings may remain), 1 = problems, 2 = bad usage.
See docs/ADDING_A_GAME.md.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from typing import List, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from core import attachment_icon_builder as aib  # noqa: E402
from core.attachment_icons import CATEGORY_LABELS  # noqa: E402
from core.recoil_import import convert, read_json  # noqa: E402
from core.recoil_pattern import parse_spec  # noqa: E402

TEMPLATES = os.path.join(_ROOT, "docs", "templates")
Report = Tuple[List[str], List[str], List[str]]          # errors, warnings, info


def check_profile(path: str) -> Report:
    errors: List[str] = []
    warnings: List[str] = []
    info: List[str] = []
    try:
        book = read_json(path)
    except (OSError, ValueError) as exc:
        return [f"cannot read {path}: {exc}"], warnings, info
    weapons = book.get("weapons") if isinstance(book, dict) else None
    if not isinstance(weapons, dict) or not weapons:
        return ["no 'weapons' object (or it is empty)"], warnings, info
    seen: dict = {}
    with_pattern = 0
    for name, entry in weapons.items():
        if not isinstance(entry, dict):
            errors.append(f"weapon '{name}': the entry must be an object")
            continue
        rec = entry.get("recoil")
        if rec is not None:
            if parse_spec(rec) is None:
                errors.append(f"weapon '{name}': 'recoil' is not a valid pattern "
                              "({\"pattern\": [[dx, dy], ...], \"interval_ms\": 80, \"loop\": false})")
            else:
                with_pattern += 1
        aliases = entry.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
            errors.append(f"weapon '{name}': 'aliases' must be a list of strings")
            continue
        for label in [name, *aliases]:
            key = "".join(ch for ch in label.lower() if ch.isalnum())
            if not key:
                errors.append(f"weapon '{name}': empty name or alias")
            elif seen.setdefault(key, name) != name:
                warnings.append(f"'{label}' (weapon '{name}') is the same as a name of '{seen[key]}' after "
                                "ignoring case and punctuation: OCR text can resolve to either")
    optics = book.get("optics", {})
    if not isinstance(optics, dict):
        errors.append("'optics' must be an object {name: zoom}")
    info.append(f"{len(weapons)} weapon(s), {with_pattern} with a recoil pattern, {len(optics) if isinstance(optics, dict) else 0} optic(s)")
    return errors, warnings, info


def check_recoil(path: str, profile: Optional[str] = None) -> Report:
    errors: List[str] = []
    warnings: List[str] = []
    info: List[str] = []
    try:
        data = read_json(path)
    except (OSError, ValueError) as exc:
        return [f"cannot read {path}: {exc}"], warnings, info
    book = None
    if profile:
        try:
            book = read_json(profile)
        except (OSError, ValueError) as exc:
            return [f"cannot read profile {profile}: {exc}"], warnings, info
    if not isinstance(book, dict):
        # no profile given: pretend every weapon in the file exists, so only the data itself is judged
        weapons = data.get("weapons") if isinstance(data, dict) else None
        names = list(weapons) if isinstance(weapons, dict) else []
        book = {"weapons": {str(n): {} for n in names}}
        info.append("no --profile given: weapon names are not matched against a profile")
    imports, skipped = convert(data, book, force=True)
    for key, rec in imports.items():
        spec = parse_spec(rec)
        steps = len(spec.steps) if spec else 0
        tx = sum(s[0] for s in rec["pattern"])
        ty = sum(s[1] for s in rec["pattern"])
        info.append(f"'{key}': {steps} steps every {rec['interval_ms']} ms, total pull ({tx:+.2f}, {ty:+.2f})")
    for name, why in skipped:
        (errors if why in ("no 'weapons' object", "invalid entry") else warnings).append(f"'{name}': {why}")
    if not imports and not errors:
        errors.append("nothing would be imported")
    if imports:
        info.append("set Aim > Recoil Pattern > Recoil Scale after importing (your units -> mouse counts)")
    return errors, warnings, info


def _svg_problem(data: bytes) -> Optional[str]:
    if b"<!DOCTYPE" in data[:2048].upper() or b"<!ENTITY" in data.upper():
        return "DOCTYPE/ENTITY declarations are not allowed"
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        return f"not valid XML ({exc})"
    if not root.tag.lower().endswith("svg"):
        return "root element is not <svg>"
    return None


def check_pack(source: str) -> Report:
    errors: List[str] = []
    warnings: List[str] = []
    info: List[str] = []
    try:
        manifest, svgs = aib._read_pack(source)
    except aib.BuildError as exc:
        return [str(exc)], warnings, info
    rows = list(csv.DictReader(io.StringIO(manifest)))
    columns = set(rows[0].keys()) if rows else set()
    for need in ("file", "display_name", "category"):
        if rows and need not in columns:
            errors.append(f"manifest_audit.csv has no '{need}' column (columns: {', '.join(sorted(columns))})")
    if errors:
        return errors, warnings, info
    if not rows:
        return ["manifest_audit.csv has no rows"], warnings, info
    if not svgs:
        return ["no icons/**/*.svg files found"], warnings, info
    usable = 0
    items = set()
    used = set()
    for n, row in enumerate(rows, start=2):                      # line 1 is the header
        fname = (row.get("file") or "").strip()
        name = (row.get("display_name") or "").strip()
        cat = (row.get("category") or "").strip()
        rel = (row.get("new_archive_path") or "").strip().replace("\\", "/")
        stem = os.path.splitext(os.path.basename(fname.replace("\\", "/")))[0]
        where = f"line {n} ({fname or '?'})"
        if not (name and aib._safe_name(cat) and aib._safe_name(stem)):
            errors.append(f"{where}: needs file, display_name and a category/file name without / \\ : or '..'")
            continue
        key = rel if rel in svgs else next((k for k in svgs if k.endswith("/" + fname)), None)
        if key is None:
            errors.append(f"{where}: no matching SVG (new_archive_path '{rel}' / file '{fname}')")
            continue
        problem = _svg_problem(svgs[key])
        if problem:
            errors.append(f"{where}: {key}: {problem}")
            continue
        if cat not in CATEGORY_LABELS:
            warnings.append(f"{where}: category '{cat}' is not one of {', '.join(CATEGORY_LABELS)}; "
                            f"a box matched to it is labelled '{cat.replace('_', ' ')}'")
        if (cat, stem) in used:
            warnings.append(f"{where}: {cat}/{stem} appears twice (the later row overwrites the icon file)")
        used.add((cat, stem))
        usable += 1
        items.add((cat, name))
    for key in svgs:
        if not any(key == (r.get("new_archive_path") or "").strip().replace("\\", "/")
                   or key.endswith("/" + (r.get("file") or "").strip()) for r in rows):
            warnings.append(f"{key}: not listed in the manifest, it will be ignored")
    if len(svgs) >= aib.MAX_SVGS:
        warnings.append(f"{aib.MAX_SVGS} SVGs is the limit, the rest are ignored")
    info.append(f"{usable} of {len(rows)} manifest row(s) usable, {len(items)} distinct attachment(s)")
    if usable:
        info.append("icons must be OPAQUE silhouettes on a transparent background: the glyph is the opaque part")
    return errors, warnings, info


def init(dest: str) -> List[str]:
    """Copy the templates into ``dest`` (which must not hold files with the same names). Returns the new paths."""
    if os.path.exists(dest) and os.listdir(dest):
        raise FileExistsError(f"{dest} is not empty; choose a new folder")
    shutil.copytree(TEMPLATES, dest, dirs_exist_ok=True)
    return sorted(os.path.relpath(os.path.join(r, f), dest) for r, _d, fs in os.walk(dest) for f in fs)


def _print(title: str, report: Report) -> int:
    errors, warnings, info = report
    print(title)
    for line in info:
        print(f"  {line}")
    for line in warnings:
        print(f"  warning: {line}")
    for line in errors:
        print(f"  ERROR: {line}")
    print("  => " + ("PROBLEMS" if errors else "OK"))
    return 1 if errors else 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="copy the templates into a new folder")
    p.add_argument("dest")
    p = sub.add_parser("check-profile", help="check a weapon_profiles.json")
    p.add_argument("path")
    p = sub.add_parser("check-recoil", help="check a recoil trajectory JSON (what the importer would do)")
    p.add_argument("path")
    p.add_argument("--profile", default=None, help="weapon_profiles.json to match the weapon names against")
    p = sub.add_parser("check-pack", help="check an attachment icon pack (zip or folder)")
    p.add_argument("path")
    args = ap.parse_args(argv)
    if args.cmd == "init":
        try:
            files = init(args.dest)
        except (FileExistsError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"Templates copied to {args.dest}:")
        for f in files:
            print(f"  {f}")
        print("Next: read docs/ADDING_A_GAME.md")
        return 0
    if args.cmd == "check-profile":
        return _print(f"Profile {args.path}", check_profile(args.path))
    if args.cmd == "check-recoil":
        return _print(f"Recoil data {args.path}", check_recoil(args.path, args.profile))
    return _print(f"Icon pack {args.path}", check_pack(args.path))


if __name__ == "__main__":
    sys.exit(main())
