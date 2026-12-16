"""Import recoil trajectory data into ``user/weapon_profiles.json`` (pure Python, no Qt).

Used by the Other page's "Recoil Patterns -> Import from JSON" button and by ``tools/import_recoil_trajectories.py``.

Input (untrusted JSON): ``weapons.<name>.{fire_mode, shot_interval_ms, per_shot_deltas}`` with +x right drift and
+y upward kick in normalized units.  Axiom's pattern is mouse counts (+x right, +y down) and is *added* to the aim
movement, so a step is the compensation ``[-dx, +dy]``.  Only auto and burst fire modes are imported.  Existing
``recoil`` entries are kept unless ``force``; other keys of a weapon (``aliases``) are preserved.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .recoil_pattern import MAX_STEPS, parse_spec
from .weapon_match import build_matchers

IMPORT_MODES = frozenset({"auto", "burst_3", "burst_4", "burst_5", "auto_ramp", "auto_overheat"})
MAX_FILE_BYTES = 4 * 1024 * 1024


def _num(v) -> Optional[float]:
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _steps_from(entry: dict) -> Optional[List[List[float]]]:
    """Compensation steps in mouse-count orientation, or None when the entry has no usable deltas."""
    raw = entry.get("per_shot_deltas")
    if not isinstance(raw, list) or not raw or len(raw) > MAX_STEPS:
        return None
    steps: List[List[float]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        dx, dy = _num(item[0]), _num(item[1])
        if dx is None or dy is None:
            return None
        steps.append([round(-dx, 6) + 0.0, round(dy, 6) + 0.0])    # + 0.0 turns -0.0 into 0.0
    return steps


def convert(source: Any, book: Dict[str, Any], force: bool = False
            ) -> Tuple[Dict[str, dict], List[Tuple[str, str]]]:
    """``(imports, skipped)``.  ``imports`` maps a profile key to its new ``recoil`` dict; ``skipped`` is
    ``(weapon name in the file, reason)``.  ``book`` is the parsed profile file (not modified)."""
    imports: Dict[str, dict] = {}
    skipped: List[Tuple[str, str]] = []
    weapons = source.get("weapons") if isinstance(source, dict) else None
    if not isinstance(weapons, dict):
        return imports, [("(file)", "no 'weapons' object")]
    matcher, _optics = build_matchers(book)
    profiles = book.get("weapons") if isinstance(book.get("weapons"), dict) else {}
    for name, entry in weapons.items():
        label = str(name)
        if not isinstance(entry, dict):
            skipped.append((label, "invalid entry"))
            continue
        mode = entry.get("fire_mode")
        if mode not in IMPORT_MODES:
            skipped.append((label, f"fire mode '{mode}' not imported (needs a held-button pattern)"))
            continue
        key = label if label in profiles else matcher.match(label)
        if not key or key not in profiles or not isinstance(profiles[key], dict):
            skipped.append((label, "no matching weapon in the profile file"))
            continue
        if key in imports:
            skipped.append((label, f"another weapon already mapped to '{key}'"))
            continue
        interval = _num(entry.get("shot_interval_ms"))
        steps = _steps_from(entry)
        if interval is None or interval <= 0 or steps is None:
            skipped.append((label, "invalid interval or deltas"))
            continue
        recoil = {"pattern": steps, "interval_ms": round(interval, 2), "loop": False}
        if parse_spec(recoil) is None:
            skipped.append((label, "pattern is empty or all zero"))
            continue
        if profiles[key].get("recoil") and not force:
            skipped.append((label, f"'{key}' already has a recoil pattern (use --force)"))
            continue
        imports[key] = recoil
    return imports, skipped


def summary(key: str, recoil: dict) -> str:
    spec = parse_spec(recoil)
    n = len(spec.steps) if spec else 0
    tx = sum(s[0] for s in recoil["pattern"])
    ty = sum(s[1] for s in recoil["pattern"])
    return f"  {key}: {n} steps, {recoil['interval_ms']} ms, total pull ({tx:+.2f}, {ty:+.2f})"


def read_json(path: str) -> Any:
    if os.path.getsize(path) > MAX_FILE_BYTES:
        raise ValueError(f"{path} is larger than {MAX_FILE_BYTES} bytes")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def atomic_write(path: str, data: dict) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".weapon_profiles.", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise




@dataclass
class ImportResult:
    imports: Dict[str, dict] = field(default_factory=dict)
    skipped: List[Tuple[str, str]] = field(default_factory=list)
    written: Optional[str] = None
    error: Optional[str] = None
    replaced: int = 0      # imported weapons that already had a pattern (only non-zero with force)
    blocked: int = 0       # weapons skipped only because they already have a pattern


def count_patterns(data: Any) -> int:
    """How many weapons in a parsed profile file carry a valid recoil pattern."""
    weapons = data.get("weapons") if isinstance(data, dict) else None
    if not isinstance(weapons, dict):
        return 0
    return sum(1 for w in weapons.values() if isinstance(w, dict) and parse_spec(w.get("recoil")) is not None)


def run_import(source: str, dest: Optional[str] = None, force: bool = False, dry_run: bool = False) -> ImportResult:
    """Read ``source``, merge the auto/burst patterns into ``dest`` (default ``user/weapon_profiles.json``).
    Bad input never raises: the result's ``error`` says what went wrong."""
    from .weapon_context import ensure_profile_file
    res = ImportResult()
    try:
        if dest is None:
            from .paths import user_path
            dest = user_path("weapon_profiles.json")
        data = read_json(source)
        if not os.path.exists(dest) and not dry_run:
            ensure_profile_file(dest)
        if os.path.exists(dest):
            book = read_json(dest)
        else:
            from .paths import project_root
            book = read_json(os.path.join(project_root(), "weapon_profiles.example.json"))
        if not isinstance(book, dict):
            res.error = "the profile file is not a JSON object"
            return res
        res.imports, res.skipped = convert(data, book, force=force)
        res.blocked = sum(1 for _n, why in res.skipped if why.endswith("(use --force)"))
        if force:
            ws = book.get("weapons") if isinstance(book.get("weapons"), dict) else {}
            res.replaced = sum(1 for k in res.imports if isinstance(ws.get(k), dict) and ws[k].get("recoil"))
        if dry_run or not res.imports:
            return res
        for key, recoil in res.imports.items():
            book["weapons"][key]["recoil"] = recoil
        atomic_write(dest, book)
        res.written = dest
    except (OSError, ValueError) as exc:
        res.error = str(exc) or type(exc).__name__
    return res
