"""Fuzzy weapon / optic name matching for noisy OCR text (pure Python, no numpy/cv2/paddle).

OCR1 reads HUD text such as ``ALTERNAT0R``, ``R-3O1``, ``Hemlok`` or a name cut off by the crop.
The vocabulary comes from the user's ``user/weapon_profiles.json`` (its ``weapons``, optional per-weapon
``"aliases": [...]``, and ``optics`` keys), with ``hud_categories``' weapon names as a fallback, so a
weapon the user adds to the profile file is recognised without a code change.

Matching never guesses: the best candidate must score >= ``MIN_SCORE`` and lead the best candidate of a
*different* weapon by >= ``MIN_MARGIN``; otherwise the result is None.  Entries that are only a short name
for the same weapon (``Alternator`` / ``Alternator SMG``) are merged into one group, so they do not count
as rivals of each other.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Iterable, Optional

MIN_SCORE = 0.80          # similarity needed to accept a candidate
MIN_MARGIN = 0.08         # lead over the best candidate of a different weapon
_MIN_FUZZY_LEN = 3        # shorter strings must match exactly after folding
_MIN_PREFIX = 4           # shortest text allowed to match as a prefix of a name
_RELOAD_S = 5.0           # how often the profile file is re-read

# OCR confusion folding, applied to both the text and every vocabulary entry.
_FOLD = str.maketrans({"0": "o", "1": "i", "l": "i", "5": "s", "8": "b", "2": "z", "6": "g"})
_STRIP = re.compile(r"[^a-z0-9]")


def fold(text: Optional[str]) -> str:
    """Lower-case, drop everything but letters/digits, then fold look-alike characters."""
    return _STRIP.sub("", str(text or "").lower()).translate(_FOLD)


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(query: str, cand: str) -> float:
    """0..1 similarity of two *folded* strings."""
    if not query or not cand:
        return 0.0
    if query == cand:
        return 1.0
    best = 0.0
    if len(query) >= _MIN_FUZZY_LEN and len(cand) >= _MIN_FUZZY_LEN:
        best = 1.0 - levenshtein(query, cand) / max(len(query), len(cand))
    if len(query) >= _MIN_PREFIX and cand.startswith(query):          # name cut off by the crop
        best = max(best, 0.90 + 0.10 * len(query) / len(cand))
    if len(cand) >= _MIN_PREFIX and cand in query:                    # junk before/after the name
        best = max(best, 0.80 + 0.19 * len(cand) / len(query))
    return best


@dataclass(frozen=True)
class _Entry:
    key: str          # folded text compared against
    display: str      # canonical display name returned on a match
    group: str        # entries of one weapon share a group (their canonical folded key)


_VARIANT_SUFFIXES = {"akimbo"}


def _abbrev(short: str, long_: str) -> bool:
    """True when ``short`` is plausibly an abbreviation of ``long_`` (both folded)."""
    if long_[len(short):] in _VARIANT_SUFFIXES and long_.startswith(short):
        return False          # "P2020" and "P2020 Akimbo" are different weapons
    return long_.startswith(short) or long_.endswith(short) or (
        len(short) >= 5 and similarity(short, long_[:len(short)]) >= 0.85)


def _group_short_names(pairs: list[tuple[str, str]]) -> list[_Entry]:
    """``(display, text)`` pairs -> entries. A display that abbreviates exactly one longer display
    (``Alternator`` -> ``Alternator SMG``) joins that weapon's group and takes its display name."""
    dk: dict[str, str] = {}
    for d, _t in pairs:
        k = fold(d)
        if k and (k not in dk or sum(c.isupper() for c in d) > sum(c.isupper() for c in dk[k])):
            dk[k] = d          # same folded name: keep the better-cased spelling ("P2020" over "p2020")
    target: dict[str, str] = {}
    for k in dk:
        longer = [lg for lg in dk if len(lg) > len(k) and _abbrev(k, lg)]
        target[k] = longer[0] if len(longer) == 1 else k
    out: list[_Entry] = []
    seen: set[tuple[str, str]] = set()
    for display, text in pairs:
        key, dkey = fold(text), fold(display)
        if not key or not dkey:
            continue
        grp = target[dkey]
        if (key, grp) in seen:
            continue
        seen.add((key, grp))
        out.append(_Entry(key, dk[grp], grp))
    return out


class Matcher:
    """Matches OCR text against one vocabulary."""

    def __init__(self, names: Iterable[tuple[str, str]]) -> None:
        # names: (display, text) pairs; aliases use the weapon's display with the alias text.
        self.entries = _group_short_names(list(names))

    def match(self, text: str) -> Optional[str]:
        q = fold(text)
        if not q or q.isdigit():
            return None
        scored: dict[str, tuple[float, str]] = {}       # group -> (best score, display)
        for e in self.entries:
            s = similarity(q, e.key)
            if s > scored.get(e.group, (0.0, ""))[0]:
                scored[e.group] = (s, e.display)
        if not scored:
            return None
        ranked = sorted(scored.values(), key=lambda t: t[0], reverse=True)
        best = ranked[0]
        if best[0] < MIN_SCORE:
            return None
        if len(ranked) > 1 and best[0] < 1.0 and best[0] - ranked[1][0] < MIN_MARGIN:
            return None
        return best[1]


# --- vocabulary from the profile file ---------------------------------------------------------

def vocabulary_from_dict(data) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Parsed ``weapon_profiles.json`` -> ``(weapon pairs, optic pairs)`` of ``(display, text)``."""
    weapons: list[tuple[str, str]] = []
    optics: list[tuple[str, str]] = []
    if isinstance(data, dict):
        w = data.get("weapons")
        if isinstance(w, dict):
            for name, prof in w.items():
                if not isinstance(name, str) or name.startswith("_"):
                    continue
                weapons.append((name, name))
                aliases = prof.get("aliases") if isinstance(prof, dict) else None
                if isinstance(aliases, list):
                    weapons.extend((name, str(a)) for a in aliases if isinstance(a, str) and a.strip())
        o = data.get("optics")
        if isinstance(o, dict):
            optics.extend((n, n) for n in o if isinstance(n, str) and not n.startswith("_"))
    return weapons, optics


def _builtin_names() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    from .hud_categories import _WEAPON_NAMES
    return [(n, n) for n in sorted(_WEAPON_NAMES)], []


def build_matchers(data=None) -> tuple[Matcher, Matcher]:
    """``(weapon matcher, optic matcher)``; built-in weapon names are always included as a fallback."""
    weapons, optics = vocabulary_from_dict(data)
    seen = {fold(t) for _d, t in weapons}
    for disp, text in _builtin_names()[0]:
        if fold(text) not in seen:
            weapons.append((disp, text))
    return Matcher(weapons), Matcher(optics)


_cache: dict = {"t": -1e9, "mtime": None, "path": None, "weapon": None, "optic": None}


def _profile_path() -> Optional[str]:
    try:
        from .paths import user_path
        from .weapon_context import PROFILE_FILE
        return user_path(PROFILE_FILE)
    except Exception:
        return None


def get_matchers(path: Optional[str] = None, now: Optional[float] = None) -> tuple[Matcher, Matcher]:
    """Cached matchers, rebuilt when the profile file changes (checked at most every 5 s)."""
    t = time.monotonic() if now is None else now
    p = path if path is not None else _profile_path()
    if (_cache["weapon"] is not None and _cache["path"] == p and t - _cache["t"] < _RELOAD_S):
        return _cache["weapon"], _cache["optic"]
    mtime = None
    data = None
    if p and os.path.isfile(p):
        try:
            mtime = os.path.getmtime(p)
        except OSError:
            mtime = None
        if not (_cache["weapon"] is not None and _cache["path"] == p and _cache["mtime"] == mtime):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                data = None
        else:
            _cache["t"] = t
            return _cache["weapon"], _cache["optic"]
    w, o = build_matchers(data)
    _cache.update(t=t, mtime=mtime, path=p, weapon=w, optic=o)
    return w, o


def match_weapon_text(text: str, path: Optional[str] = None) -> Optional[str]:
    return get_matchers(path)[0].match(text)


def match_optic_text(text: str, path: Optional[str] = None) -> Optional[str]:
    return get_matchers(path)[1].match(text)
