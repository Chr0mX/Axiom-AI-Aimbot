"""Weapon / optic catalogue — the one place to edit when Apex adds or renames items.

The built-in catalogue is seeded from Axiom's HUD taxonomy (``core.hud_categories``)
plus the names the in-game HUD actually prints (``R-301 CARBINE`` -> ``R-301``).
A user catalogue (JSON, ``DetectorConfig.catalog_path``) replaces it entirely::

    {"weapons": [{"name": "R-301 Carbine", "aliases": ["R301", "R-301"]}],
     "optics":  [{"name": "3x HCOG Ranger", "zoom": 3, "aliases": []}]}
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional

from core.hud_categories import _BASE_NAME_CATEGORY, _WEAPON_NAMES
from core.weapon_context import normalise, parse_zoom

# Short names the smaller HUD models / the in-game text use -> canonical (long) name.
_SHORT_TO_LONG = {
    "Alternator": "Alternator SMG", "Car": "C.A.R. SMG", "Devotion": "Devotion LMG",
    "Flatline": "VK-47 Flatline", "G7": "G7 Scout", "Havoc": "Havoc Rifle", "Hemlock": "Hemlok Burst AR",
    "L-star": "L-STAR EMG", "Nemesis": "Nemesis Burst AR", "Prowler": "Prowler Burst PDW",
    "R301": "R-301 Carbine", "R99": "R-99 SMG", "Rampage": "Rampage LMG", "Re-45": "RE-45",
    "Spitfire": "M600 Spitfire", "Volt": "Volt SMG", "p2020": "P2020",
}
# Words the HUD usually drops from the printed name.
_GENERIC_WORDS = {"smg", "lmg", "rifle", "burst", "ar", "pdw", "compound", "bow", "shotgun", "emg", "auto",
                  "carbine", "repeater", "dmr", "akimbo"}
_PREFIXES = {"vk-47", "m600"}


@dataclass
class Item:
    name: str
    aliases: list[str] = field(default_factory=list)
    zoom: Optional[float] = None

    def all_names(self) -> list[str]:
        return [self.name, *self.aliases]


def _auto_aliases(name: str) -> list[str]:
    out = set()
    words = name.split()
    if len(words) > 1:
        stripped = [w for w in words if w.lower() not in _GENERIC_WORDS and w.lower() not in _PREFIXES]
        if stripped and stripped != words:
            out.add(" ".join(stripped))
        out.add(words[0])
        if words[0].lower() in _PREFIXES:
            out.add(" ".join(words[1:]))
    return [a for a in out if normalise(a) != normalise(name) and len(normalise(a)) >= 3]


@dataclass
class Catalog:
    weapons: list[Item]
    optics: list[Item]

    def weapon_names(self) -> list[str]:
        return [w.name for w in self.weapons]

    def optic_names(self) -> list[str]:
        return [o.name for o in self.optics]

    def canonical_weapon(self, text: str) -> Optional[str]:
        key = normalise(text)
        for w in self.weapons:
            if any(normalise(n) == key for n in w.all_names()):
                return w.name
        return None

    def canonical_optic(self, text: str) -> Optional[str]:
        key = normalise(text)
        for o in self.optics:
            if any(normalise(n) == key for n in o.all_names()):
                return o.name
        return None

    def zoom_of(self, optic: str) -> Optional[float]:
        for o in self.optics:
            if o.name == optic:
                return o.zoom
        return None

    # -- persistence -----------------------------------------------------------
    def to_dict(self) -> dict:
        def row(i: Item, with_zoom: bool) -> dict:
            d = {"name": i.name, "aliases": list(i.aliases)}
            if with_zoom:
                d["zoom"] = i.zoom
            return d
        return {"weapons": [row(w, False) for w in self.weapons], "optics": [row(o, True) for o in self.optics]}

    @classmethod
    def from_dict(cls, data: dict) -> "Catalog":
        def items(rows, with_zoom):
            out, seen = [], set()
            for r in rows or []:
                if isinstance(r, str):
                    r = {"name": r}
                if not isinstance(r, dict) or not str(r.get("name", "")).strip():
                    continue
                name = str(r["name"]).strip()
                if normalise(name) in seen:
                    continue
                seen.add(normalise(name))
                aliases = [str(a) for a in (r.get("aliases") or []) if str(a).strip()]
                zoom = r.get("zoom") if with_zoom else None
                try:
                    zoom = float(zoom) if zoom is not None else (parse_zoom(name) if with_zoom else None)
                except (TypeError, ValueError):
                    zoom = parse_zoom(name) if with_zoom else None
                out.append(Item(name, aliases, zoom))
            return out
        return cls(items(data.get("weapons"), False), items(data.get("optics"), True))

    @classmethod
    def load(cls, path: str) -> "Catalog":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("catalogue must be a JSON object")
        cat = cls.from_dict(data)
        if not cat.weapons:
            raise ValueError("catalogue has no weapons")
        return cat

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)


def default_catalog() -> Catalog:
    short = set(_SHORT_TO_LONG)
    long_names = sorted(n for n in _WEAPON_NAMES if n not in short)
    aliases: dict[str, set[str]] = {n: set(_auto_aliases(n)) for n in long_names}
    for s, long in _SHORT_TO_LONG.items():
        target = next((n for n in long_names if normalise(n) == normalise(long)), None)
        if target is not None:
            aliases[target].add(s)
            aliases[target].update(_auto_aliases(s))
    # An alias must point at exactly one weapon: drop ones equal to another weapon's name
    # ("Mozambique Akimbo" -> "Mozambique") or shared by several weapons.
    canonical = {normalise(n) for n in aliases}
    counts: dict[str, int] = {}
    for a in aliases.values():
        for x in {normalise(v) for v in a}:
            counts[x] = counts.get(x, 0) + 1
    weapons = [Item(n, sorted(v for v in a if normalise(v) not in canonical and counts[normalise(v)] == 1))
               for n, a in sorted(aliases.items())]
    optic_rx = re.compile(r"^\d")
    optics = [Item(n, [], parse_zoom(n)) for n, cat in sorted(_BASE_NAME_CATEGORY.items())
              if cat == "optic" and optic_rx.match(n)]
    return Catalog(weapons, optics)


def load_catalog(path: str = "") -> Catalog:
    if path and os.path.isfile(path):
        return Catalog.load(path)
    return default_catalog()
