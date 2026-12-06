"""Weapon / optic context for the projectile lead: which gun and scope are in use right now.

The HUD detector (``hud_inference`` -> ``hud_categories.parse_hud_status``) already reads the active
weapon and optic; this module turns those names into ``{projectile speed, gravity, zoom}`` using a
user-editable ``user/weapon_profiles.json``:

    {"weapons": {"<weapon name>": {"projectile_speed_mps": 600, "gravity_mps2": 9.81}},
     "optics":  {"<optic name>": 4.0}}

No per-weapon numbers are shipped (they differ by game version and have to be calibrated); an unknown
weapon simply keeps the manual settings.  Optic zoom falls back to the number in the optic's name
(``"3x HCOG Ranger"`` -> 3, a variable ``"4x-10x ..."`` -> its highest zoom).  Names are compared
case-insensitively on letters and digits only.  A reading has to repeat a few times before the context
changes, so a flickering detection doesn't flip the lead.  Pure Python.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, Optional

PROFILE_FILE = "weapon_profiles.json"
EXAMPLE_FILE = "weapon_profiles.example.json"   # shipped at the project root, copied to user/ on first use
CONFIRM_READINGS = 3                 # identical readings in a row before the context switches
_ZOOM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*x", re.IGNORECASE)


def normalise(name: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def parse_zoom(optic_name: Optional[str]) -> Optional[float]:
    """Highest magnification mentioned in an optic name (``"2x-4x Variable AOG"`` -> 4), or None."""
    vals = [float(m.group(1)) for m in _ZOOM_RE.finditer(str(optic_name or ""))]
    vals = [v for v in vals if v > 0.0]
    return max(vals) if vals else None


class Context:
    """The resolved weapon context (None fields = unknown, keep the manual setting)."""
    __slots__ = ('weapon', 'optic', 'speed', 'gravity', 'zoom')

    def __init__(self, weapon: str = '', optic: str = '', speed: Optional[float] = None,
                 gravity: Optional[float] = None, zoom: Optional[float] = None) -> None:
        self.weapon, self.optic, self.speed, self.gravity, self.zoom = weapon, optic, speed, gravity, zoom

    def as_dict(self) -> dict:
        return {'weapon': self.weapon, 'optic': self.optic, 'speed': self.speed,
                'gravity': self.gravity, 'zoom': self.zoom}

    def __eq__(self, other) -> bool:
        return isinstance(other, Context) and self.as_dict() == other.as_dict()


class ProfileBook:
    def __init__(self, weapons: Optional[Dict[str, dict]] = None, optics: Optional[Dict[str, float]] = None) -> None:
        self.weapons = weapons or {}
        self.optics = optics or {}

    def resolve(self, weapon_name: Optional[str], optic_name: Optional[str]) -> Context:
        speed = gravity = None
        w = self.weapons.get(normalise(weapon_name))
        if w:
            speed = _pos(w.get('projectile_speed_mps'))
            gravity = _nonneg(w.get('gravity_mps2'))
        zoom = self.optics.get(normalise(optic_name)) or parse_zoom(optic_name)
        return Context(str(weapon_name or ''), str(optic_name or ''), speed, gravity, zoom)


def _pos(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f > 0.0 and f == f and f != float('inf') else None


def _nonneg(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f >= 0.0 and f == f and f != float('inf') else None


def book_from_dict(data) -> ProfileBook:
    """Build a book from parsed JSON; anything malformed is skipped, never raised."""
    weapons, optics = {}, {}
    if isinstance(data, dict):
        for name, prof in (data.get('weapons') or {}).items() if isinstance(data.get('weapons'), dict) else []:
            if isinstance(prof, dict):
                weapons[normalise(name)] = prof
        for name, z in (data.get('optics') or {}).items() if isinstance(data.get('optics'), dict) else []:
            zf = _pos(z)
            if zf:
                optics[normalise(name)] = zf
    return ProfileBook(weapons, optics)


def load_book(path: Optional[str] = None) -> ProfileBook:
    """Read ``user/weapon_profiles.json`` (missing / unreadable -> an empty book)."""
    try:
        if path is None:
            from .paths import user_path
            path = user_path(PROFILE_FILE)
        if not os.path.isfile(path):
            return ProfileBook()
        with open(path, 'r', encoding='utf-8') as f:
            return book_from_dict(json.load(f))
    except (OSError, ValueError):
        return ProfileBook()


def ensure_profile_file(dest: Optional[str] = None, src: Optional[str] = None) -> bool:
    """Create ``user/weapon_profiles.json`` from the shipped starter template if it does not exist.

    Never overwrites; returns True only when a file was created (any I/O problem -> False)."""
    try:
        if dest is None:
            from .paths import user_path
            dest = user_path(PROFILE_FILE)
        if src is None:
            from .paths import project_root
            src = os.path.join(project_root(), EXAMPLE_FILE)
        if os.path.exists(dest) or not os.path.isfile(src):
            return False
        os.makedirs(os.path.dirname(dest) or '.', exist_ok=True)
        with open(src, 'r', encoding='utf-8') as f:
            text = f.read()
        with open(dest, 'x', encoding='utf-8') as f:     # 'x': never clobber a file that appeared meanwhile
            f.write(text)
        return True
    except OSError:
        return False


def refresh_context(tracker: "ContextTracker", config, now: float, last_t: float, status_getter,
                    interval_s: float = 0.5, book_interval_s: float = 5.0, book_loader=None):
    """Throttled update used by the inference loop. Returns the new ``last_t``.

    Off (``ballistics_enabled`` / ``ballistics_auto_profile`` false) clears the published context.  Reads the
    HUD status at most every ``interval_s`` and re-reads the profile file every ``book_interval_s``."""
    on = bool(getattr(config, 'ballistics_enabled', False)) and bool(getattr(config, 'ballistics_auto_profile', False))
    if not on:
        if getattr(config, 'ballistics_context', None) is not None:
            config.ballistics_context = None
            tracker.reset()
        return last_t
    if now - last_t < interval_s:
        return last_t
    if book_loader is None and not getattr(tracker, '_seeded', False):
        tracker._seeded = True                      # once per tracker: create the editable profile file
        ensure_profile_file()
    loader = book_loader or load_book
    if now - getattr(tracker, '_book_t', -1e9) >= book_interval_s:
        tracker.book = loader()
        tracker._book_t = now
    try:
        status = status_getter()
    except Exception:           # the HUD detector is optional / may be unavailable: keep the last context
        status = None
    config.ballistics_context = tracker.update(status)
    return now


class ContextTracker:
    """Turns a stream of HUD readings into a stable :class:`Context`."""

    def __init__(self, book: Optional[ProfileBook] = None, confirm: int = CONFIRM_READINGS) -> None:
        self.book = book or ProfileBook()
        self._confirm = max(1, int(confirm))
        self.context: Optional[Context] = None
        self._pending_key = None
        self._pending_n = 0

    def reset(self) -> None:
        self.context = None
        self._pending_key = None
        self._pending_n = 0

    def update(self, status: Optional[dict]) -> Optional[Context]:
        """``status`` = ``hud_categories.parse_hud_status()`` output (or None/empty)."""
        weapon = ((status or {}).get('weapon') or {}).get('value')
        optic = ((status or {}).get('optic') or {}).get('value')
        key = (normalise(weapon), normalise(optic))
        if not key[0] and not key[1]:
            self._pending_key, self._pending_n = None, 0          # nothing detected: keep the last context
            return self.context
        cur = (normalise(self.context.weapon), normalise(self.context.optic)) if self.context else None
        if key == cur:
            self._pending_key, self._pending_n = None, 0
            return self.context
        if key == self._pending_key:
            self._pending_n += 1
        else:
            self._pending_key, self._pending_n = key, 1
        if self._pending_n >= self._confirm:
            self.context = self.book.resolve(weapon, optic)
            self._pending_key, self._pending_n = None, 0
        return self.context
