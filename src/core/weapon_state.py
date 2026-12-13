"""
Weapon-state recognition on top of OCR1's text (pure Python, no Qt/cv2/paddle).

Three separate steps so each can change on its own:

1. ``parse_ocr_lines()``   - OCR1's ``"Weapon N: slot , name"`` lines -> raw tokens per line
                             (text extraction already happened in ``ocr_inference``).
2. ``classify_token()``    - one token -> a weapon / optic / unknown, reusing
                             ``hud_categories`` (the shared Apex weapon + optic taxonomy) and
                             ``weapon_context.normalise``. Ambiguous text is never guessed.
3. ``WeaponStateTracker``  - N-of-M confirmation, switch detection and stale clearing, so a
                             misread frame cannot flip the state and a weapon that is no
                             longer read does not linger.

Limits (stated, not hidden): the text alone says which weapons are *carried*, not which one is
in hand, so ``active`` is only set when exactly one slot is readable. Games/HUD layouts other
than Apex need their own taxonomy; ``classify_token`` takes the name tables as arguments.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from . import held_slot, weapon_match
from .hud_categories import _WEAPON_NAMES, classify_hud_name
from .weapon_context import normalise

CONFIRM_READINGS = 2        # identical readings in a row before a slot changes
CLEAR_AFTER_S = 3.0         # a slot that is not read for this long is cleared
_MIN_PREFIX = 4             # shortest OCR text allowed to match by prefix
HELD_MARGIN = 0.12          # a slot's highlight must lead every other readable slot by this much
HELD_SMOOTH = 0.5           # EMA weight of the newest highlight reading
_LINE_RE = re.compile(r"^\s*Weapon\s+\d+\s*:\s*(.*)$", re.IGNORECASE)


def parse_ocr_lines(lines) -> list[list[str]]:
    """OCR1 lines -> one token list per line (``"Weapon 1: 2 , ALTERNATOR"`` -> ``["2", "ALTERNATOR"]``)."""
    out: list[list[str]] = []
    for line in lines or []:
        m = _LINE_RE.match(str(line))
        body = m.group(1) if m else str(line)
        toks = [t.strip() for t in body.split(" , ") if t.strip()]
        if len(toks) == 1 and "," in toks[0]:
            toks = [t.strip() for t in toks[0].split(",") if t.strip()]
        if toks:
            out.append(toks)
    return out


def _weapon_index(names=_WEAPON_NAMES) -> dict[str, str]:
    return {normalise(n): n for n in names}


_INDEX = _weapon_index()


def match_weapon(text: str, index: dict[str, str] | None = None) -> str | None:
    """Canonical weapon name for OCR text, or None.

    Exact (normalised) match first; otherwise the text must be a prefix of exactly one name
    ("ALTERNATOR" -> "Alternator SMG"). Two candidates, or text shorter than 4 characters,
    is ambiguous and returns None.
    """
    idx = index if index is not None else _INDEX
    if index is None:
        # Fuzzy matcher over user/weapon_profiles.json (OCR confusions, cut-off names); it never guesses.
        try:
            smart = weapon_match.match_weapon_text(text)
        except Exception:
            smart = None
        if smart is not None:
            return smart
    key = normalise(text)
    if not key:
        return None
    if key in idx:
        return idx[key]
    if len(key) < _MIN_PREFIX:
        return None
    hits = {name for k, name in idx.items() if k.startswith(key)}
    return next(iter(hits)) if len(hits) == 1 else None


def classify_token(text: str):
    """``("weapon"|"optic", canonical_name)`` or None for a number / unknown / ambiguous token."""
    if not text or text.strip().isdigit():
        return None
    weapon = match_weapon(text)
    if weapon is not None:
        return "weapon", weapon
    try:
        optic = weapon_match.match_optic_text(text)
    except Exception:
        optic = None
    if optic is not None:
        return "optic", optic
    category, _rarity, value = classify_hud_name(text.strip())
    if category == "optic":
        return "optic", value
    return None


def read_line(tokens: list[str]) -> tuple[str, str | None, str | None]:
    """One OCR line -> ``(slot, weapon, optic)``; weapon/optic None when not recognised.

    The slot is the line's own number token when present, so a swapped token order does not matter.
    """
    slot = next((t.strip() for t in tokens if t.strip().isdigit()), "")
    weapon = optic = None
    for tok in tokens:
        hit = classify_token(tok)
        if hit is None:
            continue
        if hit[0] == "weapon" and weapon is None:
            weapon = hit[1]
        elif hit[0] == "optic" and optic is None:
            optic = hit[1]
    return slot, weapon, optic


@dataclass
class _Slot:
    confirmed: str | None = None
    pending: str | None = None
    pending_n: int = 0
    last_read_t: float = 0.0
    present: bool = False       # was read in the latest reading
    hl: float | None = None     # smoothed text brightness (0-1), None = unknown
    x: float = 0.0              # horizontal position of the name in the crop (row mode)
    cues: dict = field(default_factory=dict)   # smoothed 'bar'/'glyph' cues of this slot's name bar


_LEAN_MARGIN = 0.02   # bar-score lead that tips a display-only guess (untested on live frames)


@dataclass
class WeaponStateTracker:
    """Keeps the confirmed weapon per slot (and the optic) across noisy OCR readings."""

    confirm: int = CONFIRM_READINGS
    clear_after_s: float = CLEAR_AFTER_S
    version: int = 0                                # bumped on every visible change
    slots: dict[str, _Slot] = field(default_factory=dict)
    row_mode: bool = False                          # last reading came with the positional name row
    last_held: str | None = None                    # last confidently identified held slot
    _optic: _Slot = field(default_factory=_Slot)
    _att: list = field(default_factory=lambda: [_Slot() for _ in range(4)])   # the four attachment boxes

    def _feed(self, slot: _Slot, value: str | None, now: float) -> bool:
        """Apply one reading to one slot; True if its confirmed value changed."""
        changed = False
        slot.present = value is not None
        if value is None:
            if slot.confirmed is not None and now - slot.last_read_t > self.clear_after_s:
                slot.confirmed = None
                changed = True
            slot.pending, slot.pending_n = None, 0
            return changed
        slot.last_read_t = now
        if value == slot.confirmed:
            slot.pending, slot.pending_n = None, 0
            return False
        if value == slot.pending:
            slot.pending_n += 1
        else:
            slot.pending, slot.pending_n = value, 1
        if slot.pending_n >= self.confirm:
            slot.confirmed, slot.pending, slot.pending_n = value, None, 0
            changed = True
        return changed

    def update(self, lines, now: float | None = None, highlights=None, row=None, attach=None) -> bool:
        """Feed one OCR result (the list of lines). Returns True if the visible state changed.

        ``highlights`` (optional) is one 0-1 brightness value per OCR line (``None`` = unknown): the
        in-hand weapon's row is drawn highlighted in the HUD, which is how the held slot is told apart.
        """
        t = time.monotonic() if now is None else now
        seen_slots: dict[str, str | None] = {}
        seen_cues: dict[str, dict] = {}
        optic = None
        hls = list(highlights) if highlights else []
        self.row_mode = bool(row)
        if row:
            # Positional mode: every name in the bottom text row is its own slot, so two names can never be
            # glued into one line and ammo/infinity tokens are ignored.
            for entry in row:
                hit = classify_token(entry.get("text", ""))
                key = str(entry.get("slot") or "")
                if hit is None or hit[0] != "weapon" or not key:
                    continue
                seen_slots[key] = hit[1]
                seen_cues[key] = {k: float(v) for k, v in (entry.get("cues") or {}).items()
                                  if isinstance(v, (int, float)) and v == v}
                self.slots.setdefault(key, _Slot()).x = float(entry.get("x") or 0.0)
            for toks in parse_ocr_lines(lines):
                _slot, _weapon, opt = read_line(toks)
                optic = optic or opt
        else:
            for i, toks in enumerate(parse_ocr_lines(lines), start=1):
                slot, weapon, opt = read_line(toks)
                key = slot or f"#{i}"
                if weapon is not None or key not in seen_slots:
                    seen_slots[key] = weapon
                    h = hls[i - 1] if i - 1 < len(hls) else None
                    cue = dict(h) if isinstance(h, dict) else ({"text": h} if h is not None else {})
                    seen_cues[key] = {k: float(v) for k, v in cue.items()
                                      if isinstance(v, (int, float)) and v == v}
                optic = optic or opt
        changed = False
        for key in set(self.slots) | set(seen_slots):
            slot_obj = self.slots.setdefault(key, _Slot())
            new = seen_cues.get(key, {})
            slot_obj.cues = {k: (v if k not in slot_obj.cues else
                                 HELD_SMOOTH * v + (1 - HELD_SMOOTH) * slot_obj.cues[k])
                             for k, v in new.items()}
            slot_obj.hl = slot_obj.cues.get("text")
            changed |= self._feed(slot_obj, seen_slots.get(key), t)
        changed |= self._feed(self._optic, optic, t)
        for i, box in enumerate(self._att):
            s_i = attach[i] if attach and i < len(attach) else None
            changed |= self._feed(box, None if s_i is None else _att_key(s_i), t)
        weapons_now = {k: sl.confirmed for k, sl in self.slots.items() if sl.confirmed}
        confident, _how = self._held(weapons_now)
        if confident is not None:
            self.last_held = confident
        if changed:
            self.version += 1
        return changed

    def tick(self, now: float | None = None, unchanged: bool = False) -> bool:
        """Time-only step between readings. ``unchanged`` means the OCR input did not change, so
        everything seen in the last reading is still there (refresh it); anything not in the last
        reading is cleared once it has been missing for ``clear_after_s``."""
        t = time.monotonic() if now is None else now
        changed = False
        for slot in [*self.slots.values(), self._optic, *self._att]:
            if slot.present:
                if unchanged:
                    slot.last_read_t = t
            elif slot.confirmed is not None and t - slot.last_read_t > self.clear_after_s:
                slot.confirmed = None
                changed = True
        if changed:
            self.version += 1
        return changed

    def reset(self) -> None:
        """Forget everything (OCR switched off, model changed)."""
        if any(s.confirmed for s in self.slots.values()) or self._optic.confirmed or any(b.confirmed for b in self._att):
            self.version += 1
        self.slots.clear()
        self._optic = _Slot()
        self._att = [_Slot() for _ in range(4)]

    def snapshot(self) -> dict:
        """Plain-dict view: ``weapons`` (slot -> name), ``active``, ``display``, ``optic``, ``version``.

        ``active`` is the confidently identified held weapon (what Aim Lead uses); ``display`` is what the UI
        shows: ``active``, else a best guess (``held_by == "guess"``) so exactly one weapon is ever shown.
        """
        weapons = {k: s.confirmed for k, s in sorted(self.slots.items()) if s.confirmed}
        held_slot_key, held_by = self._held(weapons)
        display = None
        if held_slot_key is not None:
            active = display = weapons[held_slot_key]
        elif self.row_mode:
            active = None
            held_slot_key, display = self._guess(weapons)
            held_by = "guess" if display else None
        else:
            active = next(iter(weapons.values())) if len(weapons) == 1 else None
            display = active
        return {"weapons": weapons, "active": active, "display": display, "optic": self._optic.confirmed,
                "attachments": self._attachments(),
                "held_slot": held_slot_key, "held_by": held_by, "version": self.version}

    def _attachments(self) -> list | None:
        """The four boxes (``{"state", "rarity"}`` or None = unknown), or None when none was ever confirmed."""
        out = []
        for b in self._att:
            if not b.confirmed:
                out.append(None)
                continue
            head, _, ident = b.confirmed.partition("|")
            state, _, rarity = head.partition(":")
            slot = {"state": state, "rarity": rarity or None}
            category, _, name = ident.partition("|")
            if category:
                slot["category"] = category
                slot["name"] = name or None
            out.append(slot)
        return out if any(out) else None

    def _guess(self, weapons: dict[str, str]) -> tuple[str | None, str | None]:
        """Best single guess when the held weapon is unknown: the last identified one if still carried,
        else the right-hand name; none when the colour cue says the only readable weapon is holstered."""
        if not weapons:
            return None, None
        if len(weapons) == 1:
            k = next(iter(weapons))
            col = self.slots[k].cues.get("colour")
            if col is not None and col < 0.25:
                return None, None
            return k, weapons[k]
        for cue, gap in (("colour", 0.0), ("bar", _LEAN_MARGIN)):
            # live evidence beats a stale last_held: lean to the slot with the highest cue even
            # below the confident margin (the result stays a display-only guess)
            vals = sorted(((self.slots[k].cues.get(cue), k) for k in weapons
                           if self.slots[k].cues.get(cue) is not None), reverse=True)
            if len(vals) == len(weapons) and vals[0][0] - vals[1][0] > gap:
                return vals[0][1], weapons[vals[0][1]]
        if self.last_held in weapons:
            return self.last_held, weapons[self.last_held]
        k = max(weapons, key=lambda key: self.slots[key].x)
        return k, weapons[k]

    def _held(self, weapons: dict[str, str]) -> tuple[str | None, str | None]:
        """The in-hand slot from the cues; in lines mode a lone readable weapon counts as held."""
        if len(weapons) == 1 and not self.row_mode:
            return next(iter(weapons)), "single"
        readable = {k: self.slots[k].cues for k in weapons if self.slots[k].present}
        if len(readable) == len(weapons):
            held, how = held_slot.decide_held(readable)
            if held is not None:
                return held, how
            if any(("colour" in c or "bar" in c or "glyph" in c) for c in readable.values()):
                return None, None          # the stronger cues disagree or are inconclusive: do not guess here
        scored = [(self.slots[k].hl, k) for k in weapons
                  if self.slots[k].present and self.slots[k].hl is not None]
        if len(scored) == len(weapons) and len(scored) >= 2 and not self.row_mode:
            scored.sort(reverse=True)
            if scored[0][0] - scored[1][0] >= HELD_MARGIN:
                return scored[0][1], "highlight"
        return None, None


def status_from_state(state: dict | None) -> dict:
    """OCR weapon-state snapshot -> the ``parse_hud_status`` shape the aim-lead context reads.

    Only keys with a value are present, so an empty state reads as "nothing detected"."""
    out: dict = {}
    st = state or {}
    if st.get("active"):
        out["weapon"] = {"value": st["active"], "rarity": None, "score": None}
    if st.get("optic"):
        out["optic"] = {"value": st["optic"], "rarity": None, "score": None}
    return out


def _att_key(slot: dict) -> str:
    """One box reading as the string the tracker confirms: ``state:rarity`` plus ``|category|name`` when known."""
    key = f"{slot['state']}:{slot.get('rarity') or ''}"
    if slot.get("category"):
        key += f"|{slot['category']}|{slot.get('name') or ''}"
    return key


def format_attachments(slots) -> str:
    """``Optic: 2x-4x Variable AOG (epic), Hop-up: Turbocharger (common)`` (equipped boxes only).

    A box the icon library could not identify reads ``Box 2 (epic)``; empty when nothing is equipped.
    """
    from .attachment_slots import describe_slot
    return ", ".join(describe_slot(sl, i) for i, sl in enumerate(slots or [])
                     if sl and sl.get("state") == "equipped")


def format_smart_detected(state: dict | None, weapon_label: str = "Weapon", optic_label: str = "Optic",
                          carried_label: str = "Carried", empty: str = "\u2014",
                          attachments_label: str = "Attachments") -> str:
    """One-line text for the Smart Detected card: only the held weapon and its optic.

    With several weapons readable but none known to be in hand it lists what is carried instead of guessing.
    """
    st = state or {}
    shown = st.get("display") or st.get("active")
    if shown:
        text = f"{weapon_label}: {shown}"
        if st.get("optic"):
            text += f"   {optic_label}: {st['optic']}"
        att = format_attachments(st.get("attachments"))
        if att:
            text += f"\n{attachments_label}: {att}"
        return text
    return empty
