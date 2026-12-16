"""Temporal confirmation and change-event generation.

Each tracked field (slot, weapon, optic) has a ``Confirmer``: a value only becomes the
confirmed value after it was seen ``confirm_samples`` times among the last
``confirm_window`` *usable* observations. Unusable observations (``None`` — HUD faded,
blurred icon, low confidence) are skipped: they neither confirm anything nor clear the
last confirmed value, which is how HUD animations and short recognition failures are
ridden out.

A confirmed change is back-dated to the first sample of the new value, so the event
timestamp is when the change appeared on screen, not when it was confirmed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

from .config import DetectorConfig
from .fusion import Observation, OpticState
from .history import ChangeEvent


class Confirmer:
    def __init__(self, samples: int, window: int) -> None:
        self.samples, self.window = samples, window
        self.current: Optional[str] = None
        self.confidence = 0.0
        self.since_ts = 0.0
        self.since_idx = 0
        self.ever_seen = False
        self._win: deque = deque(maxlen=window)        # (key, conf, ts, idx)

    def update(self, key: Optional[str], conf: float, ts: float, idx: int) -> bool:
        """Feed one observation; True when the confirmed value changed."""
        if key is None:
            return False
        self.ever_seen = True
        self._win.append((key, conf, ts, idx))
        counts: dict[str, int] = {}
        for k, *_ in self._win:
            counts[k] = counts.get(k, 0) + 1
        ready = [k for k, n in counts.items() if n >= self.samples]
        if not ready:
            return False
        # Several keys can qualify in a small window: the one seen most recently wins.
        winner = max(ready, key=lambda k: (counts[k], max(e[3] for e in self._win if e[0] == k)))
        entries = [e for e in self._win if e[0] == winner]
        self.confidence = sum(e[1] for e in entries) / len(entries)
        if winner == self.current:
            return False
        self.current = winner
        self.since_ts, self.since_idx = entries[0][2], entries[0][3]
        return True

    def reset(self, keep_since_ts: Optional[float] = None) -> None:
        """Forget the confirmed value; keep window samples at/after ``keep_since_ts`` (if given)."""
        self.current = None
        self.confidence = 0.0
        kept = [e for e in self._win if keep_since_ts is not None and e[2] >= keep_since_ts]
        self._win.clear()
        self._win.extend(kept)

    def to_dict(self) -> dict:
        return {"current": self.current, "confidence": self.confidence, "since_ts": self.since_ts,
                "since_idx": self.since_idx, "ever_seen": self.ever_seen, "window": [list(e) for e in self._win]}

    def load(self, d: dict) -> None:
        self.current = d.get("current")
        self.confidence = float(d.get("confidence", 0.0))
        self.since_ts = float(d.get("since_ts", 0.0))
        self.since_idx = int(d.get("since_idx", 0))
        self.ever_seen = bool(d.get("ever_seen", False))
        self._win.clear()
        for e in d.get("window", []):
            self._win.append((e[0], float(e[1]), float(e[2]), int(e[3])))


@dataclass
class State:
    slot: str = "unknown"
    weapon: str = ""
    optic_state: str = OpticState.UNREADABLE.value
    optic: str = ""
    weapon_conf: float = 0.0
    optic_conf: float = 0.0


def _optic_key(obs: Observation) -> Optional[str]:
    st = obs.optic.state
    if st == OpticState.UNREADABLE:
        return None
    return f"{st.value}|{obs.optic.name or ''}"


class Tracker:
    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self.slot_c = Confirmer(cfg.confirm_samples, cfg.confirm_window)
        self.weapon_c = Confirmer(cfg.confirm_samples, cfg.confirm_window)
        self.optic_c = Confirmer(cfg.confirm_samples, cfg.confirm_window)
        self.last_emitted: Optional[tuple] = None
        self.pending: Optional[dict] = None             # {ts, idx, reason}
        self.last_ts = 0.0

    # -- current confirmed state ---------------------------------------------------
    def state(self) -> State:
        ostate, oname = (self.optic_c.current or f"{OpticState.UNREADABLE.value}|").split("|", 1)
        return State(self.slot_c.current or "unknown", self.weapon_c.current or "", ostate, oname,
                    self.weapon_c.confidence if self.weapon_c.current else 0.0,
                    self.optic_c.confidence if self.optic_c.current else 0.0)

    def _key(self) -> tuple:
        s = self.state()
        return (s.slot, s.weapon, s.optic_state, s.optic)

    def _event(self, ts: float, idx: int, reason: str) -> ChangeEvent:
        s = self.state()
        return ChangeEvent(ts, idx, reason, s.slot, s.weapon, s.optic_state, s.optic, s.weapon_conf, s.optic_conf)

    # -- main entry ----------------------------------------------------------------
    def update(self, obs: Observation) -> list[ChangeEvent]:
        self.last_ts = obs.ts_s
        ts, idx = obs.ts_s, obs.frame_idx

        had_weapon = self.weapon_c.current is not None
        if self.weapon_c.update(obs.weapon.name, obs.weapon.confidence, ts, idx):
            # New weapon: its optic must be re-confirmed (samples since the weapon appeared are kept).
            self.optic_c.reset(keep_since_ts=self.weapon_c.since_ts)
            self.pending = {"ts": self.weapon_c.since_ts, "idx": self.weapon_c.since_idx,
                            "reason": "weapon_change" if had_weapon else "initial"}
        self.slot_c.update(obs.slot if obs.slot != "unknown" else None, obs.slot_margin, ts, idx)
        self.optic_c.update(_optic_key(obs), obs.optic.confidence, ts, idx)

        if self.weapon_c.current is None:
            return []                                   # nothing known yet
        if self.pending is not None:
            return self._resolve_pending(ts)
        return self._emit_if_changed()

    def _resolve_pending(self, now: float) -> list[ChangeEvent]:
        p = self.pending
        assert p is not None
        slot_ready = self.slot_c.current is not None or not self.slot_c.ever_seen
        settled = self.optic_c.current is not None and slot_ready
        if not settled and now - p["ts"] < self.cfg.switch_holdoff_s:
            return []
        self.pending = None
        key = self._key()
        if key == self.last_emitted:
            return []                                   # flickered back to the reported state
        self.last_emitted = key
        return [self._event(p["ts"], p["idx"], p["reason"])]

    def _emit_if_changed(self) -> list[ChangeEvent]:
        key = self._key()
        if key == self.last_emitted:
            return []
        reasons, stamps = [], []
        if self.last_emitted is None or key[0] != self.last_emitted[0]:
            reasons.append("slot_change")
            stamps.append((self.slot_c.since_ts, self.slot_c.since_idx))
        if self.last_emitted is None or key[2:] != self.last_emitted[2:]:
            reasons.append("optic_change")
            stamps.append((self.optic_c.since_ts, self.optic_c.since_idx))
        self.last_emitted = key
        ts, idx = min(stamps) if stamps else (self.last_ts, 0)
        return [self._event(ts, idx, "+".join(reasons))]

    def finish(self) -> list[ChangeEvent]:
        """End of input: flush a change still waiting for its optic to settle."""
        if self.pending is None or self.weapon_c.current is None:
            return []
        p, self.pending = self.pending, None
        key = self._key()
        if key == self.last_emitted:
            return []
        self.last_emitted = key
        return [self._event(p["ts"], p["idx"], p["reason"])]

    # -- checkpointing ---------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"slot": self.slot_c.to_dict(), "weapon": self.weapon_c.to_dict(), "optic": self.optic_c.to_dict(),
                "last_emitted": list(self.last_emitted) if self.last_emitted else None,
                "pending": self.pending, "last_ts": self.last_ts}

    def load(self, d: dict) -> None:
        self.slot_c.load(d.get("slot", {}))
        self.weapon_c.load(d.get("weapon", {}))
        self.optic_c.load(d.get("optic", {}))
        le = d.get("last_emitted")
        self.last_emitted = tuple(le) if le else None
        self.pending = d.get("pending")
        self.last_ts = float(d.get("last_ts", 0.0))
