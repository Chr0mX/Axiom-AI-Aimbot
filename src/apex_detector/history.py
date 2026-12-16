"""Chronological change history and its JSON / CSV export."""

from __future__ import annotations

import csv
import io
import json
import os
import time
from dataclasses import asdict, dataclass, fields
from typing import Optional

CSV_COLUMNS = ["ts_s", "timestamp", "frame_idx", "reason", "slot", "weapon", "optic_state", "optic",
               "weapon_conf", "optic_conf"]


def format_ts(ts_s: float) -> str:
    """``HH:MM:SS.mmm`` video timestamp."""
    ms = int(round(max(0.0, ts_s) * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    return f"{h:02d}:{m:02d}:{rem // 1000:02d}.{rem % 1000:03d}"


@dataclass
class ChangeEvent:
    ts_s: float                 # video time the change first appeared (not when it was confirmed)
    frame_idx: int
    reason: str                 # 'initial' | 'weapon_change' | 'optic_change' | 'slot_change' | joined with '+'
    slot: str                   # 'primary' | 'secondary' | 'unknown'
    weapon: str
    optic_state: str            # 'known' | 'none' | 'unknown' | 'unreadable'
    optic: str                  # optic name when optic_state == 'known', else ''
    weapon_conf: float
    optic_conf: float

    def state_key(self) -> tuple:
        return (self.slot, self.weapon, self.optic_state, self.optic)

    def row(self) -> dict:
        d = asdict(self)
        d["timestamp"] = format_ts(self.ts_s)
        d["ts_s"] = round(self.ts_s, 3)
        d["weapon_conf"] = round(self.weapon_conf, 3)
        d["optic_conf"] = round(self.optic_conf, 3)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ChangeEvent":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class History:
    def __init__(self, events: Optional[list[ChangeEvent]] = None) -> None:
        self.events: list[ChangeEvent] = list(events or [])

    def add(self, ev: ChangeEvent) -> None:
        self.events.append(ev)

    def extend(self, evs: list[ChangeEvent]) -> None:
        self.events.extend(evs)

    def __len__(self) -> int:
        return len(self.events)

    def current(self) -> Optional[ChangeEvent]:
        return self.events[-1] if self.events else None

    def time_equipped(self, end_ts: float) -> dict[str, float]:
        """Seconds each weapon was the confirmed weapon, up to ``end_ts``."""
        out: dict[str, float] = {}
        for i, ev in enumerate(self.events):
            nxt = self.events[i + 1].ts_s if i + 1 < len(self.events) else end_ts
            out[ev.weapon] = out.get(ev.weapon, 0.0) + max(0.0, nxt - ev.ts_s)
        return {k: round(v, 3) for k, v in out.items()}

    # -- export ------------------------------------------------------------------
    def to_json(self, meta: Optional[dict] = None, end_ts: float = 0.0) -> str:
        cur = self.current()
        doc = {
            "version": 1,
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            **(meta or {}),
            "events": [e.row() for e in self.events],
            "final_state": cur.row() if cur else None,
            "time_equipped_s": self.time_equipped(end_ts),
        }
        return json.dumps(doc, indent=2)

    def to_csv(self) -> str:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for e in self.events:
            w.writerow(e.row())
        return buf.getvalue()

    def export(self, out_dir: str, meta: Optional[dict] = None, end_ts: float = 0.0,
               stem: str = "detections") -> tuple[str, str]:
        os.makedirs(out_dir, exist_ok=True)
        jp, cp = os.path.join(out_dir, stem + ".json"), os.path.join(out_dir, stem + ".csv")
        for path, text in ((jp, self.to_json(meta, end_ts)), (cp, self.to_csv())):
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
            os.replace(tmp, path)
        return jp, cp

    @classmethod
    def from_json_file(cls, path: str) -> "History":
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        return cls([ChangeEvent.from_dict(e) for e in doc.get("events", [])])
