"""Accuracy check of a detection history against a manually labelled ground truth.

Ground truth is a CSV of *changes* (same idea as the detector's own history)::

    ts_s,slot,weapon,optic
    0.0,primary,R-301 Carbine,3x HCOG Ranger
    42.5,secondary,Wingman,none          <- optic: a catalogue name, 'none', or empty = don't score optic

``ts_s`` may also be ``MM:SS`` / ``HH:MM:SS(.mmm)``. Names are compared ignoring case and
punctuation (``R301`` equals ``R-301``) after resolving catalogue aliases.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from typing import Optional

from core.weapon_context import normalise

from .history import ChangeEvent
from .recognition.catalog import Catalog, default_catalog


@dataclass
class TruthRow:
    ts_s: float
    slot: str
    weapon: str
    optic: str


def parse_ts(text: str) -> float:
    parts = str(text).strip().split(":")
    total = 0.0
    for p in parts:
        total = total * 60 + float(p)
    return total


def load_truth(path: str) -> list[TruthRow]:
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
            if not r.get("ts_s") and not r.get("timestamp"):
                continue
            rows.append(TruthRow(parse_ts(r.get("ts_s") or r.get("timestamp")), r.get("slot", "").lower(),
                                 r.get("weapon", ""), r.get("optic", "")))
    rows.sort(key=lambda t: t.ts_s)
    return rows


def _w(name: str, cat: Catalog) -> str:
    return normalise(cat.canonical_weapon(name) or name)


def _o(name: str, cat: Catalog) -> str:
    n = (name or "").strip()
    if normalise(n) in ("", "none", "noptic"):
        return normalise(n) and "none"
    return normalise(cat.canonical_optic(n) or n)


@dataclass
class Report:
    weapon_accuracy: float = 0.0
    optic_accuracy: Optional[float] = None
    slot_accuracy: Optional[float] = None
    event_precision: float = 0.0
    event_recall: float = 0.0
    mean_latency_s: Optional[float] = None
    samples: int = 0
    confusions: list[tuple[str, str, int]] = field(default_factory=list)   # (truth, predicted, count)

    def text(self) -> str:
        def pct(v):
            return "n/a" if v is None else f"{v * 100:.1f}%"
        lines = [f"samples scored      : {self.samples}",
                 f"weapon accuracy     : {pct(self.weapon_accuracy)}",
                 f"optic accuracy      : {pct(self.optic_accuracy)}",
                 f"slot accuracy       : {pct(self.slot_accuracy)}",
                 f"change precision    : {pct(self.event_precision)}",
                 f"change recall       : {pct(self.event_recall)}",
                 "mean change latency : " + ("n/a" if self.mean_latency_s is None else f"{self.mean_latency_s:+.2f}s")]
        if self.confusions:
            lines.append("most common weapon errors (truth -> detected):")
            lines += [f"  {t or '(none)'} -> {p or '(none)'} x{n}" for t, p, n in self.confusions[:10]]
        return "\n".join(lines)


def _truth_at(truth: list[TruthRow], t: float) -> Optional[TruthRow]:
    cur = None
    for r in truth:
        if r.ts_s <= t:
            cur = r
        else:
            break
    return cur


def _state_at(events: list[ChangeEvent], t: float) -> Optional[ChangeEvent]:
    cur = None
    for e in events:
        if e.ts_s <= t:
            cur = e
        else:
            break
    return cur


def evaluate(events: list[ChangeEvent], truth: list[TruthRow], end_ts: float, tolerance_s: float = 2.0,
             step_s: float = 0.5, catalog: Optional[Catalog] = None) -> Report:
    """Time-sampled state accuracy + change-event precision/recall within ``tolerance_s``."""
    cat = catalog or default_catalog()
    rep = Report()
    if not truth:
        return rep
    events = sorted(events, key=lambda e: e.ts_s)
    t, w_ok, o_ok, o_n, s_ok, s_n, n = truth[0].ts_s, 0, 0, 0, 0, 0, 0
    conf: dict[tuple[str, str], int] = {}
    while t <= end_ts:
        # Near a true change either the old or the new truth state is accepted (tolerance_s),
        # so detection latency within the tolerance is not scored as an error.
        cands = [r for r in {id(x): x for x in (_truth_at(truth, t - tolerance_s), _truth_at(truth, t),
                                                _truth_at(truth, t + tolerance_s)) if x is not None}.values()]
        tr = _truth_at(truth, t)
        pr = _state_at(events, t)
        if tr is not None:
            n += 1
            ok = pr is not None and any(_w(pr.weapon, cat) == _w(c.weapon, cat) for c in cands)
            w_ok += ok
            if not ok:
                k = (tr.weapon, pr.weapon if pr else "")
                conf[k] = conf.get(k, 0) + 1
            if tr.optic:
                o_n += 1
                pred_o = "none" if pr and pr.optic_state == "none" else (_o(pr.optic, cat) if pr else "")
                o_ok += any(c.optic and pred_o == _o(c.optic, cat) for c in cands)
            if tr.slot:
                s_n += 1
                s_ok += bool(pr) and any(c.slot and pr.slot == c.slot for c in cands)
        t += step_s
    rep.samples = n
    rep.weapon_accuracy = w_ok / n if n else 0.0
    rep.optic_accuracy = o_ok / o_n if o_n else None
    rep.slot_accuracy = s_ok / s_n if s_n else None
    rep.confusions = sorted(((a, b, c) for (a, b), c in conf.items()), key=lambda x: -x[2])

    # change events: a predicted change matches a true change to the same weapon within tolerance
    true_changes = [r for i, r in enumerate(truth) if i == 0 or _w(r.weapon, cat) != _w(truth[i - 1].weapon, cat)
                    or (r.optic and _o(r.optic, cat) != _o(truth[i - 1].optic, cat))]
    used, lat = set(), []
    for tc in true_changes:
        best = None
        for j, pe in enumerate(events):
            if j in used or _w(pe.weapon, cat) != _w(tc.weapon, cat):
                continue
            d = pe.ts_s - tc.ts_s
            if abs(d) <= tolerance_s and (best is None or abs(d) < abs(best[1])):
                best = (j, d)
        if best is not None:
            used.add(best[0])
            lat.append(best[1])
    rep.event_recall = len(used) / len(true_changes) if true_changes else 0.0
    rep.event_precision = len(used) / len(events) if events else 0.0
    rep.mean_latency_s = sum(lat) / len(lat) if lat else None
    return rep
