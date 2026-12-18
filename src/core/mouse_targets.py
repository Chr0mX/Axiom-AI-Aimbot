"""Aim-training target loop for the Mouse Profile recorder (pure Python, no Qt).

``TargetField`` keeps a small set of circular targets inside a canvas. A click inside a target is a *hit*: the target is
retired and a replacement spawns at once, so the set size stays constant and flicks, micro-corrections and overshoot /
settle phases are all captured. Themes are data tables (colours, radius, active count, jump distance, drift), so a new
one is one entry in ``THEMES``.

All times are integer microseconds on the recorder's clock (the caller supplies them), and everything random comes from
one seeded ``random.Random`` whose seed is stored in the profile, so a session's target sequence is reproducible.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Theme:
    key: str
    name: str
    description: str
    background: str                 # canvas colour
    grid: Optional[str]             # grid line colour (None = no grid)
    grid_step: int                  # px between grid lines
    target_fill: str
    target_ring: str
    target_alt: str                 # second target colour (every other target alternates)
    radius: int                     # target radius in canvas px
    active: int                     # targets alive at once
    min_jump_frac: float            # a spawn is at least this fraction of min(w, h) from the cursor
    drift_px_s: float               # 0 = targets stand still
    hud_clear: int = 64             # px kept free at the top of the canvas for the HUD


THEMES: Dict[str, Theme] = {
    "range_grid": Theme(
        "range_grid", "Range Grid", "Dark slate, crisp cyan and amber targets, medium spacing.",
        background="#0d1117", grid="#1c2430", grid_step=64,
        target_fill="#22d3ee", target_ring="#0e7490", target_alt="#f5a524",
        radius=26, active=1, min_jump_frac=0.18, drift_px_s=0.0),
    "flick_arena": Theme(
        "flick_arena", "Flick Arena", "High-contrast charcoal, larger targets and wide jumps for flick samples.",
        background="#121212", grid=None, grid_step=0,
        target_fill="#ffffff", target_ring="#ff3b6b", target_alt="#ffd23f",
        radius=34, active=3, min_jump_frac=0.38, drift_px_s=0.0),
    "track_lab": Theme(
        "track_lab", "Track Lab", "Muted dark with a subtle grid and slowly drifting targets for smooth pursuit.",
        background="#181a1f", grid="#23262d", grid_step=48,
        target_fill="#7ee787", target_ring="#2ea043", target_alt="#a5d6ff",
        radius=30, active=2, min_jump_frac=0.15, drift_px_s=110.0),
}
DEFAULT_THEME = "range_grid"


def theme_for(key: str) -> Theme:
    return THEMES.get(str(key), THEMES[DEFAULT_THEME])


@dataclass
class Target:
    id: int
    x: float
    y: float
    radius: float
    spawn_t_us: int
    vx: float = 0.0                 # px / s
    vy: float = 0.0
    hit_t_us: int = -1              # -1 = never hit
    miss_count: int = 0             # clicks that missed while this was the nearest target
    drifting: bool = False
    spawn_x: float = 0.0            # where it appeared (x, y change while it drifts)
    spawn_y: float = 0.0
    hit_x: float = float("nan")     # where it was when it was hit
    hit_y: float = float("nan")

    def __post_init__(self):
        self.spawn_x, self.spawn_y = float(self.x), float(self.y)

    def as_record(self) -> dict:
        """The metadata stored in a profile. ``tx``/``ty`` is the spawn position; a hit also stores where it was hit."""
        rec = {
            "target_id": int(self.id), "tx": round(self.spawn_x, 2), "ty": round(self.spawn_y, 2),
            "radius": float(self.radius), "spawn_t_us": int(self.spawn_t_us), "hit_t_us": int(self.hit_t_us),
            "miss_flag": bool(self.miss_count > 0), "miss_count": int(self.miss_count),
            "drifting": bool(self.drifting),
        }
        if self.hit_t_us >= 0 and math.isfinite(self.hit_x) and math.isfinite(self.hit_y):
            rec["hit_x"], rec["hit_y"] = round(self.hit_x, 2), round(self.hit_y, 2)
        return rec


@dataclass
class ClickResult:
    hit: Optional[Target] = None
    nearest: Optional[Target] = None    # the target a miss is counted against
    spawned: List[Target] = field(default_factory=list)


class TargetField:
    """The live target set of one session."""

    def __init__(self, theme: str | Theme, width: float, height: float, *, seed: int = 0, hud_clear: Optional[int] = None):
        self.theme = theme if isinstance(theme, Theme) else theme_for(theme)
        self.width = float(width)
        self.height = float(height)
        self.hud_clear = int(self.theme.hud_clear if hud_clear is None else hud_clear)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        r = float(self.theme.radius)
        self._x0, self._x1 = r + 12.0, self.width - r - 12.0
        self._y0, self._y1 = self.hud_clear + r, self.height - r - 12.0
        if self._x1 <= self._x0 or self._y1 <= self._y0:
            raise ValueError("canvas too small for this theme")
        self.targets: List[Target] = []          # alive
        self.history: List[Target] = []          # every target ever spawned, in spawn order
        self._next_id = 1
        self.hits = 0
        self.clicks = 0

    # -- geometry -----------------------------------------------------------------------------------------------

    @property
    def safe_rect(self) -> Tuple[float, float, float, float]:
        """The area targets may occupy: (x0, y0, x1, y1) of the centre point."""
        return self._x0, self._y0, self._x1, self._y1

    def _pick_position(self, cursor: Optional[Tuple[float, float]]) -> Tuple[float, float]:
        r = float(self.theme.radius)
        min_jump = self.theme.min_jump_frac * min(self.width, self.height)
        best = None
        for attempt in range(60):
            x = self.rng.uniform(self._x0, self._x1)
            y = self.rng.uniform(self._y0, self._y1)
            if any(math.hypot(x - t.x, y - t.y) < 2.6 * r for t in self.targets):
                continue
            if cursor is not None and math.hypot(x - cursor[0], y - cursor[1]) < min_jump * (1.0 - attempt / 90.0):
                continue
            best = (x, y)
            break
        if best is None:                                  # crowded canvas: take any in-bounds point
            best = (self.rng.uniform(self._x0, self._x1), self.rng.uniform(self._y0, self._y1))
        return best

    def _spawn(self, now_us: int, cursor: Optional[Tuple[float, float]]) -> Target:
        x, y = self._pick_position(cursor)
        t = Target(self._next_id, x, y, float(self.theme.radius), int(now_us))
        self._next_id += 1
        if self.theme.drift_px_s > 0.0:
            ang = self.rng.uniform(0.0, 2.0 * math.pi)
            t.vx, t.vy = math.cos(ang) * self.theme.drift_px_s, math.sin(ang) * self.theme.drift_px_s
            t.drifting = True
        self.targets.append(t)
        self.history.append(t)
        return t

    # -- loop ---------------------------------------------------------------------------------------------------

    def start(self, now_us: int, cursor: Optional[Tuple[float, float]] = None) -> None:
        """Spawn the initial set."""
        while len(self.targets) < self.theme.active:
            self._spawn(now_us, cursor)

    def update(self, dt_s: float) -> None:
        """Move drifting targets (bounce at the safe rect)."""
        if dt_s <= 0.0 or not math.isfinite(dt_s):
            return
        dt_s = min(dt_s, 0.25)
        for t in self.targets:
            if not t.drifting:
                continue
            t.x += t.vx * dt_s
            t.y += t.vy * dt_s
            if t.x < self._x0:
                t.x, t.vx = self._x0 + (self._x0 - t.x), abs(t.vx)
            elif t.x > self._x1:
                t.x, t.vx = self._x1 - (t.x - self._x1), -abs(t.vx)
            if t.y < self._y0:
                t.y, t.vy = self._y0 + (self._y0 - t.y), abs(t.vy)
            elif t.y > self._y1:
                t.y, t.vy = self._y1 - (t.y - self._y1), -abs(t.vy)
            t.x = min(max(t.x, self._x0), self._x1)
            t.y = min(max(t.y, self._y0), self._y1)

    def nearest(self, x: float, y: float) -> Optional[Target]:
        best, best_d = None, float("inf")
        for t in self.targets:
            d = math.hypot(t.x - x, t.y - y)
            if d < best_d:
                best, best_d = t, d
        return best

    def click(self, x: float, y: float, now_us: int) -> ClickResult:
        """A primary click at ``(x, y)``: hit the nearest target under it, else count a miss on the nearest one."""
        self.clicks += 1
        hit, hit_d = None, float("inf")
        for t in self.targets:
            d = math.hypot(t.x - x, t.y - y)
            if d <= t.radius and d < hit_d:
                hit, hit_d = t, d
        if hit is None:
            near = self.nearest(x, y)
            if near is not None:
                near.miss_count += 1
            return ClickResult(None, near, [])
        hit.hit_t_us = int(now_us)
        hit.hit_x, hit.hit_y = float(hit.x), float(hit.y)
        self.targets.remove(hit)
        self.hits += 1
        spawned = []
        while len(self.targets) < self.theme.active:
            spawned.append(self._spawn(now_us, (x, y)))
        return ClickResult(hit, hit, spawned)

    def records(self) -> List[dict]:
        return [t.as_record() for t in self.history]
