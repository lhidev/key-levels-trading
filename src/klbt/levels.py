"""Daily key levels: pivots, qualification and zones (adjusted prices).

Zones used during trade date D are built only from daily bars of trade dates before D (complete at
18:00 ET of the previous trade date) and stay fixed for all of D (Q12/D1).

Zone construction (Q13, approved):
  1. Qualifying pivots usable at the last completed session t: pivot bar p within the last
     `pivot_lookback_sessions` sessions (p >= t - L + 1), confirmed (p + k <= t) and qualified by t.
     Price = high of a pivot high, low of a pivot low (both kinds count).
  2. Candidate windows = runs of pivots that are contiguous in price order, with >= zone_min_pivots
     pivots and span <= zone_max_span_atr x daily ATR(t).
  3. Candidates are ranked: most pivots, then narrowest span, then most recent pivot, then lower
     price. Walk the ranking: accept a candidate if none of its pivots is already used and its
     zone (after min-width widening) neither overlaps nor touches an accepted zone; otherwise
     discard only that candidate. Accepted pivots become used.
  4. Width below zone_min_width_atr x ATR(t) is widened symmetrically about the midpoint, rounded
     outward to the tick.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from klbt.indicators import pivot_flags, wilder_atr

TICK = 0.25


def floor_tick(x: float, tick: float = TICK) -> float:
    return math.floor(round(x / tick, 9)) * tick


def ceil_tick(x: float, tick: float = TICK) -> float:
    return math.ceil(round(x / tick, 9)) * tick


@dataclass(frozen=True)
class Zone:
    bottom: float
    top: float
    n_pivots: int
    built_at: int                   # daily index t of the last completed session used
    pivot_idx: tuple = field(default=())

    def overlaps(self, other: "Zone") -> bool:      # touching counts as overlapping
        return self.bottom <= other.top and other.bottom <= self.top

    def distance(self, price: float) -> float:
        if self.bottom <= price <= self.top:
            return 0.0
        return min(abs(price - self.top), abs(price - self.bottom))


@dataclass
class Pivot:
    idx: int
    price: float
    kind: str        # "H" | "L"
    usable_from: int  # daily index from which the pivot is usable


def qualified_pivots(daily: pd.DataFrame, lv: dict) -> tuple[list[Pivot], np.ndarray]:
    h = daily["high_adj"].to_numpy(float)
    l = daily["low_adj"].to_numpy(float)
    c = daily["close_adj"].to_numpy(float)
    atr = wilder_atr(h, l, c, lv["daily_atr_period"])
    k, w, mult = lv["pivot_bars_each_side"], lv["qualify_window_sessions"], lv["qualify_atr_mult"]
    ph, pl = pivot_flags(h, l, k)
    n = len(h)
    pivots: list[Pivot] = []
    for p in np.flatnonzero(ph | pl):
        if np.isnan(atr[p]):
            continue
        last = min(p + w, n - 1)
        for kind in ("H", "L"):
            if (kind == "H" and not ph[p]) or (kind == "L" and not pl[p]):
                continue
            if kind == "H":
                hit = np.flatnonzero(l[p + 1:last + 1] <= h[p] - mult * atr[p])
                price = h[p]
            else:
                hit = np.flatnonzero(h[p + 1:last + 1] >= l[p] + mult * atr[p])
                price = l[p]
            if len(hit):
                m = p + 1 + int(hit[0])
                pivots.append(Pivot(int(p), float(price), kind, max(int(p) + k, m)))
    return pivots, atr


def build_zones(pivots: list[Pivot], atr_t: float, t: int, lv: dict) -> list[Zone]:
    if not pivots or not np.isfinite(atr_t):
        return []
    ps = sorted(pivots, key=lambda q: (q.price, q.idx))
    prices = np.array([q.price for q in ps])
    idxs = np.array([q.idx for q in ps])
    max_span = lv["zone_max_span_atr"] * atr_t
    min_w = lv["zone_min_width_atr"] * atr_t
    min_n = lv["zone_min_pivots"]
    cands = []
    n = len(ps)
    for i in range(n):
        for j in range(i + min_n - 1, n):
            span = prices[j] - prices[i]
            if span > max_span + 1e-9:
                break
            cands.append((-(j - i + 1), span, -int(idxs[i:j + 1].max()), prices[i], i, j))
    cands.sort()
    used = np.zeros(n, bool)
    zones: list[Zone] = []
    for negc, span, _, _, i, j in cands:
        if used[i:j + 1].any():
            continue
        bottom, top = float(prices[i]), float(prices[j])
        if top - bottom < min_w:
            mid = (top + bottom) / 2
            bottom, top = floor_tick(mid - min_w / 2), ceil_tick(mid + min_w / 2)
        z = Zone(bottom, top, -negc, t, tuple(int(x) for x in idxs[i:j + 1]))
        if any(z.overlaps(o) for o in zones):
            continue
        used[i:j + 1] = True
        zones.append(z)
    return sorted(zones, key=lambda z: z.bottom)


def zone_table(daily: pd.DataFrame, lv: dict) -> dict[int, list[Zone]]:
    """Zones built at each completed daily index t (to be used on the next trade date)."""
    pivots, atr = qualified_pivots(daily, lv)
    L = lv["pivot_lookback_sessions"]
    out: dict[int, list[Zone]] = {}
    for t in range(len(daily)):
        act = [q for q in pivots if q.usable_from <= t and q.idx >= t - L + 1]
        out[t] = build_zones(act, atr[t], t, lv)
    return out
