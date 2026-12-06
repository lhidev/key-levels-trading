"""Setup state machines for Version A (reversal) and Version B (breakout) on 1H bars.

Walks completed 1H bars in time order. At each bar, in this order:
  1. If the bar's trade date is excluded (D3): cancel every live setup and start none.
  2. Update live setups (cancel / confirm / sweep / expire).
  3. Look for new triggers (A: sweep, B: break) against the trade date's zones. A trigger is
     blocked while a live setup of the same version and direction has an overlapping zone.

Bar counts ("within the next 6 bars") count 1H bars as they exist, across nights and days (Q17).
All prices are forward-adjusted. Setups keep the zone they started with (Q14).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from klbt.data.calendar import ET
from klbt.indicators import pivot_flags, wilder_atr
from klbt.levels import Zone, ceil_tick, floor_tick

LONG, SHORT = 1, -1


@dataclass
class Setup:
    version: str
    direction: int
    zone: Zone
    trigger_i: int                   # A: sweep bar; B: break bar
    trigger_end: pd.Timestamp
    sweep_i: int | None = None
    sweep_end: pd.Timestamp | None = None
    extreme: float | None = None     # A: sweep high/low; B: highest high / lowest low break..sweep
    swing_level: float | None = None  # A only
    deadline_i: int = 0
    status: str = "live"             # live | confirmed | cancelled | expired
    reason: str = ""
    end_i: int | None = None
    conf_end: pd.Timestamp | None = None
    conf_close: float | None = None
    stop: float | None = None
    atr_conf: float | None = None
    events: list = field(default_factory=list)

    @property
    def key(self):
        return (self.version, self.direction, self.trigger_end, self.zone.bottom, self.zone.top)


def prepare_hourly(h: pd.DataFrame, hp: dict, swing_k: int | None):
    o = h["open_adj"].to_numpy(float)
    hi = h["high_adj"].to_numpy(float)
    lo = h["low_adj"].to_numpy(float)
    cl = h["close_adj"].to_numpy(float)
    atr = wilder_atr(hi, lo, cl, hp["atr_period"])
    last_sl = np.full(len(h), -1)
    last_sh = np.full(len(h), -1)
    if swing_k:
        sh, sl = pivot_flags(hi, lo, swing_k)
        cur_l = cur_h = -1
        for i in range(len(h)):
            j = i - swing_k                      # swing at j is confirmed when bar j+k closes
            if j >= 0:
                if sl[j]:
                    cur_l = j
                if sh[j]:
                    cur_h = j
            last_sl[i], last_sh[i] = cur_l, cur_h
    return o, hi, lo, cl, atr, last_sl, last_sh


def run_version(version: str, h: pd.DataFrame, daily: pd.DataFrame, zones: dict[int, list[Zone]],
                cfg: dict, excluded: set, log: list | None = None) -> tuple[list[Setup], Counter]:
    """`log`, if given, receives (bar_end, kind, direction) for triggers, blocked triggers and
    missing swing references, so funnels can be restricted to a period."""
    hp, va, vb = cfg["hourly"], cfg["version_a"], cfg["version_b"]
    tick = cfg["contract"]["tick_size"]
    h = h.sort_values("end").reset_index(drop=True)
    o, hi, lo, cl, atr, last_sl, last_sh = prepare_hourly(h, hp, va["swing_bars_each_side"] if version == "A" else None)
    td = h["trade_date"].to_numpy("datetime64[ns]")
    ends = list(h["end"])
    d_dates = daily["trade_date"].to_numpy("datetime64[ns]")
    zone_t = np.searchsorted(d_dates, td, side="left") - 1
    excl = np.isin(td, np.array(sorted(excluded), dtype="datetime64[ns]")) if excluded else np.zeros(len(h), bool)
    funnel: Counter = Counter()
    live: list[Setup] = []
    done: list[Setup] = []
    buf = hp["stop_buffer_atr"]

    def end_setup(s: Setup, i: int, status: str, reason: str = ""):
        s.status, s.reason, s.end_i = status, reason, i
        s.events.append((ends[i], status, reason))
        funnel[f"{status}:{reason}" if reason else status] += 1

    for i in range(len(h)):
        # 1. D3 exclusions
        if excl[i]:
            for s in live:
                end_setup(s, i, "cancelled", "excluded_date")
            done += live
            live = []
            continue
        # 2. update live setups
        still = []
        for s in live:
            d = s.direction
            if version == "A":
                if -d * (cl[i] - s.extreme) > 0:                     # short: close > sweep high
                    end_setup(s, i, "cancelled", "close_beyond_sweep_extreme")
                elif d * (cl[i] - s.swing_level) > 0:                 # short: close < swing low
                    seg = slice(s.trigger_i, i + 1)
                    raw = hi[seg].max() + buf * atr[i] if d == SHORT else lo[seg].min() - buf * atr[i]
                    s.stop = ceil_tick(raw, tick) if d == SHORT else floor_tick(raw, tick)
                    s.conf_end, s.conf_close, s.atr_conf = ends[i], cl[i], atr[i]
                    s.events.append((ends[i], "stop", (s.stop, float(atr[i]))))
                    end_setup(s, i, "confirmed")
                elif i >= s.deadline_i:
                    end_setup(s, i, "expired", "no_confirmation")
            else:
                z = s.zone
                if (d == LONG and cl[i] < z.bottom) or (d == SHORT and cl[i] > z.top):
                    end_setup(s, i, "cancelled", "close_through_zone")
                elif s.sweep_i is None:
                    prior_ok = lo[i] < lo[i - 1] if d == LONG else hi[i] > hi[i - 1]
                    into = lo[i] <= z.top if d == LONG else hi[i] >= z.bottom
                    back = cl[i] > z.top if d == LONG else cl[i] < z.bottom
                    if prior_ok and into and back:
                        s.sweep_i, s.sweep_end = i, ends[i]
                        seg = slice(s.trigger_i, i + 1)
                        s.extreme = hi[seg].max() if d == LONG else lo[seg].min()
                        s.deadline_i = i + vb["confirm_window_bars"]
                        s.events.append((ends[i], "sweep", s.extreme))
                        funnel["sweeps"] += 1
                    elif i >= s.deadline_i:
                        end_setup(s, i, "expired", "no_sweep")
                else:
                    if d * (cl[i] - s.extreme) > 0:
                        seg = slice(s.sweep_i, i + 1)
                        raw = lo[seg].min() - buf * atr[i] if d == LONG else hi[seg].max() + buf * atr[i]
                        s.stop = floor_tick(raw, tick) if d == LONG else ceil_tick(raw, tick)
                        s.conf_end, s.conf_close, s.atr_conf = ends[i], cl[i], atr[i]
                        s.events.append((ends[i], "stop", (s.stop, float(atr[i]))))
                        end_setup(s, i, "confirmed")
                    elif i >= s.deadline_i:
                        end_setup(s, i, "expired", "no_confirmation")
            (done if s.status != "live" else still).append(s)
        live = still
        # 3. new triggers
        if i == 0 or zone_t[i] < 0:
            continue
        for z in zones.get(int(zone_t[i]), []):
            for d in (LONG, SHORT):
                if version == "A":
                    edge = z.top if d == SHORT else z.bottom
                    prev_ok = cl[i - 1] < edge if d == SHORT else cl[i - 1] > edge
                    swept = (hi[i] >= edge + va["sweep_min_ticks_beyond_zone"] * tick and cl[i] < edge) if d == SHORT \
                        else (lo[i] <= edge - va["sweep_min_ticks_beyond_zone"] * tick and cl[i] > edge)
                    if not (prev_ok and swept):
                        continue
                    funnel["triggers"] += 1
                    funnel[f"triggers_{'long' if d == LONG else 'short'}"] += 1
                    if log is not None:
                        log.append((ends[i], "trigger", d))
                else:
                    if d == LONG:
                        hit = cl[i] >= z.top + vb["break_atr_mult"] * atr[i] and cl[i - 1] <= z.top
                    else:
                        hit = cl[i] <= z.bottom - vb["break_atr_mult"] * atr[i] and cl[i - 1] >= z.bottom
                    if not hit or np.isnan(atr[i]):
                        continue
                    funnel["triggers"] += 1
                    funnel[f"triggers_{'long' if d == LONG else 'short'}"] += 1
                    if log is not None:
                        log.append((ends[i], "trigger", d))
                if any(s.direction == d and s.zone.overlaps(z) for s in live):
                    funnel["blocked_overlapping_live_setup"] += 1
                    if log is not None:
                        log.append((ends[i], "blocked_overlapping_live_setup", d))
                    continue
                s = Setup(version, d, z, i, ends[i])
                if version == "A":
                    ref = last_sl[i] if d == SHORT else last_sh[i]
                    if ref < 0:
                        funnel["no_swing_reference"] += 1
                        if log is not None:
                            log.append((ends[i], "no_swing_reference", d))
                        continue
                    s.sweep_i, s.sweep_end = i, ends[i]
                    s.extreme = hi[i] if d == SHORT else lo[i]
                    s.swing_level = lo[ref] if d == SHORT else hi[ref]
                    s.deadline_i = i + va["confirm_window_bars"]
                    s.events.append((ends[i], "sweep", (s.extreme, s.swing_level)))
                else:
                    s.deadline_i = i + vb["sweep_window_bars"]
                    s.events.append((ends[i], "break", float(atr[i])))
                funnel["setups_started"] += 1
                live.append(s)
    for s in live:
        s.events.append((None, "live_at_end", None))
    return done + live, funnel


def entry_window(setups: list[Setup], cfg: dict, nyse: pd.DataFrame) -> pd.DataFrame:
    """Confirmed setups with window flags. In window: confirmation close 10:00-15:00 ET
    inclusive, on an NYSE trading day equal to its trade date, strictly before that day's flat
    time (no entry at/after flat time), trade date not excluded."""
    ex = cfg["execution"]
    w0 = pd.Timedelta(ex["confirm_close_window"]["start"] + ":00")
    w1 = pd.Timedelta(ex["confirm_close_window"]["end"] + ":00")
    rows = []
    for s in setups:
        if s.status != "confirmed":
            continue
        e = s.conf_end.tz_convert(ET)
        day = e.tz_localize(None).normalize()
        tod = e - e.normalize()
        td = None
        reason = ""
        if day not in nyse.index:
            reason = "not_nyse_trading_day"
        else:
            if nyse.loc[day, "early_close"]:
                flat = nyse.loc[day, "close"] - pd.Timedelta(minutes=ex["early_close_flat_minutes_before"])
            else:
                flat = (day + pd.Timedelta(ex["flat_time"] + ":00")).tz_localize(ET)
            if not (w0 <= tod <= w1):
                reason = "outside_10_15"
            elif e >= flat:
                reason = "at_or_after_flat_time"
        rows.append(dict(version=s.version, direction=s.direction, conf_end=s.conf_end, sweep_end=s.sweep_end,
                         trigger_end=s.trigger_end, zone_bottom=s.zone.bottom, zone_top=s.zone.top,
                         conf_close=s.conf_close, stop=s.stop, in_window=reason == "", window_reason=reason,
                         zone_distance=s.zone.distance(s.conf_close)))
    return pd.DataFrame(rows)
