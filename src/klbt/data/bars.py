"""1H bars on the clock hour and daily bars per trade date (D1: 18:00-18:00 ET).

Built only from 1-minute bars that exist; nothing is filled.

1H (D1): minutes are bucketed by clock hour in ET. Minutes from 17:00-17:59 ET join the latest
earlier 1H bar of the same trade date (normally the 16:00 bar), so there is never a separate 17:00
bar. The session's final 1H bar is complete only at the trade-date boundary (18:00 ET), because
a 17:xx print could still arrive until then. Which bar is final comes from the calendar, never
from the data, so it is known in real time: the 16:00 bar, or the 13:00 bar on NYSE early-close
days. Every other bar is complete at hour start + 1h. A 17:xx minute that would have to join a
bar that had already completed is flagged (`fold_into_completed_bar`) and stops the build.

Daily: one bar per trade date, complete at the boundary (18:00 ET of D).

`point_in_time(cont, as_of)` returns only what was knowable at `as_of`: minutes that had closed,
1H bars whose end <= as_of and daily bars whose boundary <= as_of. Every signal is computed from
this view, which is what the lookahead test exercises.
"""
from __future__ import annotations

import pandas as pd

from klbt.data.calendar import ET, nyse_schedule, trade_date_boundaries


def _early_close_dates() -> set:
    n = nyse_schedule("2012-06-01", "2024-12-31")
    return set(n.index[n["early_close"]])

AGG = {"open": "first", "high": "max", "low": "min", "close": "last",
       "open_adj": "first", "high_adj": "max", "low_adj": "min", "close_adj": "last",
       "volume": "sum", "symbol": "first", "offset": "first", "ts": ["first", "last", "size"]}


def _flatten(g: pd.DataFrame) -> pd.DataFrame:
    g.columns = [a if b in ("first", "max", "min", "last", "sum") and a != "ts" else f"{a}_{b}"
                 for a, b in g.columns]
    return g.rename(columns={"ts_first": "first_ts", "ts_last": "last_ts", "ts_size": "n_minutes"})


def _boundary_map(trade_dates) -> pd.Series:
    tds = pd.DatetimeIndex(pd.unique(trade_dates))
    return pd.Series(trade_date_boundaries(tds), index=tds)


def hourly(cont: pd.DataFrame) -> pd.DataFrame:
    if len(cont) == 0:
        return pd.DataFrame(columns=["trade_date", "hour_start", "end"])
    c = cont.sort_values("ts").copy()
    clock = c["ts"].dt.floor("h")              # ET offsets are whole hours: UTC floor == ET floor
    et_hour = c["ts"].dt.tz_convert(ET).dt.hour
    is17 = et_hour == 17
    hs = clock.where(~is17)
    hs = hs.groupby(c["trade_date"]).ffill()   # 17:xx -> latest earlier bar of the same trade date
    c["folded_17h"] = is17 & hs.notna()
    c["hour_start"] = hs.fillna(clock)         # a trade date with only 17:xx minutes keeps its own bar
    agg = dict(AGG, folded_17h="sum")
    g = _flatten(c.groupby(["trade_date", "hour_start"]).agg(agg)).reset_index()
    g = g.rename(columns={"folded_17h": "folded_17h_minutes"})
    g = g.sort_values("hour_start").reset_index(drop=True)
    g["end"] = g["hour_start"] + pd.Timedelta(hours=1)
    hs_et = g["hour_start"].dt.tz_convert(ET)
    same_day = hs_et.dt.tz_localize(None).dt.normalize() == g["trade_date"]
    early = g["trade_date"].isin(_early_close_dates())
    final = same_day & (((hs_et.dt.hour == 16) & ~early) | ((hs_et.dt.hour == 13) & early))
    g["is_session_final_bar"] = final
    g.loc[final, "end"] = g.loc[final, "trade_date"].map(_boundary_map(g["trade_date"]))
    g["fold_into_completed_bar"] = (g["folded_17h_minutes"] > 0) & ~final
    g["last_end"] = g["last_ts"] + pd.Timedelta(minutes=1)
    g["end_et"] = g["end"].dt.tz_convert(ET)
    return g


def daily(cont: pd.DataFrame) -> pd.DataFrame:
    if len(cont) == 0:
        return pd.DataFrame(columns=["trade_date", "end"])
    g = _flatten(cont.groupby("trade_date").agg(AGG)).reset_index()
    g["last_end"] = g["last_ts"] + pd.Timedelta(minutes=1)
    g["end"] = g["trade_date"].map(_boundary_map(g["trade_date"]))
    return g.sort_values("trade_date").reset_index(drop=True)


def point_in_time(cont: pd.DataFrame, as_of: pd.Timestamp | None = None):
    """(minutes, hourly, daily) knowable at `as_of` (UTC). None means the full data set."""
    if as_of is None:
        return cont, hourly(cont), daily(cont)
    m = cont[cont["ts"] + pd.Timedelta(minutes=1) <= as_of]
    h = hourly(m)
    d = daily(m)
    return m, h[h["end"] <= as_of].reset_index(drop=True), d[d["end"] <= as_of].reset_index(drop=True)
