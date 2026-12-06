"""1H bars on the clock hour and daily bars per CME trade date (18:00-17:00 ET).

Both are built only from 1-minute bars that exist; nothing is filled. A bar is complete
(usable) only at its end time:
  * 1H: `end` = hour start + 1h (clock). On early-close days the last bar is partial; its
    `last_end` (last minute + 1 min) is also stored.
  * daily: the trade date's 17:00 ET boundary (13:15 ET on CME early-close days).
Since rolls happen only at trade-date boundaries, each bar comes from a single contract.
"""
from __future__ import annotations

import pandas as pd

from klbt.data.calendar import ET

PRICE_COLS = ["open", "high", "low", "close", "open_adj", "high_adj", "low_adj", "close_adj"]
AGG = {"open": "first", "high": "max", "low": "min", "close": "last",
       "open_adj": "first", "high_adj": "max", "low_adj": "min", "close_adj": "last",
       "volume": "sum", "symbol": "first", "offset": "first", "ts": ["first", "last", "size"]}


def _flatten(g: pd.DataFrame) -> pd.DataFrame:
    g.columns = [a if b in ("first", "max", "min", "last", "sum") and a != "ts" else f"{a}_{b}"
                 for a, b in g.columns]
    return g.rename(columns={"ts_first": "first_ts", "ts_last": "last_ts", "ts_size": "n_minutes"})


def hourly(cont: pd.DataFrame) -> pd.DataFrame:
    """Clock-hour bars. ET offsets are whole hours, so flooring in UTC equals flooring in ET."""
    c = cont.copy()
    c["hour_start"] = c["ts"].dt.floor("h")
    g = _flatten(c.groupby(["trade_date", "hour_start"]).agg(AGG)).reset_index()
    g["end"] = g["hour_start"] + pd.Timedelta(hours=1)
    g["last_end"] = g["last_ts"] + pd.Timedelta(minutes=1)
    g["end_et"] = g["end"].dt.tz_convert(ET)
    return g.sort_values("hour_start").reset_index(drop=True)


def daily(cont: pd.DataFrame) -> pd.DataFrame:
    g = _flatten(cont.groupby("trade_date").agg(AGG)).reset_index()
    g["last_end"] = g["last_ts"] + pd.Timedelta(minutes=1)
    return g.sort_values("trade_date").reset_index(drop=True)
