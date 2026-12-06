"""Exchange calendars, trade dates and DST handling.

Conventions (PLAN.md Q3/Q4, approved):
  * Trade dates are NYSE trading days. A CME Globex session that ends on a day the NYSE is closed
    (MLK, Presidents, Memorial, July 4, Labor, Thanksgiving, Good Friday abbreviated sessions,
    special closures) is folded into the next NYSE trading day, matching CME's trade-date
    convention for these holidays.
  * D1: a 1-minute bar starting at time t belongs to the first trade date D whose 18:00 ET
    boundary is strictly after t, so trade date D = [18:00 ET previous trade date, 18:00 ET D).
    (CME closed at 17:15 ET until 2015-09-18 and at 17:00 ET after; stray 17:xx prints exist.)
  * All clock logic is done in America/New_York; storage is UTC.
  * NYSE early closes (13:00 ET) come from exchange_calendars XNYS. On those days CME equity
    futures close at 13:15 ET. The flat time is 12:55 ET (Q4).
  * pandas_market_calendars CME_Equity is used for expected Globex trading intervals. Its
    early-close and holiday-halt times are known to be imprecise, so every comparison against
    the data is reported, never trusted blindly.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

ET = "America/New_York"
TRADE_DATE_BOUNDARY = pd.Timedelta(hours=18)  # D1: trade date ends 18:00 ET
CME_CLOSE_CHANGE = pd.Timestamp("2015-09-19")  # CME equity close 17:15 ET before, 17:00 ET from here
CME_EARLY_CLOSE = pd.Timedelta(hours=13, minutes=15)
NYSE_EARLY_CLOSE = pd.Timedelta(hours=13)


@lru_cache(maxsize=8)
def nyse_schedule(start: str, end: str) -> pd.DataFrame:
    """NYSE sessions: index = session date (naive), columns open/close (tz ET), early_close."""
    import exchange_calendars as xc
    cal = xc.get_calendar("XNYS", start=start, end=end)
    sess = cal.sessions
    df = pd.DataFrame({
        "open": cal.schedule.loc[sess, "open"].dt.tz_convert(ET),
        "close": cal.schedule.loc[sess, "close"].dt.tz_convert(ET),
    })
    df.index = pd.DatetimeIndex(sess.tz_localize(None) if sess.tz is not None else sess, name="date")
    df["early_close"] = df["close"].dt.hour < 16
    return df


@lru_cache(maxsize=8)
def cme_schedule(start: str, end: str) -> pd.DataFrame:
    """CME Globex equity sessions from pandas_market_calendars (ET)."""
    import pandas_market_calendars as mcal
    s = mcal.get_calendar("CME_Equity").schedule(start, end, tz=ET)
    s.index = pd.DatetimeIndex(s.index, name="cme_date")
    return s


def trade_date_boundaries(trade_dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """18:00 ET of each trade date, as UTC timestamps."""
    local = (trade_dates.normalize() + TRADE_DATE_BOUNDARY).tz_localize(ET)
    return local.tz_convert("UTC")


def assign_trade_date(ts_utc: pd.Series | pd.DatetimeIndex, trade_dates: pd.DatetimeIndex) -> np.ndarray:
    """Trade date for each bar start (UTC). NaT if after the last boundary."""
    ts = pd.DatetimeIndex(ts_utc).as_unit("ns")
    bounds = trade_date_boundaries(trade_dates).as_unit("ns")
    idx = np.searchsorted(bounds.asi8, ts.asi8, side="right")
    out = np.full(len(ts), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    ok = idx < len(trade_dates)
    out[ok] = trade_dates.as_unit("ns").values[idx[ok]]
    return out


def flat_time(trade_date: pd.Timestamp, nyse: pd.DataFrame, normal: str = "15:55",
              early_minutes_before: int = 5) -> pd.Timestamp:
    """Flat-by time (ET) for a trade date: 15:55, or 5 min before the NYSE early close."""
    d = pd.Timestamp(trade_date).normalize()
    if nyse.loc[d, "early_close"]:
        return nyse.loc[d, "close"] - pd.Timedelta(minutes=early_minutes_before)
    return (d + pd.Timedelta(normal + ":00")).tz_localize(ET)


def expected_cme_close(trade_date: pd.Timestamp, nyse_early: bool) -> pd.Timedelta:
    """Time of day CME equity futures actually closed (for data-quality checks only)."""
    if nyse_early:
        return CME_EARLY_CLOSE
    return pd.Timedelta(hours=17, minutes=15) if trade_date < CME_CLOSE_CHANGE else pd.Timedelta(hours=17)


def to_et(ts_utc) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(ts_utc).tz_convert(ET)
