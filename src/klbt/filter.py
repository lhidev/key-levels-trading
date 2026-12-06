"""Mandatory Mag 7 / VIX regime filter, checked at the confirmation close.

  mag7  = equal-weight mean of the 7 simple returns from the prior regular-session reference close
  vix   = VIX change from the prior regular-session reference close
  Reference close: 16:00 ET (13:00 on NYSE early-close days) of the prior NYSE session, taken as
  the close of the last completed 1-min bar ending at or before that time.
  Current value: close of the last completed 1-min bar ending at or before the confirmation close.
  A value is missing if no such bar ends within `max_staleness_minutes` of the target time.

  mag7 > 0 and vix < 0 -> longs only; mag7 < 0 and vix > 0 -> shorts only; anything else (zeros
  included) -> no trade. Missing data -> no trade, logged (Q6).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from klbt.data.calendar import ET


class FilterDataError(RuntimeError):
    """More than the allowed share of confirmed setups lack filter data: stop and tell the user."""


@dataclass
class FilterResult:
    regime: str                  # "long" | "short" | "none" | "missing"
    mag7: float | None
    vix_change: float | None
    missing: tuple = ()

    def allows(self, direction: int) -> bool:
        return (self.regime == "long" and direction == 1) or (self.regime == "short" and direction == -1)


class MarketFilter:
    def __init__(self, stocks: dict[str, pd.DataFrame], vix: pd.DataFrame, nyse: pd.DataFrame,
                 max_staleness_minutes: int = 5, reference_time: str = "16:00"):
        self.series = {k: self._prep(v) for k, v in stocks.items()}
        self.vix = self._prep(vix)
        self.nyse = nyse
        self.stale = np.timedelta64(max_staleness_minutes, "m")
        self.ref_time = pd.Timedelta(reference_time + ":00")

    @staticmethod
    def _prep(df: pd.DataFrame):
        d = df.sort_values("ts")
        ends = (d["ts"] + pd.Timedelta(minutes=1)).to_numpy("datetime64[ns]")
        return ends, d["close"].to_numpy(float)

    def value_at(self, series, t: pd.Timestamp) -> float | None:
        ends, close = series
        tt = np.datetime64(t.tz_convert("UTC").tz_localize(None), "ns")
        i = np.searchsorted(ends, tt, side="right") - 1
        if i < 0 or tt - ends[i] > self.stale:
            return None
        return float(close[i])

    def reference_time_for(self, day: pd.Timestamp) -> pd.Timestamp | None:
        """16:00 ET (or the 13:00 early close) of the NYSE session before `day`."""
        idx = self.nyse.index
        pos = idx.searchsorted(day.normalize()) - 1
        if pos < 0:
            return None
        prev = idx[pos]
        if self.nyse.loc[prev, "early_close"]:
            return self.nyse.loc[prev, "close"]
        return (prev + self.ref_time).tz_localize(ET)

    def evaluate(self, t: pd.Timestamp) -> FilterResult:
        t_et = t.tz_convert(ET)
        ref = self.reference_time_for(t_et.tz_localize(None).normalize())
        missing = []
        rets = []
        for name, s in self.series.items():
            now = self.value_at(s, t)
            base = self.value_at(s, ref) if ref is not None else None
            if now is None:
                missing.append(f"{name}:now")
            if base is None:
                missing.append(f"{name}:reference")
            if now is not None and base is not None:
                rets.append(now / base - 1.0)
        vnow = self.value_at(self.vix, t)
        vbase = self.value_at(self.vix, ref) if ref is not None else None
        if vnow is None:
            missing.append("VIX:now")
        if vbase is None:
            missing.append("VIX:reference")
        if missing:
            return FilterResult("missing", None, None, tuple(missing))
        mag7 = float(np.mean(rets))
        dv = vnow - vbase
        if mag7 > 0 and dv < 0:
            return FilterResult("long", mag7, dv)
        if mag7 < 0 and dv > 0:
            return FilterResult("short", mag7, dv)
        return FilterResult("none", mag7, dv)
