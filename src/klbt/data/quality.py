"""Data-quality checks for the NQ pipeline. Report only: nothing is filled, dropped or invented."""
from __future__ import annotations

import numpy as np
import pandas as pd

from klbt.data.calendar import ET, expected_cme_close

TICK = 0.25


def duplicates(bars_all: pd.DataFrame) -> dict:
    key_dup = bars_all.duplicated(["instrument_id", "ts"], keep=False)
    exact = bars_all.duplicated(keep=False)
    return dict(rows=len(bars_all), key_duplicates=int(key_dup.sum()), exact_duplicates=int(exact.sum()),
                examples=bars_all[key_dup].head(10))


def bad_prices(out: pd.DataFrame) -> dict:
    o, h, l, c, v = (out[k] for k in ["open", "high", "low", "close", "volume"])
    checks = {
        "nan_price": out[["open", "high", "low", "close"]].isna().any(axis=1),
        "nonpositive": (out[["open", "high", "low", "close"]] <= 0).any(axis=1),
        "high_below_open_close": h < np.maximum(o, c),
        "low_above_open_close": l > np.minimum(o, c),
        "off_tick": out[["open", "high", "low", "close"]].apply(
            lambda s: (np.abs(s / TICK - np.round(s / TICK)) > 1e-6)).any(axis=1),
        "nonpositive_volume": v <= 0,
    }
    counts = {k: int(m.sum()) for k, m in checks.items()}
    any_bad = np.logical_or.reduce(list(checks.values()))
    return dict(counts=counts, examples=out[any_bad].head(20))


def spikes(cont: pd.DataFrame, threshold: float = 0.015, top: int = 15) -> dict:
    """Large 1-minute moves on the front contract (same trade date). Flagged for review, not removed."""
    c = cont.sort_values("ts")
    prev = c["close"].shift(1)
    same = c["trade_date"].eq(c["trade_date"].shift(1)) & c["symbol"].eq(c["symbol"].shift(1))
    ret = (c["close"] / prev - 1).where(same)
    rng = (c["high"] - c["low"]) / c["open"]
    big = c.assign(ret=ret, range_pct=rng)
    flagged = big[(big["ret"].abs() > threshold) | (big["range_pct"] > threshold)]
    worst = big.reindex(big["ret"].abs().sort_values(ascending=False).index).head(top)
    return dict(n_flagged=len(flagged), threshold=threshold, worst=worst, flagged=flagged)


def missing_sessions(cont: pd.DataFrame, nyse: pd.DataFrame, start, end) -> list:
    days = nyse.index[(nyse.index >= pd.Timestamp(start)) & (nyse.index <= pd.Timestamp(end))]
    have = set(pd.DatetimeIndex(cont["trade_date"].unique()))
    return [d for d in days if d not in have]


def outside_sessions(cont: pd.DataFrame, cme: pd.DataFrame) -> pd.DataFrame:
    """Bars after CME's close (17:15 ET before 2015-09-19, 17:00 ET after) and before 18:00 ET,
    on Saturdays, Sunday before 18:00, or not inside any CME calendar session (calendar early
    closes extended to 13:15 ET). Flagged only; D1 folds 17:xx bars into the prior 1H bar."""
    et = cont["ts"].dt.tz_convert(ET)
    hhmm = et.dt.hour * 60 + et.dt.minute
    wd = et.dt.weekday
    close_min = pd.Series(17 * 60, index=cont.index).where(cont["trade_date"] >= pd.Timestamp("2015-09-19"), 17 * 60 + 15)
    maint = (hhmm >= close_min) & (hhmm < 18 * 60)
    weekend = (wd == 5) | ((wd == 6) & (hhmm < 18 * 60)) | ((wd == 4) & (hhmm >= 18 * 60))
    opens = cme["market_open"].dt.tz_convert("UTC").values.astype("datetime64[ns]")
    closes = cme["market_close"].dt.tz_convert("UTC")
    # tolerate the known 13:00-vs-13:15 calendar error on early closes
    closes = closes.where(closes.dt.tz_convert(ET).dt.strftime("%H:%M") != "13:00",
                          closes + pd.Timedelta(minutes=15)).values.astype("datetime64[ns]")
    ts = cont["ts"].values.astype("datetime64[ns]")
    i = np.searchsorted(opens, ts, side="right") - 1
    inside = (i >= 0) & (ts < closes[np.clip(i, 0, None)])
    flags = cont.assign(maintenance_window=maint.values, weekend=weekend.values, not_in_calendar=~inside)
    return flags[flags["maintenance_window"] | flags["weekend"] | flags["not_in_calendar"]]


def rth_missing_minutes(cont: pd.DataFrame, nyse: pd.DataFrame, start, end) -> pd.DataFrame:
    """Per NYSE day, regular-hours minutes (09:30 to close) with no front-contract bar."""
    days = nyse[(nyse.index >= pd.Timestamp(start)) & (nyse.index <= pd.Timestamp(end))]
    have = set(cont["ts"].values.astype("datetime64[ns]").astype(np.int64))
    rows = []
    for d, r in days.iterrows():
        mins = pd.date_range(r["open"], r["close"], freq="min", inclusive="left").tz_convert("UTC").as_unit("ns")
        miss = [m for m in mins.asi8 if m not in have]
        if miss:
            rows.append(dict(date=d.date(), expected=len(mins), missing=len(miss),
                             first_missing_et=pd.Timestamp(miss[0], tz="UTC").tz_convert(ET).strftime("%H:%M"),
                             missing_et=",".join(pd.DatetimeIndex(pd.to_datetime(miss[:20], utc=True))
                                                 .tz_convert(ET).strftime("%H:%M"))))
    return pd.DataFrame(rows)


def empty_open_hours(hourly: pd.DataFrame, cme: pd.DataFrame) -> pd.DataFrame:
    """Clock hours fully inside a CME calendar session with zero bars."""
    have = set(hourly["hour_start"].values.astype("datetime64[ns]").astype(np.int64))
    rows = []
    for d, r in cme.iterrows():
        o = r["market_open"].tz_convert("UTC").ceil("h")
        c = r["market_close"].tz_convert("UTC")
        for h in pd.date_range(o, c - pd.Timedelta(hours=1), freq="h"):
            if h.value not in have:
                rows.append(dict(cme_date=d.date(), hour_start_et=h.tz_convert(ET)))
    return pd.DataFrame(rows)


def long_gaps(cont: pd.DataFrame, cme: pd.DataFrame, min_open_minutes: int = 30) -> pd.DataFrame:
    """Gaps between consecutive front bars that cover >= N minutes of calendar-open time."""
    c = cont.sort_values("ts")
    t = c["ts"].values.astype("datetime64[ns]")
    gaps_start = t[:-1] + np.timedelta64(1, "m")
    gaps_end = t[1:]
    sel = (gaps_end - gaps_start) >= np.timedelta64(min_open_minutes, "m")
    o = cme["market_open"].dt.tz_convert("UTC").values.astype("datetime64[ns]")
    cl = cme["market_close"].dt.tz_convert("UTC").values.astype("datetime64[ns]")
    rows = []
    for a, b in zip(gaps_start[sel], gaps_end[sel]):
        lo = max(np.searchsorted(cl, a, side="right"), 0)
        hi = np.searchsorted(o, b, side="left")
        open_ns = 0
        for k in range(lo, hi):
            s, e = max(o[k], a), min(cl[k], b)
            if e > s:
                open_ns += int((e - s) / np.timedelta64(1, "m"))
        if open_ns >= min_open_minutes:
            rows.append(dict(gap_start_et=pd.Timestamp(a, tz="UTC").tz_convert(ET),
                             gap_end_et=pd.Timestamp(b, tz="UTC").tz_convert(ET),
                             open_minutes_missing=open_ns))
    return pd.DataFrame(rows)


def early_close_check(daily: pd.DataFrame, nyse: pd.DataFrame, cme: pd.DataFrame) -> pd.DataFrame:
    """Compare each trade date's last bar end with CME's actual close (17:15 ET until 2015-09-18,
    17:00 ET after, 13:15 ET on NYSE early-close days) and with the CME_Equity calendar library.
    A last bar ending a few minutes early (no trade in the final minutes) is reported as 'early'."""
    d = daily.set_index("trade_date")
    rows = []
    cme_close = cme["market_close"]
    for td, r in d.iterrows():
        et_last = r["last_end"].tz_convert(ET)
        early = bool(nyse.loc[td, "early_close"]) if td in nyse.index else None
        expected = (td + expected_cme_close(td, bool(early))).tz_localize(ET)
        lib = cme_close.get(td)
        if et_last != expected or (lib is not None and lib != expected):
            if et_last == expected:
                status = "match"
            elif expected - pd.Timedelta(minutes=15) <= et_last < expected:
                status = "early (no trades in final minutes)"
            elif et_last > expected and (et_last - expected) <= pd.Timedelta(minutes=60):
                status = "late print after close (folded, D1)"
            else:
                status = "MISMATCH"
            rows.append(dict(trade_date=td.date(), nyse_early_close=early, data_last_bar_end=et_last.strftime("%H:%M"),
                             expected_cme=expected.strftime("%H:%M"),
                             calendar_lib=lib.strftime("%H:%M") if lib is not None else "no session",
                             data_vs_expected=status))
    return pd.DataFrame(rows)


def holiday_folds(cont: pd.DataFrame, cme: pd.DataFrame, nyse: pd.DataFrame) -> pd.DataFrame:
    """CME sessions on NYSE holidays whose bars were folded into the next trade date."""
    hol = cme[~cme.index.isin(nyse.index)]
    rows = []
    for d, r in hol.iterrows():
        o, c = r["market_open"].tz_convert("UTC"), r["market_close"].tz_convert("UTC")
        seg = cont[(cont["ts"] >= o) & (cont["ts"] < c + pd.Timedelta(minutes=15))]
        rows.append(dict(cme_date=d.date(), calendar_close_et=r["market_close"].strftime("%H:%M"),
                         bars=len(seg), data_last_bar_end_et=(seg["ts"].max() + pd.Timedelta(minutes=1))
                         .tz_convert(ET).strftime("%H:%M") if len(seg) else "",
                         folded_into=seg["trade_date"].iloc[0].date() if len(seg) else ""))
    return pd.DataFrame(rows)
