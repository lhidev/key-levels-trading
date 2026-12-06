"""NQ futures: DBN -> Parquet, volume roll, forward (additive) adjustment, continuous 1-min series.

Roll (PLAN.md Q1 default, pending approval):
  The series starts with the highest-volume outright on the first trade date (warm-up only).
  For each later trade date D, roll from front F to the next quarterly contract N at D's
  18:00 ET open when N's total volume in completed trade date D-1 exceeded F's. Never roll back.
  A roll forced by F's expiry is flagged in the report.

Adjustment (Q2 default, pending approval):
  gap = close(F) - close(N) at the latest minute, within the last `gap_window_minutes` of actual
  trading in trade date D-1 (window ending at the last 1-min bar of either contract), in which
  both contracts have a bar. Offsets accumulate forward: the first contract has
  offset 0 and later contracts get offset_prev + gap, so past prices never change. With no
  common minute, raise (never invent a price).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from klbt.data.calendar import ET, assign_trade_date, trade_date_boundaries

OUTRIGHT_RE = re.compile(r"^NQ[HMUZ]\d{1,4}$")
RAW_OUTRIGHT_RE = re.compile(r"^NQ([HMUZ])\d{1,2}$")
TICK = 0.25


class DataError(RuntimeError):
    """Raised when data is missing or inconsistent. Nothing is ever filled in."""


# ----------------------------------------------------------------------------- DBN -> Parquet
def dbn_to_frames(ohlcv_path: Path, definition_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    import databento as db
    d = db.DBNStore.from_file(definition_path).to_df(map_symbols=False)
    d = d.reset_index()
    keep = [c for c in ["ts_recv", "ts_event", "instrument_id", "raw_symbol", "instrument_class",
                        "expiration", "activation", "min_price_increment", "security_type",
                        "asset", "user_defined_instrument"] if c in d.columns]
    d = d[keep]
    store = db.DBNStore.from_file(ohlcv_path)
    b = store.to_df(map_symbols=False).reset_index()
    b = b.rename(columns={"ts_event": "ts"})[["ts", "instrument_id", "open", "high", "low", "close", "volume"]]
    # symbol from definitions, valid between activation and expiration (instrument IDs can recycle)
    defs = (d.sort_values("ts_recv").groupby(["instrument_id", "raw_symbol"], as_index=False)
              .agg(expiration=("expiration", "last"), activation=("activation", "first"),
                   instrument_class=("instrument_class", "last")))
    b = b.merge(defs[["instrument_id", "raw_symbol", "expiration", "activation", "instrument_class"]],
                on="instrument_id", how="left")
    valid = b["raw_symbol"].notna() & (b["ts"] <= b["expiration"] + pd.Timedelta(days=1)) & (
        b["activation"].isna() | (b["ts"] >= b["activation"] - pd.Timedelta(days=1)))
    # An instrument id mapping to >1 symbol is resolved by the validity window; ambiguity is an error
    b = b[valid | b["raw_symbol"].isna()]
    if (b.groupby(["instrument_id", "ts"])["raw_symbol"].nunique() > 1).any():
        raise DataError("instrument_id maps to more than one symbol at the same time")
    b["symbol"] = contract_code(b["raw_symbol"], b["expiration"])
    b = b.drop(columns=["activation"])
    return b.sort_values(["ts", "instrument_id"]).reset_index(drop=True), d


def contract_code(raw_symbol: pd.Series, expiration: pd.Series) -> pd.Series:
    """Unique contract name. CME raw symbols use a one-digit year (NQZ5 is Dec 2015 *and*
    Dec 2025), so outrights are renamed with the 4-digit expiry year, e.g. NQZ2015.
    Spreads and anything else keep the raw symbol."""
    m = raw_symbol.fillna("").str.extract(RAW_OUTRIGHT_RE)[0]
    year = expiration.dt.tz_convert("America/New_York").dt.year.astype("Int64").astype(str)
    return ("NQ" + m + year).where(m.notna(), raw_symbol)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression="zstd", index=False)


# ----------------------------------------------------------------------------- roll
@dataclass
class Roll:
    trade_date: pd.Timestamp     # first trade date on the new contract
    old: str
    new: str
    old_vol_prev: int
    new_vol_prev: int
    gap_time_utc: pd.Timestamp | None
    old_close: float
    new_close: float
    gap: float
    offset_new: float
    forced_by_expiry: bool


def outrights(bars: pd.DataFrame) -> pd.DataFrame:
    return bars[bars["symbol"].fillna("").str.match(OUTRIGHT_RE)].copy()


def daily_volume(out: pd.DataFrame) -> pd.DataFrame:
    """Volume per (trade_date, symbol)."""
    return out.groupby(["trade_date", "symbol"])["volume"].sum().unstack(fill_value=0)


def choose_fronts(out: pd.DataFrame, trade_dates: pd.DatetimeIndex) -> tuple[pd.Series, list[dict]]:
    """Front contract per trade date using prior-session volume. Returns (front, roll events)."""
    vol = daily_volume(out).reindex(trade_dates, fill_value=0)
    expiry = out.groupby("symbol")["expiration"].max().sort_values()
    order = list(expiry.index)
    fronts = pd.Series(index=trade_dates, dtype=object)
    events = []
    first = trade_dates[0]
    cur = vol.loc[first].idxmax()                 # warm-up initialisation only
    fronts.iloc[0] = cur
    for i in range(1, len(trade_dates)):
        d, prev = trade_dates[i], trade_dates[i - 1]
        pos = order.index(cur)
        nxt = order[pos + 1] if pos + 1 < len(order) else None
        forced = False
        if nxt is not None and vol.loc[prev, nxt] > vol.loc[prev, cur]:
            events.append(dict(trade_date=d, old=cur, new=nxt, old_vol_prev=int(vol.loc[prev, cur]),
                               new_vol_prev=int(vol.loc[prev, nxt]), forced_by_expiry=False))
            cur = nxt
        elif nxt is not None and expiry[cur] < trade_date_boundaries(pd.DatetimeIndex([d]))[0]:
            events.append(dict(trade_date=d, old=cur, new=nxt, old_vol_prev=int(vol.loc[prev, cur]),
                               new_vol_prev=int(vol.loc[prev, nxt]), forced_by_expiry=True))
            cur = nxt
        fronts.iloc[i] = cur
    return fronts, events


def roll_gaps(out: pd.DataFrame, events: list[dict], trade_dates: pd.DatetimeIndex,
              window_minutes: int) -> list[Roll]:
    td_pos = {d: i for i, d in enumerate(trade_dates)}
    rolls, offset = [], 0.0
    by_sym = {s: g for s, g in out.groupby("symbol")}
    for e in events:
        prev = trade_dates[td_pos[e["trade_date"]] - 1]
        a = by_sym[e["old"]]
        b = by_sym[e["new"]]
        a = a[a["trade_date"] == prev].set_index("ts")["close"]
        b = b[b["trade_date"] == prev].set_index("ts")["close"]
        if len(a) == 0 or len(b) == 0:
            raise DataError(f"Roll {e['old']}->{e['new']}: a contract has no bars on {prev.date()}")
        end = max(a.index.max(), b.index.max()) + pd.Timedelta(minutes=1)   # end of actual trading
        start = end - pd.Timedelta(minutes=window_minutes)
        a = a[(a.index >= start) & (a.index < end)]
        b = b[(b.index >= start) & (b.index < end)]
        common = a.index.intersection(b.index)
        if len(common) == 0:
            raise DataError(f"No common minute for roll {e['old']}->{e['new']} in the final "
                            f"{window_minutes} min of trading on {prev.date()}")
        t = common.max()
        gap = float(a[t] - b[t])
        offset += gap
        rolls.append(Roll(e["trade_date"], e["old"], e["new"], e["old_vol_prev"], e["new_vol_prev"],
                          t, float(a[t]), float(b[t]), gap, offset, e["forced_by_expiry"]))
    return rolls


def continuous(out: pd.DataFrame, fronts: pd.Series, rolls: list[Roll]) -> pd.DataFrame:
    """Continuous 1-min series: raw prices of the front contract plus forward-adjusted prices."""
    sel = out.merge(fronts.rename("front"), left_on="trade_date", right_index=True)
    sel = sel[sel["symbol"] == sel["front"]].drop(columns=["front"])
    off = pd.Series(0.0, index=fronts.index)
    for r in rolls:
        off.loc[off.index >= r.trade_date] = r.offset_new
    sel["offset"] = sel["trade_date"].map(off)
    for c in ["open", "high", "low", "close"]:
        sel[c + "_adj"] = sel[c] + sel["offset"]
    return sel.sort_values("ts").reset_index(drop=True)


def build_continuous(bars: pd.DataFrame, trade_dates: pd.DatetimeIndex, window_minutes: int):
    out = outrights(bars)
    out["trade_date"] = assign_trade_date(out["ts"], trade_dates)
    out = out[out["trade_date"].notna()]
    tds = trade_dates[trade_dates.isin(out["trade_date"].unique())]
    fronts, events = choose_fronts(out, tds)
    rolls = roll_gaps(out, events, tds, window_minutes)
    cont = continuous(out, fronts, rolls)
    return cont, fronts, rolls, out
