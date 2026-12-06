"""Swappable bar providers. Every provider returns 1-minute bars with columns
ts (UTC, bar start), open, high, low, close, volume and applies the final-period cutoff
before anything else can see the data.

The final period (2025-01-01 onward, America/New_York) must never reach code or reports until
the user asks. `apply_cutoff` drops it at import time, and `assert_before_cutoff` guards
downstream code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

from klbt.data.calendar import ET

FINAL_START_ET = pd.Timestamp("2025-01-01 00:00", tz=ET)


class FinalPeriodLeak(RuntimeError):
    pass


def apply_cutoff(df: pd.DataFrame, cutoff: pd.Timestamp = FINAL_START_ET, ts_col: str = "ts"):
    """Drop every row at or after the cutoff. Returns (kept, n_dropped)."""
    keep = df[ts_col] < cutoff
    return df.loc[keep].reset_index(drop=True), int((~keep).sum())


def assert_before_cutoff(df: pd.DataFrame, cutoff: pd.Timestamp = FINAL_START_ET, ts_col: str = "ts"):
    if len(df) and df[ts_col].max() >= cutoff:
        raise FinalPeriodLeak(f"data at/after {cutoff} present: {df[ts_col].max()}")


class BarProvider(Protocol):
    def load(self, symbol: str) -> pd.DataFrame: ...


@dataclass
class CSVProvider:
    """CSV import for vendor files (e.g. VIX and split-adjusted stocks).

    Originals stay outside the repo (`root`); this reads them, drops the final period first,
    and returns UTC bars. Timestamps without a zone are interpreted in `tz` (vendor default ET).
    `ts_is` says whether the vendor timestamp marks the bar start or the bar end.
    """
    root: Path
    pattern: str = "{symbol}.csv"
    tz: str = ET
    ts_col: str = "timestamp"
    ts_is: str = "start"                  # "start" | "end"
    bar_minutes: int = 1
    has_header: bool = True
    columns: tuple[str, ...] = ("timestamp", "open", "high", "low", "close", "volume")
    cutoff: pd.Timestamp = FINAL_START_ET
    last_dropped: int = 0

    def load(self, symbol: str) -> pd.DataFrame:
        path = Path(self.root) / self.pattern.format(symbol=symbol)
        raw = pd.read_csv(path, header=0 if self.has_header else None,
                          names=None if self.has_header else list(self.columns))
        if self.ts_col not in raw.columns:
            raise ValueError(f"{path}: no '{self.ts_col}' column")
        ts = pd.to_datetime(raw[self.ts_col])
        ts = ts.dt.tz_localize(self.tz, ambiguous="raise", nonexistent="raise") if ts.dt.tz is None \
            else ts.dt.tz_convert(self.tz)
        if self.ts_is == "end":
            ts = ts - pd.Timedelta(minutes=self.bar_minutes)
        df = pd.DataFrame({"ts": ts})
        for c in ["open", "high", "low", "close"]:
            df[c] = pd.to_numeric(raw[c], errors="raise")
        df["volume"] = pd.to_numeric(raw["volume"], errors="raise") if "volume" in raw.columns else pd.NA
        # Final-period cutoff happens here, before any other processing or validation.
        df, self.last_dropped = apply_cutoff(df, self.cutoff)
        df["ts"] = df["ts"].dt.tz_convert("UTC")
        return df.sort_values("ts").reset_index(drop=True)


@dataclass
class ParquetFuturesProvider:
    """NQ outright 1-min bars converted from the Databento batch files."""
    path: Path

    def load(self, symbol: str = "NQ") -> pd.DataFrame:
        df = pd.read_parquet(self.path)
        df, n = apply_cutoff(df, FINAL_START_ET)
        if n:
            raise FinalPeriodLeak(f"{n} futures bars at/after 2025-01-01 in {self.path}")
        return df
