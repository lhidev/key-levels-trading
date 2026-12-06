"""End-to-end signal pipeline for one version, computed from a point-in-time data view."""
from __future__ import annotations

import copy

import pandas as pd

from klbt.data.bars import point_in_time
from klbt.data.calendar import nyse_schedule
from klbt.levels import zone_table
from klbt.signals import entry_window, run_version


# Version B was closed as FAIL at the stage-2b setup-count gate (2026-12-06). Its code is kept for
# the record but it is excluded from every later run.
ACTIVE_VERSIONS = ("A",)
CLOSED_VERSIONS = {"B": "FAIL at stage 2b setup-count gate (77 < 100 total, 17 < 30 in 2022-2024)"}


def excluded_dates(cfg: dict) -> set:
    return {pd.Timestamp(e["date"]) for e in cfg["data"]["gaps"]["excluded_trade_dates"]}


def compute_signals(cont: pd.DataFrame, cfg: dict, version: str, as_of: pd.Timestamp | None = None,
                    nyse: pd.DataFrame | None = None):
    nyse = nyse if nyse is not None else nyse_schedule("2012-06-01", "2024-12-31")
    _, h, d = point_in_time(cont, as_of)
    zones = zone_table(d, cfg["levels"])
    setups, funnel = run_version(version, h, d, zones, cfg, excluded_dates(cfg))
    conf = entry_window(setups, cfg, nyse)
    return dict(hourly=h, daily=d, zones=zones, setups=setups, funnel=funnel, confirmations=conf)


def with_override(cfg: dict, dotted: str, value) -> dict:
    """Copy of cfg with one setting changed (for stress tests only)."""
    c = copy.deepcopy(cfg)
    sec, key = dotted.split(".")
    c[sec][key] = value
    return c
