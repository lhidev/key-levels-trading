"""Lookahead check: cut the input at many timestamps, rerun everything on the truncated data and
require every zone set, setup event, confirmation and stop up to the cut to equal the full run.

    python -m klbt.lookahead --cuts 100        # real NQ data; logs to runs.csv, prints PASS/FAIL only
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from klbt.config import ROOT, load_config, data_dir
from klbt.data.bars import point_in_time
from klbt.data.calendar import ET, nyse_schedule
from klbt.levels import zone_table
from klbt.signals import entry_window, run_version
from klbt.strategy import ACTIVE_VERSIONS, excluded_dates


def signal_state(cont, cfg, nyse, as_of=None, versions=("A", "B")):
    _, h, d = point_in_time(cont, as_of)
    zones = zone_table(d, cfg["levels"])
    out = {"zones": {pd.Timestamp(d["trade_date"].iloc[t]): [(z.bottom, z.top, z.n_pivots) for z in zl]
                     for t, zl in zones.items()}}
    for v in versions:
        setups, _ = run_version(v, h, d, zones, cfg, excluded_dates(cfg))
        ev = []
        for s in setups:
            for (t, kind, payload) in s.events:
                if t is not None:
                    ev.append((s.key, t, kind, repr(payload)))
        out[f"events_{v}"] = sorted(ev, key=lambda x: (x[1], repr(x[0]), x[2]))
        out[f"conf_{v}"] = entry_window(setups, cfg, nyse)
    return out


def compare(full: dict, cut_state: dict, cut: pd.Timestamp, versions=("A", "B")) -> list[str]:
    problems = []
    for td, zl in cut_state["zones"].items():
        if full["zones"].get(td) != zl:
            problems.append(f"zones differ for trade date {td.date()}")
    for v in versions:
        f_ev = [e for e in full[f"events_{v}"] if e[1] <= cut]
        if f_ev != cut_state[f"events_{v}"]:
            a, b = set(f_ev), set(cut_state[f"events_{v}"])
            problems.append(f"{v}: {len(a - b)} events only in full run, {len(b - a)} only in cut run "
                            f"(first: {sorted(a ^ b, key=lambda x: x[1])[:1]})")
        fc, cc = full[f"conf_{v}"], cut_state[f"conf_{v}"]
        fc = fc[fc["conf_end"] <= cut].reset_index(drop=True) if len(fc) else fc
        if len(fc) != len(cc) or (len(fc) and not fc.equals(cc.reset_index(drop=True))):
            problems.append(f"{v}: confirmations differ ({len(fc)} vs {len(cc)})")
    return problems


def special_cuts(start: str, end: str) -> list[pd.Timestamp]:
    ts = ["2015-03-08 18:00", "2015-03-08 18:30", "2015-11-01 18:00", "2016-03-13 19:00", "2020-11-01 18:00",
          "2015-09-18 17:10", "2015-09-18 17:59", "2015-09-18 18:00", "2018-06-08 17:00:30", "2018-06-10 18:00",
          "2019-07-04 12:00", "2019-07-05 10:00", "2019-11-29 13:10", "2019-11-29 17:30", "2019-02-27 10:00",
          "2020-03-16 09:45", "2018-12-05 09:00", "2021-04-02 09:00", "2022-12-16 15:00", "2024-12-31 16:30"]
    out = [pd.Timestamp(t, tz=ET).tz_convert("UTC") for t in ts]
    return [t for t in out if pd.Timestamp(start, tz=ET) <= t <= pd.Timestamp(end, tz=ET)]


def random_cuts(cont: pd.DataFrame, n: int, seed: int, start, end) -> list[pd.Timestamp]:
    rng = np.random.default_rng(seed)
    lo = pd.Timestamp(start, tz=ET).tz_convert("UTC").value
    hi = pd.Timestamp(end, tz=ET).tz_convert("UTC").value
    return [pd.Timestamp(int(x), tz="UTC").floor("s") for x in rng.integers(lo, hi, n)]


def event_cuts(full: dict, n: int, seed: int, versions=("A", "B")) -> list[pd.Timestamp]:
    """Cut exactly at decision times of the full run (each version's events), where a lookahead
    bug in the deciding bar would show up."""
    rng = np.random.default_rng(seed)
    out = []
    for v in versions:
        times = sorted({e[1] for e in full[f"events_{v}"]})
        if times:
            pick = rng.choice(len(times), size=min(n, len(times)), replace=False)
            out += [times[i] for i in sorted(pick)]
    return out


_G = {}


def _init(path, cfg):
    _G["cont"] = pd.read_parquet(path)
    _G["cfg"] = cfg
    _G["nyse"] = nyse_schedule("2012-06-01", "2024-12-31")


def _check(cut):
    st = signal_state(_G["cont"], _G["cfg"], _G["nyse"], cut, ACTIVE_VERSIONS)
    return cut, st


def main(argv=None):
    from klbt.runlog import log_run, require_clean_tree
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuts", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    require_clean_tree()
    cfg = load_config()
    path = data_dir(cfg) / "derived" / "nq_cont_1m.parquet"
    cont = pd.read_parquet(path)
    nyse = nyse_schedule("2012-06-01", "2024-12-31")
    start, end = "2015-01-02", "2024-12-31 17:59"
    full = signal_state(cont, cfg, nyse, None, ACTIVE_VERSIONS)
    cuts = special_cuts(start, end) + random_cuts(cont, args.cuts, cfg["report"]["seed"], start, end) \
        + event_cuts(full, args.cuts // 2, cfg["report"]["seed"] + 1, ACTIVE_VERSIONS)
    cuts = [c for c in cuts if c >= pd.Timestamp(start, tz=ET)]
    failures = {}
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(path, cfg)) as ex:
        for cut, st in ex.map(_check, cuts):
            p = compare(full, st, cut, ACTIVE_VERSIONS)
            if p:
                failures[str(cut)] = p
            print(("FAIL " if p else "ok   ") + str(cut.tz_convert(ET)), flush=True)
    result = dict(test="lookahead", cuts=len(cuts), failures=len(failures), passed=not failures)
    out = ROOT / "reports" / "lookahead_real_data.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(result, cut_times=[str(c) for c in cuts], failure_detail=failures), indent=2))
    log_run("lookahead-test-" + "+".join(ACTIVE_VERSIONS), f"{start}..{end}", result)
    print("PASS" if not failures else f"FAIL: {len(failures)} cuts differ (see {out})")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
