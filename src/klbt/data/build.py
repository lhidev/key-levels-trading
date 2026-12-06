"""Build the NQ data set: DBN -> Parquet, roll, forward adjustment, 1H and daily bars,
plus the data-quality report. Logs the run to runs.csv.

    python -m klbt.data.build
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from klbt.config import ROOT, load_config, data_dir
from klbt.data import bars as B
from klbt.data import quality as Q
from klbt.data.calendar import ET, nyse_schedule, cme_schedule
from klbt.data.futures import build_continuous, dbn_to_frames, write_parquet
from klbt.data.providers import assert_before_cutoff
from klbt.runlog import log_run, require_clean_tree

REPORT_DIR = ROOT / "reports" / "data_quality"


def md_table(df: pd.DataFrame, max_rows: int = 60) -> str:
    if df is None or len(df) == 0:
        return "_none_\n"
    d = df.head(max_rows).astype(str)
    lines = ["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(r) + " |" for r in d.values.tolist()]
    more = f"\n_... {len(df) - max_rows} more rows in the CSV_\n" if len(df) > max_rows else ""
    return "\n".join(lines) + "\n" + more


def find_file(job_dir: Path, schema: str) -> Path:
    files = sorted(job_dir.glob(f"*{schema}*.dbn.zst"))
    if len(files) != 1:
        raise FileNotFoundError(f"expected one {schema} DBN file in {job_dir}, found {files}")
    return files[0]


def main() -> None:
    require_clean_tree()
    cfg = load_config()
    ddir = data_dir(cfg)
    jobs = cfg["data"]["futures"]["purchase"]["job_ids"]
    raw = ddir / "raw" / "databento"
    ohlcv_path = find_file(raw / jobs["ohlcv-1m"], "ohlcv-1m")
    def_path = find_file(raw / jobs["definition"], "definition")

    print("decoding DBN ...", flush=True)
    bars_all, defs = dbn_to_frames(ohlcv_path, def_path)
    assert_before_cutoff(bars_all)
    write_parquet(bars_all, ddir / "parquet" / "nq_ohlcv_1m_all.parquet")
    write_parquet(defs, ddir / "parquet" / "nq_definitions.parquet")

    wu, va = cfg["periods"]["warmup"], cfg["periods"]["validation"]
    start, end = str(wu["start"]), str(va["end"])
    nyse = nyse_schedule("2012-06-01", end)
    cme = cme_schedule("2012-12-30", end)
    trade_dates = nyse.index[(nyse.index >= pd.Timestamp(start)) & (nyse.index <= pd.Timestamp(end))]

    print("roll + adjustment ...", flush=True)
    win = cfg["data"]["futures"]["roll"]["gap_window_minutes"]
    cont, fronts, rolls, out = build_continuous(bars_all, trade_dates, win)
    hourly, daily = B.hourly(cont), B.daily(cont)
    bad_fold = hourly[hourly["fold_into_completed_bar"]]
    if len(bad_fold):
        bad_fold.to_csv(REPORT_DIR / "fold_into_completed_bar.csv", index=False)
        raise RuntimeError(f"{len(bad_fold)} 1H bars would receive 17:xx minutes after completing; "
                           "see reports/data_quality/fold_into_completed_bar.csv")
    for name, df in [("nq_cont_1m", cont), ("nq_1h", hourly), ("nq_daily", daily)]:
        write_parquet(df, ddir / "derived" / f"{name}.parquet")

    print("quality checks ...", flush=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    dup = Q.duplicates(bars_all)
    bad = Q.bad_prices(out)
    spk = Q.spikes(cont)
    miss = Q.missing_sessions(cont, nyse, start, end)
    outside = Q.outside_sessions(cont, cme)
    rth = Q.rth_missing_minutes(cont, nyse, start, end)
    empty = Q.empty_open_hours(hourly, cme[(cme.index >= pd.Timestamp(start))])
    gaps = Q.long_gaps(cont, cme)
    early = Q.early_close_check(daily, nyse, cme)
    folds = Q.holiday_folds(cont, cme[(cme.index >= pd.Timestamp(start))], nyse)

    expiry = out.groupby("symbol")["expiration"].max()
    roll_df = pd.DataFrame([dict(
        first_trade_date=r.trade_date.date(), old=r.old, new=r.new,
        old_vol_prev_session=r.old_vol_prev, new_vol_prev_session=r.new_vol_prev,
        gap_minute_et=r.gap_time_utc.tz_convert(ET).strftime("%Y-%m-%d %H:%M"),
        old_close=r.old_close, new_close=r.new_close, gap=r.gap, cumulative_offset=r.offset_new,
        old_expiry=expiry[r.old].tz_convert(ET).strftime("%Y-%m-%d"),
        sessions_before_expiry=int(((trade_dates >= r.trade_date) &
                                    (trade_dates <= expiry[r.old].tz_convert(ET).tz_localize(None).normalize())).sum()),
        forced_by_expiry=r.forced_by_expiry) for r in rolls])

    # save details
    for name, df in [("rolls", roll_df), ("rth_missing_minutes", rth), ("empty_open_hours", empty),
                     ("long_gaps", gaps), ("early_close_check", early), ("holiday_folds", folds),
                     ("outside_sessions", outside[["ts", "symbol", "maintenance_window", "weekend", "not_in_calendar"]]),
                     ("spikes_flagged", spk["flagged"][["ts", "trade_date", "symbol", "open", "high", "low", "close", "ret", "range_pct"]]),
                     ("bad_prices_examples", bad["examples"]), ("duplicate_examples", dup["examples"])]:
        df.to_csv(REPORT_DIR / f"{name}.csv", index=False)

    n_out = outrights_summary(out)
    summary = dict(
        raw_rows_all_instruments=len(bars_all), outright_rows=len(out), continuous_rows=len(cont),
        hourly_bars=len(hourly), daily_bars=len(daily), trade_dates_expected=len(trade_dates),
        missing_sessions=len(miss), rolls=len(rolls), forced_rolls=int(sum(r.forced_by_expiry for r in rolls)),
        key_duplicates=dup["key_duplicates"], exact_duplicates=dup["exact_duplicates"],
        bad_price_counts=bad["counts"], spikes_flagged=spk["n_flagged"],
        bars_outside_sessions=len(outside), rth_days_with_missing_minutes=len(rth),
        rth_missing_minutes_total=int(rth["missing"].sum()) if len(rth) else 0,
        empty_open_hours=len(empty), long_gaps=len(gaps),
        early_close_rows=len(early),
        early_close_data_mismatches=int((early["data_vs_expected"] == "MISMATCH").sum()) if len(early) else 0,
        hourly_bars_with_folded_17h=int((hourly["folded_17h_minutes"] > 0).sum()),
        folded_17h_minutes=int(hourly["folded_17h_minutes"].sum()),
        first_bar=str(cont["ts"].min()), last_bar=str(cont["ts"].max()),
    )
    (REPORT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_report(summary, roll_df, miss, rth, empty, gaps, early, folds, outside, spk, bad, dup, n_out)
    row = log_run("data-nq", f"{start}..{end}", summary)
    print("logged run", row["time_utc"], row["git_commit"][:8])


def outrights_summary(out: pd.DataFrame) -> pd.DataFrame:
    g = out.groupby("symbol").agg(first_bar=("ts", "min"), last_bar=("ts", "max"), bars=("ts", "size"),
                                  volume=("volume", "sum"), expiration=("expiration", "max"))
    return g.sort_values("expiration").reset_index()


def write_report(s, roll_df, miss, rth, empty, gaps, early, folds, outside, spk, bad, dup, n_out) -> None:
    miss_df = pd.DataFrame({"date": [d.date() for d in miss]})
    worst = spk["worst"][["ts", "symbol", "close", "ret", "range_pct"]].copy()
    worst["ts"] = worst["ts"].dt.tz_convert(ET).dt.strftime("%Y-%m-%d %H:%M ET")
    worst["ret"] = (worst["ret"] * 100).round(2).astype(str) + "%"
    worst["range_pct"] = (worst["range_pct"] * 100).round(2).astype(str) + "%"
    o = outside.copy()
    o["ts_et"] = o["ts"].dt.tz_convert(ET).dt.strftime("%Y-%m-%d %H:%M")
    gaps_disp = gaps.copy()
    for c in ["gap_start_et", "gap_end_et"]:
        if len(gaps_disp):
            gaps_disp[c] = gaps_disp[c].dt.strftime("%Y-%m-%d %H:%M")
    empty_disp = empty.copy()
    if len(empty_disp):
        empty_disp["hour_start_et"] = empty_disp["hour_start_et"].dt.strftime("%Y-%m-%d %H:%M")
    txt = f"""# NQ data-quality report

Generated by `python -m klbt.data.build` (see runs.csv for the commit and config hash).
Source: Databento GLBX.MDP3 ohlcv-1m + definition, NQ.FUT parent, batch jobs in PLAN.md section 7.
**Nothing below was filled in, dropped or corrected.** Rows are flagged for review only.
Trade dates end at 18:00 ET (D1). Roll/adjustment per Q1/Q2 (approved).

## Summary
```
{json.dumps(s, indent=2, default=str)}
```

## Missing sessions (NYSE trading days with no front-contract bars)
{md_table(miss_df)}
## Rolls (volume rule, forward additive adjustment)
{md_table(roll_df, 80)}
## Regular-hours minutes missing (09:30 to the NYSE close, front contract)
{md_table(rth)}
## Clock hours inside a calendar session with zero bars
{md_table(empty_disp)}
## Gaps covering 30+ minutes of calendar-open time
{md_table(gaps_disp)}
## Early closes and calendar mismatches
`expected_cme` = 17:15 ET until 2015-09-18, 17:00 ET after, 13:15 ET on NYSE early-close days. `calendar_lib` = pandas_market_calendars CME_Equity.
{md_table(early, 80)}
## CME holiday sessions folded into the next trade date (Q3)
{md_table(folds, 80)}
## Bars outside sessions
{md_table(o[["ts_et", "symbol", "maintenance_window", "weekend", "not_in_calendar"]])}
## Duplicates
Rows (all instruments incl. spreads): {dup['rows']:,}; duplicate (instrument_id, ts): {dup['key_duplicates']}; exact duplicate rows: {dup['exact_duplicates']}

## Bad prices (outright contracts)
{json.dumps(bad['counts'])}

{md_table(bad['examples'])}
## Largest 1-minute moves on the front contract (flagged at > {spk['threshold']*100:.1f}%, not removed)
Flagged bars: {spk['n_flagged']}

{md_table(worst)}
## Outright contracts in the files
{md_table(n_out, 80)}
"""
    (REPORT_DIR.parent / "data_quality.md").write_text(txt)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:                      # failed runs are logged too
        log_run("data-nq", "failed", {"status": "failed", "error": repr(exc)[:500]})
        raise
