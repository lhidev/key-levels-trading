"""Stage 2b: count confirmed setups in the entry window, 2015-2024, before the VIX/Mag 7 filter,
the position limit and the daily loss limit. No P&L, win rate or any outcome is computed.

    python -m klbt.setup_count
"""
from __future__ import annotations

import json

import pandas as pd

from klbt.config import ROOT, load_config, data_dir
from klbt.data.bars import point_in_time
from klbt.data.calendar import ET, assign_trade_date, nyse_schedule
from klbt.levels import zone_table
from klbt.runlog import log_run, require_clean_tree
from klbt.signals import entry_window, run_version
from klbt.strategy import excluded_dates

OUT = ROOT / "reports" / "setup_count"
DIR = {1: "long", -1: "short"}


def trade_date_of(end_utc: pd.Series, tds: pd.DatetimeIndex) -> pd.Series:
    """Trade date of the bar that ended at `end` (bar ends at 18:00 belong to the closing date)."""
    return pd.Series(assign_trade_date(pd.DatetimeIndex(end_utc) - pd.Timedelta(minutes=1), tds), index=end_utc.index)


def md(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return "_none_\n"
    d = df.reset_index() if df.index.name or isinstance(df.index, pd.MultiIndex) else df
    d = d.astype(str)
    return "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)] +
                     ["| " + " | ".join(r) + " |" for r in d.values.tolist()]) + "\n"


def main() -> None:
    require_clean_tree()
    cfg = load_config()
    g = cfg["setup_count_gate"]
    p0, p1 = pd.Timestamp(g["period"]["start"]), pd.Timestamp(g["period"]["end"])
    v0 = pd.Timestamp(g["validation_period"]["start"])
    cont = pd.read_parquet(data_dir(cfg) / "derived" / "nq_cont_1m.parquet")
    nyse = nyse_schedule("2012-06-01", "2024-12-31")
    tds = nyse.index
    _, h, d = point_in_time(cont, None)
    zones = zone_table(d, cfg["levels"])

    # zone statistics over trade dates in the period (zones used on D come from daily index t-1)
    d_dates = list(d["trade_date"])
    zrows = []
    for t in range(len(d) - 1):
        use_day = d_dates[t + 1]
        if p0 <= use_day <= p1:
            for z in zones[t]:
                zrows.append(dict(trade_date=use_day, bottom=z.bottom, top=z.top))
    zdf = pd.DataFrame(zrows)
    days_in_period = sum(1 for x in d_dates if p0 <= x <= p1)
    zone_stats = dict(trade_dates=days_in_period, zone_days=len(zdf),
                      mean_zones_per_trade_date=round(len(zdf) / max(days_in_period, 1), 2),
                      distinct_zones=int(zdf[["bottom", "top"]].drop_duplicates().shape[0]) if len(zdf) else 0)

    OUT.mkdir(parents=True, exist_ok=True)
    summary, sections = {}, []
    for v in ("A", "B"):
        log: list = []
        setups, _ = run_version(v, h, d, zones, cfg, excluded_dates(cfg), log)
        conf = entry_window(setups, cfg, nyse)
        conf["trade_date"] = trade_date_of(conf["conf_end"], tds)
        conf = conf[(conf["trade_date"] >= p0) & (conf["trade_date"] <= p1)].copy()
        conf["year"] = conf["trade_date"].dt.year
        conf["dir"] = conf["direction"].map(DIR)
        inw = conf[conf["in_window"]]
        distinct = inw.drop_duplicates(["conf_end", "direction"])
        raw_tab = inw.groupby(["year", "dir"]).size().unstack(fill_value=0)
        dis_tab = distinct.groupby(["year", "dir"]).size().unstack(fill_value=0)
        for tab in (raw_tab, dis_tab):
            for c in ("long", "short"):
                if c not in tab:
                    tab[c] = 0
            tab["total"] = tab["long"] + tab["short"]
        n_total = len(distinct)
        n_val = int((distinct["trade_date"] >= v0).sum())
        gate = "PASS" if (n_total >= g["min_total"] and n_val >= g["min_validation"]) else "FAIL"

        # funnel restricted to the period
        lg = pd.DataFrame(log, columns=["end", "kind", "direction"])
        lg["trade_date"] = trade_date_of(lg["end"], tds) if len(lg) else pd.Series(dtype="datetime64[ns]")
        lg = lg[(lg["trade_date"] >= p0) & (lg["trade_date"] <= p1)]
        srow = []
        for s in setups:
            srow.append(dict(direction=s.direction, trigger_end=s.trigger_end, status=s.status, reason=s.reason,
                             end=s.events[-1][0] if s.events and s.events[-1][0] is not None else None,
                             swept=s.sweep_i is not None))
        sdf = pd.DataFrame(srow)
        sdf["start_td"] = trade_date_of(sdf["trigger_end"], tds)
        sdf = sdf[(sdf["start_td"] >= p0) & (sdf["start_td"] <= p1)]
        funnel = {}
        for dname, dv in (("long", 1), ("short", -1)):
            L = lg[lg["direction"] == dv]
            S = sdf[sdf["direction"] == dv]
            C = conf[conf["direction"] == dv]
            f = {("sweeps (triggers)" if v == "A" else "breaks (triggers)"): int((L["kind"] == "trigger").sum()),
                 "blocked: overlapping live setup": int((L["kind"] == "blocked_overlapping_live_setup").sum())}
            if v == "A":
                f["no confirmed swing reference"] = int((L["kind"] == "no_swing_reference").sum())
            f["setups started"] = len(S)
            if v == "B":
                f["retest sweeps"] = int(S["swept"].sum())
            for (st, rs), n in S.groupby(["status", "reason"]).size().items():
                if st != "confirmed":
                    f[f"{st}: {rs}"] = int(n)
            f["confirmed (all times)"] = int((S["status"] == "confirmed").sum())
            for rs, n in C[~C["in_window"]].groupby("window_reason").size().items():
                f[f"confirmed outside entry window: {rs}"] = int(n)
            f["confirmed in entry window (raw)"] = int(C["in_window"].sum())
            f["confirmed in entry window (distinct bars)"] = int(len(distinct[distinct["direction"] == dv]))
            funnel[dname] = f
        fdf = pd.DataFrame(funnel).fillna(0).astype(int)
        fdf["total"] = fdf.sum(axis=1)

        inw.to_csv(OUT / f"confirmed_in_window_{v}.csv", index=False)
        summary[v] = dict(gate=gate, distinct_total=n_total, distinct_validation=n_val, raw_total=len(inw),
                          distinct_by_year=dis_tab["total"].to_dict(), funnel=fdf["total"].to_dict())
        sections.append(f"""## Version {v}: gate **{gate}**
Distinct confirmation bars 2015-2024: **{n_total}** (need >= {g['min_total']}); 2022-2024: **{n_val}** (need >= {g['min_validation']}).

### Distinct confirmation bars (used for the gate), by year and direction
{md(dis_tab)}
### Raw confirmed setups, by year and direction
{md(raw_tab)}
### Funnel 2015-2024 (setups counted by the trade date they started; confirmations by the trade date of the confirmation)
{md(fdf.rename_axis('stage'))}
""")
        log_run(f"setup-count-{v}", f"{p0.date()}..{p1.date()}",
                dict(gate=gate, distinct_total=n_total, distinct_validation=n_val, raw_total=len(inw),
                     distinct_by_year={int(k): int(x) for k, x in dis_tab["total"].items()}))

    report = f"""# Stage 2b: confirmed setup count (no outcomes)

Counts confirmed setups whose confirmation bar closes in the entry window (10:00-15:00 ET, NYSE
trading days, before the flat time), trade dates 2015-01-01 to 2024-12-31, with the D3 date
exclusions applied. **Not applied:** the VIX/Mag 7 filter, the one-position limit and the daily
loss limit. No P&L, win rate or other outcome was computed.
Gate (fixed in config.yaml): FAIL if fewer than {g['min_total']} distinct confirmation bars across
2015-2024 or fewer than {g['min_validation']} in 2022-2024. Setups of the same version and direction
confirming on one bar count once.

Zones on trade dates in 2015-2024: {json.dumps(zone_stats)}

{''.join(sections)}"""
    (ROOT / "reports" / "setup_count.md").write_text(report)
    (OUT / "summary.json").write_text(json.dumps(dict(zones=zone_stats, versions=summary), indent=2, default=str))
    print("written reports/setup_count.md")


if __name__ == "__main__":
    main()
