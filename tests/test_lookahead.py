"""Lookahead test on synthetic data: the full pipeline (1-min -> bars -> levels -> setups -> window
-> engine) run on data cut at random timestamps must reproduce every decision up to the cut.
The same harness runs on real data via `python -m klbt.lookahead`."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from klbt.config import load_config
from klbt.data.calendar import ET, assign_trade_date, nyse_schedule
from klbt.execution import Engine, trades_frame
from klbt.filter import FilterResult
from klbt.lookahead import compare, event_cuts, random_cuts, signal_state

NYSE = nyse_schedule("2013-01-01", "2024-12-31")


def synthetic_cont(n_days=90, seed=7):
    """Mean-reverting random walk on Globex hours (18:00 ET prior day to 17:00 ET), tick-rounded,
    with one roll (offset change) halfway and some missing minutes."""
    rng = np.random.default_rng(seed)
    days = NYSE.index[NYSE.index >= "2019-01-02"][:n_days]
    ts = []
    for d in days:
        prev = NYSE.index[NYSE.index.get_loc(d) - 1]
        start = pd.Timestamp(prev, tz=ET) + pd.Timedelta(hours=18)
        end = pd.Timestamp(d, tz=ET) + pd.Timedelta(hours=17)
        r = pd.date_range(start, end, freq="min", inclusive="left").tz_convert("UTC")
        keep = rng.random(len(r)) > 0.03
        ts.append(r[keep])
    ts = ts[0].append(ts[1:])
    n = len(ts)
    x = np.empty(n); x[0] = 0.0
    shocks = rng.normal(0, 2.0, n)
    for i in range(1, n):
        x[i] = x[i - 1] * 0.9995 + shocks[i]
    level = 10000 + 60 * np.sin(np.arange(n) / 9000.0) + x
    close = np.round(level * 4) / 4
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + np.round(rng.exponential(0.75, n) * 4) / 4
    low = np.minimum(open_, close) - np.round(rng.exponential(0.75, n) * 4) / 4
    df = pd.DataFrame(dict(ts=ts, open=open_, high=high, low=low, close=close, volume=1))
    df["trade_date"] = assign_trade_date(df["ts"], NYSE.index)
    roll_day = days[n_days // 2]
    df["offset"] = np.where(df["trade_date"] >= roll_day, -25.0, 0.0)
    df["symbol"] = np.where(df["trade_date"] >= roll_day, "NQM2019", "NQH2019")
    for c in ["open", "high", "low", "close"]:            # raw differs from adjusted after the roll
        df[c + "_adj"] = df[c]
        df[c] = df[c] - df["offset"]
    return df


@pytest.fixture(scope="module")
def setup():
    cfg = copy.deepcopy(load_config())
    cfg["levels"]["pivot_lookback_sessions"] = 60           # synthetic history is short
    cont = synthetic_cont()
    full = signal_state(cont, cfg, NYSE, None)
    return cfg, cont, full


def test_synthetic_data_produces_setups(setup):
    cfg, cont, full = setup
    for v in ("A", "B"):
        assert len(full[f"conf_{v}"]) >= 5, f"synthetic data too quiet for version {v}"
        assert sum(1 for td, z in full["zones"].items() if z) >= 20


def test_signals_identical_at_random_cuts(setup):
    cfg, cont, full = setup
    lo, hi = cont["ts"].min().tz_convert(ET), cont["ts"].max().tz_convert(ET)
    cuts = random_cuts(cont, 40, 11, str(lo.tz_localize(None) + pd.Timedelta(days=20)), str(hi.tz_localize(None)))
    # plus boundary cases: an hour end, the 18:00 trade-date boundary, inside the 16:00 final bar
    days = sorted(cont["trade_date"].unique())
    d = pd.Timestamp(days[40])
    cuts += [pd.Timestamp(d, tz=ET) + pd.Timedelta(hours=h) for h in (11, 16.5, 17.5, 18)]
    cuts = [c.tz_convert("UTC") for c in cuts] + event_cuts(full, 30, 5)
    for cut in cuts:
        st = signal_state(cont, cfg, NYSE, cut)
        assert compare(full, st, cut) == [], f"lookahead mismatch at {cut}"


class Always:
    def evaluate(self, t):
        return FilterResult("long" if t.hour % 2 else "short", 0.0, 0.0)


def test_engine_entries_identical_at_random_cuts(setup):
    cfg, cont, full = setup
    conf = pd.concat([full["conf_A"], full["conf_B"]]).sort_values("conf_end")
    conf = conf[conf["in_window"]] if len(conf) else conf
    eng = Engine(cont, cfg, NYSE, Always())
    base = trades_frame(eng.run(conf)[0])
    assert len(base) >= 1
    rng = np.random.default_rng(3)
    for k in rng.choice(len(base), size=min(10, len(base)), replace=False):
        t = base.iloc[k]
        for cut in (t["entry_time"] + pd.Timedelta(minutes=1), t["entry_time"] + pd.Timedelta(minutes=37)):
            m = cont[cont["ts"] + pd.Timedelta(minutes=1) <= cut]
            st = signal_state(m, cfg, NYSE, cut)
            cc = pd.concat([st["conf_A"], st["conf_B"]]).sort_values("conf_end")
            cc = cc[cc["in_window"]]
            got = trades_frame(Engine(m, cfg, NYSE, Always()).run(cc)[0])
            exp = base[base["entry_time"] + pd.Timedelta(minutes=1) <= cut]
            cols = ["conf_end", "entry_time", "entry_fill", "stop", "target", "direction"]
            assert got[cols].reset_index(drop=True).equals(exp[cols].reset_index(drop=True))
            done = exp["exit_time"].notna() & (exp["exit_time"] + pd.Timedelta(minutes=1) <= cut)
            g = got.set_index("entry_time"); e = exp[done].set_index("entry_time")
            assert g.loc[e.index, "exit_fill"].equals(e["exit_fill"])


def test_harness_detects_injected_lookahead(setup, monkeypatch):
    """Mutation check: the harness must flag (1) pivots used before their right-side bars close and
    (2) a 1H ATR taken from the next bar."""
    import klbt.levels as L
    import klbt.signals as S
    cfg, cont, full_clean = setup
    cuts = event_cuts(full_clean, 25, 5)

    orig_q = L.qualified_pivots

    def leaky_pivots(daily, lv):
        piv, atr = orig_q(daily, lv)
        for q in piv:
            q.usable_from = q.idx
        return piv, atr

    orig_p = S.prepare_hourly

    def leaky_atr(h, hp, k):
        o, hi, lo, cl, atr, sl, sh = orig_p(h, hp, k)
        return o, hi, lo, cl, np.r_[atr[1:], atr[-1]], sl, sh

    for target, name, fn in [(L, "qualified_pivots", leaky_pivots), (S, "prepare_hourly", leaky_atr)]:
        monkeypatch.setattr(target, name, fn)
        import klbt.lookahead as LA
        monkeypatch.setattr(LA, "zone_table", L.zone_table)
        full = signal_state(cont, cfg, NYSE, None)
        flagged = sum(1 for c in cuts if compare(full, signal_state(cont, cfg, NYSE, c), c))
        assert flagged > 0, f"harness missed injected bug in {name}"
        monkeypatch.undo()
