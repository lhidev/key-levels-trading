"""Hand-built cases for indicators, levels, both versions, the entry window, the filter and the
execution engine. Synthetic data only (the VIX/Mag 7 filter is tested with synthetic fixtures)."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from klbt.config import load_config
from klbt.data.calendar import ET, assign_trade_date, nyse_schedule
from klbt.execution import Engine, select_same_bar, trades_frame
from klbt.filter import FilterDataError, FilterResult, MarketFilter
from klbt.indicators import pivot_flags, wilder_atr
from klbt.levels import Pivot, Zone, build_zones, qualified_pivots, zone_table
from klbt.signals import LONG, SHORT, Setup, entry_window, run_version

NYSE = nyse_schedule("2013-01-01", "2024-12-31")
BASE = load_config()


def et(s):
    return pd.Timestamp(s, tz=ET).tz_convert("UTC")


def cfg(**over):
    c = copy.deepcopy(BASE)
    c["hourly"]["atr_period"] = 1                 # ATR = true range of the bar: easy to hand-check
    for k, v in over.items():
        sec, key = k.split("__")
        c[sec][key] = v
    return c


# ============================================================== indicators
def test_wilder_atr():
    h = np.array([10, 11, 12, 13, 14.0]); l = h - 2; c = h - 1
    a = wilder_atr(h, l, c, 3)
    tr = [2, 2, 2, 2, 2]  # each bar: max(2, |h - prev c| = 2, |l - prev c| = 0)
    assert np.isnan(a[:2]).all() and a[2] == 2 and a[4] == 2
    h2 = np.array([10, 10, 10, 20.0]); l2 = np.array([9, 9, 9, 10.0]); c2 = np.array([9.5, 9.5, 9.5, 19.0])
    a2 = wilder_atr(h2, l2, c2, 2)
    assert a2[1] == 1.0 and a2[2] == 1.0 and a2[3] == (1.0 * 1 + 10.5) / 2


def test_pivot_ties_first_of_equal_highs_counts():
    hi = np.array([1, 2, 5, 5, 3, 2, 1.0]); lo = -hi
    ph, pl = pivot_flags(hi, lo, 2)
    assert ph[2] and not ph[3]                     # first of tied highs counts, second does not
    assert pl[2] and not pl[3]                     # mirrored for lows (lo = -hi)
    hi2 = np.array([1, 5, 5, 5, 1, 0, 0.0])
    ph2, _ = pivot_flags(hi2, -hi2, 2)
    assert not ph2[1] and not ph2[2] and not ph2[3]   # j=1 lacks 2 left bars; j=2,3 fail strict left


# ============================================================== levels
def daily_frame(highs, lows, closes, start="2019-01-02"):
    tds = NYSE.index[NYSE.index >= start][:len(highs)]
    return pd.DataFrame(dict(trade_date=tds, high_adj=highs, low_adj=lows, close_adj=closes))


def lv(**over):
    l = copy.deepcopy(BASE["levels"]); l.update(over); return l


def test_qualification_timing():
    n = 30
    h = np.full(n, 10.0); l = np.full(n, 9.0); c = np.full(n, 9.5)
    h[20] = 13.0                                  # pivot high at 20 (ATR ~1)
    for p_move, usable in [(24, 24), (22, 23), (26, None)]:
        ll = l.copy(); ll[p_move] = 8.0           # first bar reaching high - 1 ATR
        ll[21:p_move] = 12.5 if p_move > 21 else ll[21:p_move]
        hh = h.copy(); hh[21:p_move] = 12.9
        piv, atr = qualified_pivots(daily_frame(hh, ll, c), lv(daily_atr_period=3))
        ph = [q for q in piv if q.kind == "H" and q.idx == 20]
        if usable is None:
            assert not ph
        else:
            assert ph and ph[0].usable_from == usable


def test_zone_most_pivots_first_and_min_width():
    piv = [Pivot(1, 100.0, "H", 4), Pivot(2, 100.5, "L", 5), Pivot(3, 101.0, "H", 6),
           Pivot(4, 110.0, "H", 7), Pivot(5, 110.25, "L", 8)]
    z = build_zones(piv, 10.0, 9, lv())
    assert [(q.bottom, q.top, q.n_pivots) for q in z] == [(100.0, 101.0, 3), (109.75, 110.5, 2)]


def test_zone_tie_narrowest_then_most_recent():
    piv = [Pivot(1, 100.0, "H", 4), Pivot(2, 101.0, "H", 5), Pivot(3, 101.5, "L", 6)]
    z = build_zones(piv, 4.0, 9, lv())            # max span 1.0: (101,101.5) beats (100,101)
    assert [(q.bottom, q.top) for q in z] == [(101.0, 101.5)]
    piv = [Pivot(40, 100.0, "H", 44), Pivot(10, 100.5, "H", 14), Pivot(50, 101.0, "L", 54)]
    z = build_zones(piv, 2.0, 60, lv())           # equal spans 0.5: window holding pivot 50 wins
    assert [(q.bottom, q.top) for q in z] == [(100.5, 101.0)]


def test_zone_overlap_and_touching_are_discarded():
    l2 = lv(zone_max_span_atr=0.1, zone_min_width_atr=0.5)    # artificial: forces widening overlaps
    piv = [Pivot(1, 100.0, "H", 4), Pivot(2, 100.0, "H", 5), Pivot(3, 100.75, "L", 6), Pivot(4, 100.75, "L", 7)]
    z = build_zones(piv, 2.0, 9, l2)              # [99.5,100.5] and [100.25,101.25] overlap
    assert len(z) == 1
    piv = [Pivot(1, 100.0, "H", 4), Pivot(2, 100.0, "H", 5), Pivot(3, 101.0, "L", 6), Pivot(4, 101.0, "L", 7)]
    z = build_zones(piv, 2.0, 9, l2)              # [99.5,100.5] and [100.5,101.5] touch
    assert len(z) == 1


def test_lookback_edge_and_pivot_usable_only_after_right_bars():
    """Equal pivot highs at 10 and 20 (usable at 13 and 23). With L=14 both are inside the
    window at t=23 (10 >= 23-13) but pivot 10 drops out at t=24; with L=13 it is already out."""
    n = 40
    h = np.full(n, 10.0); l = np.full(n, 9.0); c = np.full(n, 9.5)
    for p in (10, 20):
        h[p] = 20.0
    d = daily_frame(h, l, c)
    t14 = zone_table(d, lv(pivot_lookback_sessions=14, daily_atr_period=3))
    assert t14[22] == [] and len(t14[23]) == 1 and t14[24] == []
    z = t14[23][0]
    assert z.bottom < 20.0 < z.top and z.n_pivots == 2          # zero span widened around 20
    t13 = zone_table(d, lv(pivot_lookback_sessions=13, daily_atr_period=3))
    assert t13[23] == []


# ============================================================== signal harness
def hourly_frame(bars, start="2019-03-05 02:00", tds=None):
    t0 = pd.Timestamp(start, tz=ET)
    rows = []
    for k, (o, h, l, c) in enumerate(bars):
        hs = (t0 + pd.Timedelta(hours=k)).tz_convert("UTC")
        rows.append(dict(hour_start=hs, end=hs + pd.Timedelta(hours=1), open_adj=o, high_adj=h, low_adj=l, close_adj=c))
    df = pd.DataFrame(rows)
    df["trade_date"] = tds if tds is not None else assign_trade_date(df["hour_start"], NYSE.index)
    return df


def daily_stub(dates):
    return pd.DataFrame(dict(trade_date=pd.DatetimeIndex(dates)))


def run(version, bars, zones, c=None, excluded=frozenset(), dates=("2019-03-04",), tds=None):
    h = hourly_frame(bars, tds=tds)
    return run_version(version, h, daily_stub(dates), zones, c or cfg(), set(excluded))


Z = Zone(100.0, 102.0, 2, 0)
PRE = [(99, 100, 98, 99), (99, 100, 97, 99), (99, 100, 95, 99), (99, 100, 96, 99), (99, 101, 97, 100)]  # swing low 95 @2


def test_a_short_sweep_confirm_and_stop():
    bars = PRE + [(100, 103, 99, 101), (101, 101.5, 97, 98), (98, 99, 94, 94.5)]
    setups, f = run("A", bars, {0: [Z]})
    s = [x for x in setups if x.status == "confirmed"]
    assert len(s) == 1 and s[0].direction == SHORT and s[0].sweep_i == 5 and s[0].end_i == 7
    assert s[0].swing_level == 95 and s[0].stop == 103.5          # 103 + 0.1 x TR(5) = 103.5


def test_a_requires_previous_close_below_top_and_one_tick_beyond():
    bars = PRE[:-1] + [(99, 101, 97, 102.0), (102, 103, 99, 101)]   # previous close == top
    setups, f = run("A", bars, {0: [Z]})
    assert f["triggers_short"] == 0
    bars = PRE + [(100, 102.0, 99, 101)]                              # high only touches the top
    _, f = run("A", bars, {0: [Z]})
    assert f["triggers_short"] == 0


def test_a_expires_after_six_bars_and_cancels_on_close_above_sweep_high():
    bars = PRE + [(100, 103, 99, 101)] + [(99, 100, 96, 97)] * 6 + [(97, 97, 90, 91)]
    setups, f = run("A", bars, {0: [Z]})
    assert f["expired:no_confirmation"] == 1 and f["confirmed"] == 0
    bars = PRE + [(100, 103, 99, 101), (101, 104, 100, 103.5), (98, 99, 90, 91)]
    setups, f = run("A", bars, {0: [Z]})
    assert f["cancelled:close_beyond_sweep_extreme"] == 1 and f["confirmed"] == 0


def test_a_uses_swing_confirmed_at_the_sweep_only():
    bars = [(99, 100, 98, 99), (99, 100, 97, 99), (99, 100, 90, 99), (99, 100, 96, 99), (99, 101, 97, 100),
            (99, 100, 93, 99),                       # candidate swing low 93 at 5 (needs bars 6, 7)
            (100, 103, 99, 101),                     # sweep at 6: latest confirmed swing is 90 (@2)
            (100, 100, 93.5, 94),                    # confirms swing 93 only now (after the sweep)
            (94, 94, 91.5, 92)] + [(92, 93, 91, 92)] * 4
    setups, f = run("A", bars, {0: [Z]})
    s = [x for x in setups if x.zone == Z and x.direction == SHORT][0]
    assert s.swing_level == 90 and s.status == "expired"


def test_a_no_swing_reference_means_no_setup():
    bars = [(99, 100, 98, 99), (100, 103, 99, 101), (98, 99, 90, 91)]
    _, f = run("A", bars, {0: [Z]})
    assert f["no_swing_reference"] == 1 and f["setups_started"] == 0


def test_a_long_mirror():
    zl = Zone(100.0, 102.0, 2, 0)
    up = [(103, 104, 102.5, 103), (103, 105, 102.5, 103), (103, 107, 102.5, 103), (103, 106, 102.5, 103),
          (103, 105, 102.5, 102.5)]                  # swing high 107 @2
    bars = up + [(102.5, 103, 99, 101), (101, 105, 100.5, 104), (104, 108, 103, 107.5)]
    setups, f = run("A", bars, {0: [zl]})
    s = [x for x in setups if x.status == "confirmed"][0]
    assert s.direction == LONG and s.swing_level == 107
    assert s.stop == 98.5                            # 99 - 0.1 x TR(7)=5 -> 98.5


B_BARS = [(99, 100, 98, 99), (99, 101, 98.5, 101), (101, 105, 101, 104.5), (104.5, 106, 104, 105.5),
          (105.5, 105.6, 101.5, 103), (103, 105, 102.5, 104), (104, 107, 103.5, 106.5)]


def test_b_long_break_sweep_confirm_stop():
    setups, f = run("B", B_BARS, {0: [Z]})
    s = [x for x in setups if x.status == "confirmed"][0]
    assert s.direction == LONG and s.trigger_i == 2 and s.sweep_i == 4 and s.extreme == 106 and s.end_i == 6
    assert s.stop == 101.0                           # 101.5 - 0.1 x 3.5 = 101.15 -> floor tick 101.0


def test_b_break_needs_quarter_atr_and_prev_close_at_or_below_top():
    bars = [(99, 100, 98, 99), (99, 101, 98.5, 101), (101, 103, 101, 102.4)]   # 102.4 < 102 + 0.25 x 2
    _, f = run("B", bars, {0: [Z]})
    assert f["triggers_long"] == 0
    bars = [(99, 100, 98, 99), (99, 103, 98.5, 102.25), (102.25, 106, 102, 105.5)]  # prev close above top
    _, f = run("B", bars, {0: [Z]})
    assert f["triggers_long"] == 0


def test_b_cancel_close_below_bottom_and_expiries():
    bars = B_BARS[:4] + [(105, 105, 99, 99.5)]
    _, f = run("B", bars, {0: [Z]})
    assert f["cancelled:close_through_zone"] == 1
    bars = B_BARS[:3] + [(104.5, 106, 104, 105.5)] * 12
    _, f = run("B", bars, {0: [Z]})
    assert f["expired:no_sweep"] == 1
    bars = B_BARS[:5] + [(103, 105, 102.5, 104)] * 6 + [(104, 104.5, 101.0, 103), (103, 110, 103, 109)]
    _, f = run("B", bars, {0: [Z]})
    assert f["sweeps"] == 1 and f["expired:no_confirmation"] == 1 and f["confirmed"] == 0   # first sweep only


def test_b_sweep_needs_lower_low_than_prior_bar():
    bars = B_BARS[:3] + [(104.5, 106, 101.5, 105.5), (105.5, 105.6, 101.75, 103)] + [(103, 104, 102.5, 103.5)] * 3
    _, f = run("B", bars, {0: [Z]})
    assert f["sweeps"] == 0                          # bar 4 low 101.75 is not below bar 3 low 101.5


def test_b_short_mirror():
    zs = Zone(100.0, 102.0, 2, 0)
    bars = [(103, 104, 102, 103), (103, 103.5, 101, 101), (101, 101, 97, 97.5), (97.5, 98, 96, 96.5),
            (96.5, 100.5, 96.4, 99), (99, 99.5, 97, 98), (98, 98.5, 95, 95.5)]
    setups, f = run("B", bars, {0: [zs]})
    s = [x for x in setups if x.status == "confirmed"][0]
    assert s.direction == SHORT and s.extreme == 96 and s.stop == 101.0     # 100.5 + 0.35 -> ceil 101.0


def test_overlapping_zone_blocks_new_setup_same_version_direction():
    bars = PRE + [(100, 103, 99, 101), (101, 103.5, 100, 101.5), (101.5, 101.5, 94, 94.5)]
    setups, f = run("A", bars, {0: [Z]})
    assert f["blocked_overlapping_live_setup"] == 1 and f["confirmed"] == 1
    z2 = Zone(110.0, 111.0, 2, 0)                    # separate zone: allowed simultaneously
    bars = PRE + [(100, 103, 99, 101), (101, 111.5, 100, 101.5)]
    setups, f = run("A", bars, {0: [Z, z2]})
    # bar 6: prev close 101 < 110 top, high 111.5 >= 110.25, close 101.5 < 111 -> new setup on z2
    assert f["setups_started"] == 2 and f["blocked_overlapping_live_setup"] == 1   # Z re-sweep blocked


def test_live_setup_keeps_its_zone_across_trade_dates_and_exclusions_cancel():
    # sweep on trade date 2019-03-05; confirmation bar falls on 2019-03-06 where the zone set is empty
    bars = PRE + [(100, 103, 99, 101), (101, 101.5, 97, 98), (98, 99, 94, 94.5)]
    tds = [pd.Timestamp("2019-03-05")] * 7 + [pd.Timestamp("2019-03-06")]
    setups, f = run("A", bars, {0: [Z], 1: []}, dates=("2019-03-04", "2019-03-05"), tds=tds)
    assert f["confirmed"] == 1
    setups, f = run("A", bars, {0: [Z], 1: []}, dates=("2019-03-04", "2019-03-05"), tds=tds,
                    excluded={pd.Timestamp("2019-03-06")})
    assert f["cancelled:excluded_date"] == 1 and f["confirmed"] == 0
    tds2 = [pd.Timestamp("2019-03-05")] * 5 + [pd.Timestamp("2019-03-06")] * 3
    _, f = run("A", bars, {0: [Z], 1: [Z]}, dates=("2019-03-04", "2019-03-05"), tds=tds2,
               excluded={pd.Timestamp("2019-03-06")})
    assert f["setups_started"] == 0                  # no trigger on an excluded date


# ============================================================== entry window and same-bar priority
def fake_setup(conf_et, version="A", d=SHORT, zone=Z, close=99.0, sweep_et=None):
    s = Setup(version, d, zone, 0, et(sweep_et or conf_et))
    s.status, s.conf_end, s.conf_close, s.stop = "confirmed", et(conf_et), close, 103.0
    s.sweep_end = et(sweep_et or conf_et)
    return s


@pytest.mark.parametrize("conf,ok,reason", [
    ("2019-03-05 10:00", True, ""), ("2019-03-05 15:00", True, ""), ("2019-03-05 09:00", False, "outside_10_15"),
    ("2019-03-05 16:00", False, "outside_10_15"), ("2019-01-21 11:00", False, "not_nyse_trading_day"),
    ("2019-11-29 12:00", True, ""), ("2019-11-29 13:00", False, "at_or_after_flat_time"),
    ("2019-11-29 14:00", False, "outside_10_15"),
])
def test_entry_window(conf, ok, reason):
    w = entry_window([fake_setup(conf)], BASE, NYSE)
    assert bool(w["in_window"].iloc[0]) == ok and (ok or w["window_reason"].iloc[0] in (reason, "at_or_after_flat_time"))


def test_same_bar_priority_earliest_sweep_then_nearest_zone():
    rows = pd.DataFrame(dict(conf_end=[et("2019-03-05 11:00")] * 3, direction=[1, 1, 1],
                             sweep_end=[et("2019-03-05 09:00"), et("2019-03-05 08:00"), et("2019-03-05 08:00")],
                             zone_distance=[0.0, 5.0, 2.0], zone_bottom=[1, 2, 3]))
    assert select_same_bar(rows)["zone_bottom"].tolist() == [3]


# ============================================================== filter (synthetic fixtures)
def minute_series(points):
    return pd.DataFrame(dict(ts=[et(t) - pd.Timedelta(minutes=1) for t, _ in points],
                             close=[p for _, p in points]))      # points given as bar END times


def mk_filter(stock_now=101.0, vix_now=14.0, stale_end=None, ref_missing=False, ref_day="2019-03-04 16:00"):
    stocks = {}
    for k in ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"]:
        pts = [] if ref_missing and k == "TSLA" else [(ref_day, 100.0)]
        pts.append((stale_end or "2019-03-05 11:00", stock_now))
        stocks[k] = minute_series(pts)
    vix = minute_series([(ref_day, 15.0), ("2019-03-05 11:00", vix_now)])
    return MarketFilter(stocks, vix, NYSE)


def test_filter_quadrants_and_zero():
    t = et("2019-03-05 11:00")
    assert mk_filter(101, 14).evaluate(t).regime == "long"
    assert mk_filter(99, 16).evaluate(t).regime == "short"
    assert mk_filter(101, 16).evaluate(t).regime == "none"
    assert mk_filter(99, 14).evaluate(t).regime == "none"
    assert mk_filter(100, 14).evaluate(t).regime == "none"         # mag7 exactly zero
    assert mk_filter(101, 15).evaluate(t).regime == "none"         # VIX change exactly zero
    assert mk_filter(101, 14).evaluate(t).allows(1) and not mk_filter(101, 14).evaluate(t).allows(-1)


def test_filter_staleness_and_missing_reference():
    t = et("2019-03-05 11:00")
    assert mk_filter(stale_end="2019-03-05 10:55").evaluate(t).regime == "long"      # exactly 5 min old
    r = mk_filter(stale_end="2019-03-05 10:54").evaluate(t)
    assert r.regime == "missing" and "AAPL:now" in r.missing
    r = mk_filter(ref_missing=True).evaluate(t)
    assert r.regime == "missing" and "TSLA:reference" in r.missing


def test_filter_reference_uses_1300_after_early_close():
    f = mk_filter(ref_day="2019-11-29 13:00")
    assert f.reference_time_for(pd.Timestamp("2019-12-02")).strftime("%H:%M") == "13:00"
    stocks = {k: minute_series([("2019-11-29 13:00", 100.0), ("2019-12-02 11:00", 101.0)]) for k in
              ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"]}
    vix = minute_series([("2019-11-29 13:00", 15.0), ("2019-12-02 11:00", 14.0)])
    assert MarketFilter(stocks, vix, NYSE).evaluate(et("2019-12-02 11:00")).regime == "long"


# ============================================================== execution engine
class AllowAll:
    def __init__(self, regime="long", missing=()):
        self.regime, self.missing = regime, missing

    def evaluate(self, t):
        return FilterResult(self.regime, 0.01 if self.regime == "long" else -0.01, -1.0, self.missing)


def minutes(rows, day="2019-03-05", offset=0.0):
    """rows: (HH:MM, open, high, low, close)."""
    df = pd.DataFrame([dict(ts=et(f"{day} {t}"), open=o, high=h, low=l, close=c) for t, o, h, l, c in rows])
    df["trade_date"] = pd.Timestamp(day); df["offset"] = offset; df["symbol"] = "NQH2019"
    return df


def conf_row(conf_et, d=1, stop=95.0, sweep_et=None, bottom=96.0):
    return dict(version="A", direction=d, conf_end=et(conf_et), sweep_end=et(sweep_et or conf_et),
                trigger_end=et(conf_et), zone_bottom=bottom, zone_top=bottom + 2, conf_close=100.0, stop=stop,
                in_window=True, window_reason="", zone_distance=0.0)


def run_engine(mins, confs, c=None, filt=None):
    eng = Engine(mins, c or BASE, NYSE, filt if filt is not None else AllowAll())
    return eng.run(pd.DataFrame(confs))


def test_entry_next_available_minute_and_target():
    # long, stop 95: entry 11:01 open 100 (11:00 missing), fill 100.5, R 5.5, target 111.5
    m = minutes([("11:01", 100, 101, 99.5, 100.5), ("11:02", 100.5, 112, 100, 111), ("15:55", 111, 111, 111, 111)])
    trades, log = run_engine(m, [conf_row("2019-03-05 11:00")])
    t = trades[0]
    assert t.entry_time == et("2019-03-05 11:01") and t.entry_fill == 100.5 and t.target == 111.5
    assert t.exit_reason == "target" and t.exit_fill == 111.0
    assert t.net_pnl == pytest.approx((111.0 - 100.5) * 2 - 1.5)


def test_skip_when_entry_open_at_or_beyond_stop():
    m = minutes([("11:00", 95, 96, 94, 95), ("15:55", 95, 95, 95, 95)])
    trades, log = run_engine(m, [conf_row("2019-03-05 11:00", stop=95.0)])
    assert not trades and log["outcome"].iloc[0] == "skip_entry_open_beyond_stop"


def test_stop_checked_in_entry_minute_and_same_minute_rule():
    m = minutes([("11:00", 100, 100.5, 94.5, 99), ("15:55", 99, 99, 99, 99)])
    trades, _ = run_engine(m, [conf_row("2019-03-05 11:00")])
    assert trades[0].exit_reason == "stop" and trades[0].exit_time == et("2019-03-05 11:00")
    m = minutes([("11:00", 100, 100.5, 99, 100), ("11:01", 100, 120, 90, 100), ("15:55", 99, 99, 99, 99)])
    trades, _ = run_engine(m, [conf_row("2019-03-05 11:00")])
    assert trades[0].exit_reason == "stop" and trades[0].exit_level == 95.0


def test_gap_through_stop_fills_at_open_and_target_gap_fills_at_target():
    m = minutes([("11:00", 100, 100.5, 99, 100), ("11:01", 93, 94, 92, 93), ("15:55", 93, 93, 93, 93)])
    trades, _ = run_engine(m, [conf_row("2019-03-05 11:00")])
    assert trades[0].exit_reason == "stop_gap" and trades[0].exit_level == 93 and trades[0].exit_fill == 92.5
    m = minutes([("11:00", 100, 100.5, 99, 100), ("11:01", 130, 131, 129, 130), ("15:55", 93, 93, 93, 93)])
    trades, _ = run_engine(m, [conf_row("2019-03-05 11:00")])
    assert trades[0].exit_reason == "target_gap" and trades[0].exit_level == 111.5


def test_time_exit_at_1555_or_next_available_and_early_close():
    m = minutes([("11:00", 100, 100.5, 99, 100), ("15:54", 101, 101, 101, 101), ("15:55", 102, 102, 102, 102)])
    assert run_engine(m, [conf_row("2019-03-05 11:00")])[0][0].exit_level == 102
    m = minutes([("11:00", 100, 100.5, 99, 100), ("15:54", 101, 101, 101, 101), ("15:57", 103, 103, 103, 103)])
    t = run_engine(m, [conf_row("2019-03-05 11:00")])[0][0]
    assert t.exit_reason == "time" and t.exit_level == 103 and t.exit_time == et("2019-03-05 15:57")
    m = minutes([("11:00", 100, 100.5, 99, 100), ("12:55", 104, 104, 104, 104)], day="2019-11-29")
    t = run_engine(m, [conf_row("2019-11-29 11:00")])[0][0]
    assert t.exit_reason == "time" and t.exit_time == et("2019-11-29 12:55")


def test_no_entry_at_or_after_flat_time():
    m = minutes([("12:55", 100, 100, 100, 100), ("13:00", 100, 100, 100, 100)], day="2019-11-29")
    trades, log = run_engine(m, [conf_row("2019-11-29 12:55")])
    assert not trades and log["outcome"].iloc[0] == "skip_entry_at_or_after_flat"


def test_one_position_and_daily_loss_limit():
    rows = [("10:00", 100, 100.5, 94, 95), ("11:00", 100, 100.5, 94, 95), ("12:00", 100, 100.5, 94, 95),
            ("13:00", 100, 100.5, 99.5, 100), ("15:55", 100, 100, 100, 100)]
    m = minutes(rows)
    confs = [conf_row(f"2019-03-05 {h}") for h in ("10:00", "11:00", "12:00")]
    trades, log = run_engine(m, confs)
    assert len(trades) == 2 and log["outcome"].tolist()[-1] == "skip_daily_loss_limit"
    m = minutes([("10:00", 100, 100.5, 99.5, 100), ("11:00", 100, 100.5, 99.5, 100), ("15:55", 100, 100, 100, 100)])
    trades, log = run_engine(m, [conf_row("2019-03-05 10:00"), conf_row("2019-03-05 11:00")])
    assert len(trades) == 1 and log["outcome"].tolist() == ["trade", "skip_position_open"]


def test_filter_mandatory_missing_logged_and_share_limit():
    m = minutes([("11:00", 100, 100.5, 99, 100), ("15:55", 100, 100, 100, 100)])
    with pytest.raises(ValueError):
        Engine(m, BASE, NYSE, None).run(pd.DataFrame([conf_row("2019-03-05 11:00")]))
    _, log = run_engine(m, [conf_row("2019-03-05 11:00", d=-1, stop=105)], filt=AllowAll("long"))
    assert log["outcome"].iloc[0] == "skip_filter_long"
    with pytest.raises(FilterDataError):
        run_engine(m, [conf_row("2019-03-05 11:00")], filt=AllowAll("missing", ("AAPL:now",)))


def test_filter_missing_below_one_percent_is_logged_not_fatal():
    class Mixed:
        def evaluate(self, t):
            return FilterResult("missing", None, None, ("VIX:now",)) if t == et("2019-03-05 10:00") \
                else FilterResult("long", 0.01, -1, ())
    rows, confs = [], []
    for k in range(101):                              # 1 missing out of 101 confirmations (< 1%)
        day = NYSE.index[NYSE.index >= "2019-03-05"][k]
        d = day.strftime("%Y-%m-%d")
        rows.append(minutes([("10:00", 100, 100.5, 99.5, 100), ("15:55", 100, 100, 100, 100)], day=d))
        confs.append(conf_row(f"{d} 10:00"))
    trades, log = run_engine(pd.concat(rows), confs, filt=Mixed())
    assert (log["outcome"] == "skip_filter_missing_data").sum() == 1 and len(trades) == 100


def test_reconciliation_and_cost_doubling():
    rows = []
    for k, day in enumerate(["2019-03-05", "2019-03-06", "2019-03-07"]):
        rows.append(minutes([("11:00", 100, 100.5, 99, 100), ("11:01", 100, 112 if k != 1 else 100.5,
                     94 if k == 1 else 99.5, 100), ("15:55", 100.25, 100.25, 100.25, 100.25)], day=day))
    m = pd.concat(rows)
    confs = [conf_row(f"{d} 11:00") for d in ["2019-03-05", "2019-03-06", "2019-03-07"]]
    tr = trades_frame(run_engine(m, confs)[0])
    assert np.allclose(tr["net_pnl"], tr["gross_pnl"] - tr["slippage_cost"] - tr["commission"])
    assert np.allclose(tr["net_pnl"], (tr["exit_fill"] - tr["entry_fill"]) * tr["direction"] * 2 - 1.5)
    c2 = copy.deepcopy(BASE)
    c2["costs"]["commission_round_trip"] = 3.0; c2["costs"]["slippage_ticks_per_side"] = 4
    tr2 = trades_frame(run_engine(m, confs, c=c2)[0])
    # same exits by construction here; net differs by exactly the extra costs where exits are unchanged
    assert tr2["commission"].eq(3.0).all() and tr2["slippage_cost"].eq(4.0 * 0.25 * 2 * 2).all()
    assert tr["net_pnl"].sum() == pytest.approx(tr["gross_pnl"].sum() - tr["slippage_cost"].sum() - tr["commission"].sum())
