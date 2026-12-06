"""Hand-built cases for calendar, trade dates, DST, rolls, forward adjustment, bars, quality
checks and the final-period cutoff. Synthetic data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from klbt.data import bars as B
from klbt.data import quality as Q
from klbt.data.calendar import ET, assign_trade_date, flat_time, nyse_schedule
from klbt.data.futures import DataError, build_continuous, choose_fronts, roll_gaps
from klbt.data.providers import CSVProvider, FinalPeriodLeak, apply_cutoff, assert_before_cutoff

NYSE = nyse_schedule("2013-01-01", "2024-12-31")


def et(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=ET).tz_convert("UTC")


def tds(start: str, end: str) -> pd.DatetimeIndex:
    return NYSE.index[(NYSE.index >= start) & (NYSE.index <= end)]


# ------------------------------------------------------------------ trade dates, holidays, DST
@pytest.mark.parametrize("bar_et,expected", [
    ("2019-03-08 16:59", "2019-03-08"),   # Friday before DST change
    ("2019-03-10 18:00", "2019-03-11"),   # Sunday open, first EDT session (22:00 UTC)
    ("2019-03-03 18:00", "2019-03-04"),   # Sunday open in EST (23:00 UTC)
    ("2019-11-03 18:00", "2019-11-04"),   # Sunday open after fall-back
    ("2019-01-21 12:00", "2019-01-22"),   # MLK holiday session folds into Tuesday (Q3)
    ("2019-01-21 18:00", "2019-01-22"),
    ("2019-07-04 12:59", "2019-07-05"),   # July 4 halt session folds into July 5
    ("2019-07-03 13:14", "2019-07-03"),   # early-close day, last CME minute
    ("2021-04-02 09:00", "2021-04-05"),   # Good Friday abbreviated session folds into Monday
    ("2014-06-11 17:05", "2014-06-11"),   # D1: pre-2015 17:00-17:15 trading stays on its own date
    ("2018-05-10 17:00", "2018-05-10"),   # D1: stray 17:00 print stays on the closing date
    ("2019-03-08 17:59", "2019-03-08"),
    ("2019-03-10 18:00", "2019-03-11"),
])
def test_assign_trade_date(bar_et, expected):
    td = assign_trade_date(pd.DatetimeIndex([et(bar_et)]), tds("2014-01-01", "2021-12-31"))
    assert pd.Timestamp(td[0]) == pd.Timestamp(expected)


def test_dst_hour_labels_are_et_clock_hours():
    """09:00-09:59 ET minutes make one 1H bar ending 10:00 ET in both EST and EDT."""
    rows = []
    for day in ["2019-03-08", "2019-03-11"]:          # EST Friday, EDT Monday
        for m in list(range(60)) + [120]:             # plus an 11:00 minute so 09:00 is not the last bar
            t = et(f"{day} 09:00") + pd.Timedelta(minutes=m)
            rows.append(dict(ts=t, open=100.0, high=101.0, low=99.0, close=100.0, open_adj=100.0, high_adj=101.0,
                             low_adj=99.0, close_adj=100.0, volume=1, symbol="NQH9", offset=0.0))
    cont = pd.DataFrame(rows)
    cont["trade_date"] = assign_trade_date(cont["ts"], tds("2019-03-01", "2019-03-31"))
    h = B.hourly(cont)
    h = h[h["hour_start"].dt.tz_convert(ET).dt.hour == 9]
    assert len(h) == 2
    assert list(h["end_et"].dt.strftime("%H:%M")) == ["10:00", "10:00"]
    assert list(h["n_minutes"]) == [60, 60]
    assert h["end"].iloc[0].hour == 15 and h["end"].iloc[1].hour == 14     # UTC differs by DST


def test_flat_time_early_close_and_normal():
    assert flat_time(pd.Timestamp("2019-11-29"), NYSE).strftime("%H:%M") == "12:55"
    assert flat_time(pd.Timestamp("2019-11-27"), NYSE).strftime("%H:%M") == "15:55"
    assert flat_time(pd.Timestamp("2019-07-03"), NYSE).strftime("%H:%M") == "12:55"


def test_daily_bar_includes_folded_holiday_session():
    td = tds("2019-07-01", "2019-07-10")
    times = [et("2019-07-04 10:00"), et("2019-07-05 10:00")]
    cont = pd.DataFrame(dict(ts=times, open=[10.0, 20.0], high=[15.0, 21.0], low=[9.0, 19.0], close=[14.0, 20.0],
                             volume=[1, 1], symbol="NQU9", offset=0.0))
    for c in ["open", "high", "low", "close"]:
        cont[c + "_adj"] = cont[c]
    cont["trade_date"] = assign_trade_date(cont["ts"], td)
    d = B.daily(cont)
    assert len(d) == 1 and d["trade_date"].iloc[0] == pd.Timestamp("2019-07-05")
    assert d["open"].iloc[0] == 10.0 and d["high"].iloc[0] == 21.0 and d["low"].iloc[0] == 9.0


# ------------------------------------------------------------------ roll + forward adjustment
def make_contract(symbol, iid, days, vol_by_day, price, expiration, minutes=("16:00", "16:59")):
    rows = []
    for d in days:
        for hhmm in ["10:00", minutes[0], minutes[1]]:
            rows.append(dict(ts=et(f"{d} {hhmm}"), instrument_id=iid, symbol=symbol,
                             open=price, high=price + 1, low=price - 1, close=price,
                             volume=vol_by_day[d] // 3, expiration=et(expiration)))
    return rows


def two_contract_bars(vol_old, vol_new, days, p_old=1000.0, p_new=1010.0):
    rows = make_contract("NQH9", 1, days, vol_old, p_old, "2019-03-15 09:30")
    rows += make_contract("NQM9", 2, days, vol_new, p_new, "2019-06-21 09:30")
    return pd.DataFrame(rows)


def test_roll_on_prior_session_volume_and_forward_adjustment():
    days = ["2019-03-04", "2019-03-05", "2019-03-06", "2019-03-07"]
    vol_old = {"2019-03-04": 900, "2019-03-05": 300, "2019-03-06": 300, "2019-03-07": 300}
    vol_new = {"2019-03-04": 300, "2019-03-05": 900, "2019-03-06": 900, "2019-03-07": 900}
    bars = two_contract_bars(vol_old, vol_new, days)
    cont, fronts, rolls, _ = build_continuous(bars, tds("2019-03-04", "2019-03-07"), 60)
    # new contract outvolumed on 03-05, so roll takes effect on 03-06 (point in time)
    assert list(fronts.values) == ["NQH9", "NQH9", "NQM9", "NQM9"]
    assert len(rolls) == 1 and rolls[0].trade_date == pd.Timestamp("2019-03-06")
    r = rolls[0]
    assert r.gap_time_utc == et("2019-03-05 16:59")          # latest common minute in last 60 min
    assert r.gap == 1000.0 - 1010.0 and r.offset_new == -10.0
    old = cont[cont["symbol"] == "NQH9"]
    assert (old["close_adj"] == old["close"]).all()           # past prices never change
    new = cont[cont["symbol"] == "NQM9"]
    assert (new["close_adj"] == new["close"] - 10.0).all()
    assert (cont["close_adj"] == 1000.0).all()                # continuous across the roll
    assert set(cont.loc[cont["trade_date"] <= pd.Timestamp("2019-03-05"), "symbol"]) == {"NQH9"}


def test_past_prices_unchanged_when_more_data_arrives():
    days = ["2019-03-04", "2019-03-05", "2019-03-06", "2019-03-07"]
    vol_old = dict(zip(days, [900, 300, 300, 300]))
    vol_new = dict(zip(days, [300, 900, 900, 900]))
    bars = two_contract_bars(vol_old, vol_new, days)
    short, *_ = build_continuous(bars[bars["ts"] < et("2019-03-06 17:00")], tds("2019-03-04", "2019-03-06"), 60)
    full, *_ = build_continuous(bars, tds("2019-03-04", "2019-03-07"), 60)
    m = full[full["ts"].isin(short["ts"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(short.reset_index(drop=True)[m.columns], m)


def test_never_roll_back():
    days = ["2019-03-04", "2019-03-05", "2019-03-06", "2019-03-07"]
    vol_old = dict(zip(days, [900, 300, 900, 900]))
    vol_new = dict(zip(days, [300, 900, 300, 300]))
    _, fronts, rolls, _ = build_continuous(two_contract_bars(vol_old, vol_new, days), tds("2019-03-04", "2019-03-07"), 60)
    assert list(fronts.values) == ["NQH9", "NQH9", "NQM9", "NQM9"] and len(rolls) == 1


def test_no_common_minute_raises():
    days = ["2019-03-04", "2019-03-05", "2019-03-06"]
    rows = make_contract("NQH9", 1, days, dict(zip(days, [900, 300, 300])), 1000.0, "2019-03-15 09:30",
                         minutes=("15:00", "15:01"))
    rows += make_contract("NQM9", 2, days, dict(zip(days, [300, 900, 900])), 1010.0, "2019-06-21 09:30")
    with pytest.raises(DataError):
        build_continuous(pd.DataFrame(rows), tds("2019-03-04", "2019-03-06"), 60)


def test_forced_roll_when_front_expires():
    days = ["2019-03-13", "2019-03-14", "2019-03-15", "2019-03-18"]
    vol_old = dict(zip(days, [900, 900, 900, 900]))     # front keeps more volume (artificial)
    vol_new = dict(zip(days, [300, 300, 300, 300]))
    bars = two_contract_bars(vol_old, vol_new, days)
    bars = bars[~((bars["symbol"] == "NQH9") & (bars["ts"] > et("2019-03-15 09:30")))]
    _, fronts, rolls, _ = build_continuous(bars, tds("2019-03-13", "2019-03-18"), 60)
    assert fronts.loc["2019-03-15"] == "NQM9" and rolls[0].forced_by_expiry


def test_contract_code_disambiguates_decades():
    from klbt.data.futures import contract_code
    raw = pd.Series(["NQH3", "NQH3", "NQH3-NQM3"])
    exp = pd.Series([et("2013-03-15 09:30"), et("2023-03-17 09:30"), et("2013-03-15 09:30")])
    assert list(contract_code(raw, exp)) == ["NQH2013", "NQH2023", "NQH3-NQM3"]


# ------------------------------------------------------------------ quality checks
def test_quality_flags_duplicates_bad_prices_and_missing_rth_minutes():
    t0 = et("2019-03-05 09:30")
    df = pd.DataFrame(dict(ts=[t0, t0, t0 + pd.Timedelta(minutes=1)], instrument_id=[1, 1, 1],
                           symbol="NQH9", open=[100.0, 100.0, 100.1], high=[101.0, 101.0, 99.0],
                           low=[99.0, 99.0, 98.0], close=[100.0, 100.0, 98.5], volume=[1, 1, 0]))
    assert Q.duplicates(df)["key_duplicates"] == 2
    c = Q.bad_prices(df)["counts"]
    assert c["off_tick"] == 1 and c["high_below_open_close"] == 1 and c["nonpositive_volume"] == 1
    cont = df.drop_duplicates(["ts"]).assign(trade_date=pd.Timestamp("2019-03-05"))
    rth = Q.rth_missing_minutes(cont, NYSE, "2019-03-05", "2019-03-05")
    assert rth["missing"].iloc[0] == 390 - 2


# ------------------------------------------------------------------ final-period cutoff
def test_csv_import_drops_2025_onward(tmp_path):
    csv = tmp_path / "VIX.csv"
    csv.write_text("timestamp,open,high,low,close\n"
                   "2024-12-31 15:59:00,17.1,17.2,17.0,17.35\n"
                   "2024-12-31 23:59:00,17.3,17.3,17.3,17.3\n"
                   "2025-01-01 00:00:00,17.4,17.4,17.4,17.4\n"
                   "2025-01-02 09:30:00,17.5,17.6,17.4,17.5\n")
    p = CSVProvider(root=tmp_path)
    df = p.load("VIX")
    assert len(df) == 2 and p.last_dropped == 2
    assert df["ts"].max() < pd.Timestamp("2025-01-01", tz=ET)
    assert str(df["ts"].dt.tz) == "UTC"
    assert df["ts"].iloc[0] == et("2024-12-31 15:59")


def test_csv_bar_end_timestamps_are_shifted_to_bar_start(tmp_path):
    (tmp_path / "AAPL.csv").write_text("timestamp,open,high,low,close,volume\n2019-03-05 09:31:00,1,2,0.5,1.5,10\n")
    df = CSVProvider(root=tmp_path, ts_is="end").load("AAPL")
    assert df["ts"].iloc[0] == et("2019-03-05 09:30")


def test_cutoff_guard_raises():
    df = pd.DataFrame(dict(ts=[pd.Timestamp("2025-01-02 14:30", tz="UTC")]))
    with pytest.raises(FinalPeriodLeak):
        assert_before_cutoff(df)
    kept, n = apply_cutoff(df)
    assert len(kept) == 0 and n == 1


# ------------------------------------------------------------------ D1: 18:00 boundary and folding
def _cont(minutes_et, symbol="NQU8"):
    rows = [dict(ts=et(t), open=p, high=p + 1, low=p - 1, close=p, open_adj=p, high_adj=p + 1, low_adj=p - 1,
                 close_adj=p, volume=1, symbol=symbol, offset=0.0) for t, p in minutes_et]
    c = pd.DataFrame(rows)
    c["trade_date"] = assign_trade_date(c["ts"], tds("2014-01-01", "2019-12-31"))
    return c


def test_17h_minutes_fold_into_16h_bar_which_completes_at_1800():
    c = _cont([("2014-06-10 15:30", 100.0), ("2014-06-10 16:10", 101.0), ("2014-06-10 17:05", 105.0),
               ("2014-06-10 17:14", 99.0), ("2014-06-10 18:00", 102.0)])
    h = B.hourly(c)
    assert not (h["hour_start"].dt.tz_convert(ET).dt.hour == 17).any()        # no separate 17:00 bar
    b16 = h[(h["trade_date"] == pd.Timestamp("2014-06-10")) & (h["hour_start"].dt.tz_convert(ET).dt.hour == 16)].iloc[0]
    assert b16["high"] == 106.0 and b16["low"] == 98.0 and b16["close"] == 99.0
    assert b16["folded_17h_minutes"] == 2 and b16["end_et"].strftime("%H:%M") == "18:00"
    b15 = h[h["hour_start"].dt.tz_convert(ET).dt.hour == 15].iloc[0]
    assert b15["end_et"].strftime("%H:%M") == "16:00"
    nxt = h[h["trade_date"] == pd.Timestamp("2014-06-11")].iloc[0]          # 18:00 bar is the next date
    assert nxt["open"] == 102.0


def test_17h_minutes_fold_into_last_bar_when_no_16h_bar():
    """Early-close day (2018-11-23): the 13:00 bar is the session's final bar by calendar."""
    c = _cont([("2018-11-23 12:30", 100.0), ("2018-11-23 13:10", 101.0), ("2018-11-23 17:00", 103.0)])
    h = B.hourly(c)
    assert len(h) == 2
    last = h.iloc[-1]
    assert last["hour_start"].tz_convert(ET).hour == 13 and last["close"] == 103.0
    assert last["end_et"].strftime("%H:%M") == "18:00" and not last["fold_into_completed_bar"]
    assert h.iloc[0]["end_et"].strftime("%H:%M") == "13:00"


def test_fold_into_already_completed_bar_is_flagged():
    c = _cont([("2019-03-08 14:30", 100.0), ("2019-03-08 17:00", 103.0)])     # normal day, no 16:00 bar
    h = B.hourly(c)
    assert h.iloc[0]["fold_into_completed_bar"]


def test_final_bar_status_does_not_depend_on_later_data():
    full = _cont([("2019-03-08 09:30", 100.0), ("2019-03-08 10:30", 101.0), ("2019-03-08 16:30", 102.0)])
    m, h, _ = B.point_in_time(full, et("2019-03-08 11:00"))
    _, hf, _ = B.point_in_time(full, None)
    assert list(h["end"]) == list(hf["end"].iloc[:2])                         # 10:00 bar ends 11:00 in both


def test_daily_bar_spans_1800_to_1800_and_completes_at_1800():
    c = _cont([("2019-03-07 18:00", 100.0), ("2019-03-08 16:59", 110.0), ("2019-03-08 17:30", 90.0)])
    d = B.daily(c)
    assert len(d) == 1 and d["close"].iloc[0] == 90.0 and d["low"].iloc[0] == 89.0
    assert d["end"].iloc[0] == et("2019-03-08 18:00")


def test_point_in_time_drops_incomplete_bars():
    c = _cont([("2019-03-08 09:00", 100.0), ("2019-03-08 09:59", 101.0), ("2019-03-08 10:30", 102.0),
               ("2019-03-08 16:30", 103.0)])
    m, h, d = B.point_in_time(c, et("2019-03-08 10:45"))
    assert len(m) == 3 and list(h["end_et"].dt.strftime("%H:%M")) == ["10:00"] and len(d) == 0
    m, h, d = B.point_in_time(c, et("2019-03-08 17:59"))
    assert list(h["end_et"].dt.strftime("%H:%M")) == ["10:00", "11:00"] and len(d) == 0   # 16:00 bar not done
    m, h, d = B.point_in_time(c, et("2019-03-08 18:00"))
    assert len(h) == 3 and len(d) == 1


def test_roll_gap_window_is_last_60_minutes_of_actual_trading():
    """Both contracts last trade at 16:59 on D-1 (and a stray 17:00 print on the old one); the
    gap uses the latest common minute inside the 60 minutes before the last trade."""
    days = ["2019-03-04", "2019-03-05", "2019-03-06"]
    rows = make_contract("NQH9", 1, days, dict(zip(days, [900, 300, 300])), 1000.0, "2019-03-15 09:30",
                         minutes=("16:20", "16:40"))
    rows += make_contract("NQM9", 2, days, dict(zip(days, [300, 900, 900])), 1010.0, "2019-06-21 09:30",
                          minutes=("16:20", "16:41"))
    rows.append(dict(ts=et("2019-03-05 17:00"), instrument_id=1, symbol="NQH9", open=1000.0, high=1000.0,
                     low=1000.0, close=1000.0, volume=1, expiration=et("2019-03-15 09:30")))
    _, _, rolls, _ = build_continuous(pd.DataFrame(rows), tds("2019-03-04", "2019-03-06"), 60)
    assert rolls[0].gap_time_utc == et("2019-03-05 16:20")   # window 16:01-17:00; 16:40/16:41 not common
