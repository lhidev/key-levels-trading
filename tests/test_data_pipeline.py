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

NYSE = nyse_schedule("2018-01-01", "2024-12-31")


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
])
def test_assign_trade_date(bar_et, expected):
    td = assign_trade_date(pd.DatetimeIndex([et(bar_et)]), tds("2019-01-01", "2021-12-31"))
    assert pd.Timestamp(td[0]) == pd.Timestamp(expected)


def test_dst_hour_labels_are_et_clock_hours():
    """09:00-09:59 ET minutes make one 1H bar ending 10:00 ET in both EST and EDT."""
    rows = []
    for day in ["2019-03-08", "2019-03-11"]:          # EST Friday, EDT Monday
        for m in range(60):
            t = et(f"{day} 09:00") + pd.Timedelta(minutes=m)
            rows.append(dict(ts=t, open=100.0, high=101.0, low=99.0, close=100.0, open_adj=100.0, high_adj=101.0,
                             low_adj=99.0, close_adj=100.0, volume=1, symbol="NQH9", offset=0.0))
    cont = pd.DataFrame(rows)
    cont["trade_date"] = assign_trade_date(cont["ts"], tds("2019-03-01", "2019-03-31"))
    h = B.hourly(cont)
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
