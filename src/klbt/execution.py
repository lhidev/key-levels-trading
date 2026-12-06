"""Trade simulation on 1-minute bars for one version (never a combined portfolio).

For each confirmation (chronological):
  * Same-bar priority: among setups of this version and direction confirming on one bar, take the
    earliest sweep, then the zone nearest the confirmation close (distance to the nearest edge, 0
    inside), then the lower zone.
  * Skip if a position is open, if the day already has `max_losses_per_day` losing trades, or if the
    mandatory filter does not allow the direction (missing filter data -> no trade, logged).
  * Entry at the open of the first 1-min bar starting at/after the confirmation close, same trade
    date and strictly before the flat time. Skip if that open is at/beyond the stop. Fill = open
    with adverse slippage; skip if the fill is at/beyond the stop. R = |fill - stop|; target =
    fill +/- target_r x R, rounded to the tick away from entry.
  * Exits are checked from the entry minute on. Stop and target in one minute -> stop. A bar
    opening through the stop fills at its open (worse); a bar opening through the target fills at
    the target. Time exit at the open of the first bar at/after the flat time (15:55, or 5 minutes
    before an NYSE early close), never an earlier price. Every exit pays slippage.
Prices: signals and stops are in adjusted prices; fills use raw prices of the contract held
(stop_raw = stop_adj - offset of that trade date). Rolls never happen during a trade.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from klbt.data.calendar import ET
from klbt.filter import FilterDataError, MarketFilter
from klbt.levels import ceil_tick, floor_tick


@dataclass
class Trade:
    version: str
    direction: int
    conf_end: pd.Timestamp
    entry_time: pd.Timestamp
    entry_open: float
    entry_fill: float
    stop: float
    target: float
    risk_points: float
    exit_time: pd.Timestamp
    exit_reason: str
    exit_level: float
    exit_fill: float
    gross_pnl: float          # (exit_level - entry_open) x dir x point value
    slippage_cost: float
    commission: float
    net_pnl: float
    net_r: float
    gross_r: float
    trade_date: pd.Timestamp
    symbol: str


def flat_time_for(day: pd.Timestamp, nyse: pd.DataFrame, ex: dict) -> pd.Timestamp:
    if nyse.loc[day, "early_close"]:
        return nyse.loc[day, "close"] - pd.Timedelta(minutes=ex["early_close_flat_minutes_before"])
    return (day + pd.Timedelta(ex["flat_time"] + ":00")).tz_localize(ET)


def select_same_bar(conf: pd.DataFrame) -> pd.DataFrame:
    c = conf.sort_values(["conf_end", "direction", "sweep_end", "zone_distance", "zone_bottom"])
    return c.groupby(["conf_end", "direction"], as_index=False).head(1).sort_values("conf_end")


class Engine:
    def __init__(self, minutes: pd.DataFrame, cfg: dict, nyse: pd.DataFrame, mfilter: MarketFilter | None):
        self.cfg, self.nyse, self.filter = cfg, nyse, mfilter
        m = minutes.sort_values("ts").reset_index(drop=True)
        self.ts = m["ts"].to_numpy("datetime64[ns]")
        self.o, self.h, self.l = (m[c].to_numpy(float) for c in ("open", "high", "low"))
        self.td = m["trade_date"].to_numpy("datetime64[ns]")
        self.offset = m["offset"].to_numpy(float)
        self.sym = m["symbol"].to_numpy(object)

    def run(self, confirmations: pd.DataFrame, require_filter: bool = True):
        ex, cost = self.cfg["execution"], self.cfg["costs"]
        tick, pv = self.cfg["contract"]["tick_size"], self.cfg["contract"]["point_value"]
        slip = cost["slippage_ticks_per_side"] * tick
        if require_filter and self.filter is None:
            raise ValueError("The VIX/Mag 7 filter is mandatory for performance results.")
        conf = confirmations[confirmations["in_window"]]
        log = []
        # Q6: share of confirmed setups with missing filter data
        fres = {}
        if self.filter is not None and len(conf):
            for t in conf["conf_end"].unique():
                fres[t] = self.filter.evaluate(pd.Timestamp(t))
            n_missing = sum(1 for _, r in conf.iterrows() if fres[r["conf_end"]].regime == "missing")
            limit = self.cfg["filter"]["stop_if_missing_share_above"]
            if n_missing / len(conf) > limit:
                raise FilterDataError(f"filter data missing for {n_missing}/{len(conf)} confirmed setups "
                                      f"(> {limit:.0%}); stopping as instructed")
        trades: list[Trade] = []
        busy_until = np.datetime64("NaT", "ns")
        losses: dict = {}
        for _, s in select_same_bar(conf).iterrows():
            t_conf = pd.Timestamp(s["conf_end"])
            rec = dict(conf_end=t_conf, direction=int(s["direction"]), sweep_end=s["sweep_end"],
                       zone_bottom=s["zone_bottom"], zone_top=s["zone_top"], stop=s["stop"])
            tc = np.datetime64(t_conf.tz_convert("UTC").tz_localize(None), "ns")
            if not np.isnat(busy_until) and tc < busy_until:
                log.append(dict(rec, outcome="skip_position_open")); continue
            day = t_conf.tz_convert(ET).tz_localize(None).normalize()
            if losses.get(day, 0) >= ex["max_losses_per_day"]:
                log.append(dict(rec, outcome="skip_daily_loss_limit")); continue
            if self.filter is not None:
                fr = fres[s["conf_end"]]
                if fr.regime == "missing":
                    log.append(dict(rec, outcome="skip_filter_missing_data", missing=";".join(fr.missing))); continue
                if not fr.allows(int(s["direction"])):
                    log.append(dict(rec, outcome=f"skip_filter_{fr.regime}", mag7=fr.mag7, vix_change=fr.vix_change)); continue
            tr = self._simulate(s, tc, day, slip, tick, pv, cost, ex)
            if isinstance(tr, str):
                log.append(dict(rec, outcome=tr)); continue
            trades.append(tr)
            log.append(dict(rec, outcome="trade"))
            if tr.exit_reason == "open_at_data_end":
                break
            # the position is open until the end of its exit minute
            busy_until = np.datetime64(tr.exit_time.tz_convert("UTC").tz_localize(None), "ns") + np.timedelta64(1, "m")
            if tr.net_pnl < 0:
                losses[day] = losses.get(day, 0) + 1
        return trades, pd.DataFrame(log)

    def _simulate(self, s, tc, day, slip, tick, pv, cost, ex):
        d = int(s["direction"])
        i = int(np.searchsorted(self.ts, tc, side="left"))
        if i >= len(self.ts):
            return "skip_no_entry_bar"
        flat = flat_time_for(day, self.nyse, ex)
        flat_np = np.datetime64(flat.tz_convert("UTC").tz_localize(None), "ns")
        if self.ts[i] >= flat_np or self.td[i] != np.datetime64(day, "ns"):
            return "skip_entry_at_or_after_flat"
        off = self.offset[i]
        stop = float(s["stop"]) - off
        op = self.o[i]
        if d * (op - stop) <= 0:
            return "skip_entry_open_beyond_stop"
        fill = op + d * slip                  # adverse slippage moves the fill away from the stop
        risk = d * (fill - stop)
        raw_t = fill + d * self.cfg["execution"]["target_r"] * risk
        target = ceil_tick(raw_t, tick) if d == 1 else floor_tick(raw_t, tick)
        j = i
        reason = level = None
        while j < len(self.ts):
            if self.ts[j] >= flat_np:
                reason, level = "time", self.o[j]
                break
            if j > i:
                if d * (self.o[j] - stop) <= 0:
                    reason, level = "stop_gap", self.o[j]; break
                if d * (self.o[j] - target) >= 0:
                    reason, level = "target_gap", target; break
            lo_hit = self.l[j] <= stop if d == 1 else self.h[j] >= stop
            tg_hit = self.h[j] >= target if d == 1 else self.l[j] <= target
            if lo_hit:
                reason, level = "stop", stop; break
            if tg_hit:
                reason, level = "target", target; break
            j += 1
        if reason is None:                    # only possible on truncated (lookahead-test) data
            return Trade(s["version"], d, pd.Timestamp(s["conf_end"]), pd.Timestamp(self.ts[i], tz="UTC"), op, fill,
                         stop, target, risk, pd.NaT, "open_at_data_end", np.nan, np.nan, np.nan,
                         np.nan, np.nan, np.nan, np.nan, np.nan, day, str(self.sym[i]))
        exit_fill = level - d * slip
        gross = (level - op) * d * pv
        slip_cost = 2 * slip * pv
        comm = cost["commission_round_trip"]
        net = gross - slip_cost - comm
        risk_usd = risk * pv
        return Trade(s["version"], d, pd.Timestamp(s["conf_end"]), pd.Timestamp(self.ts[i], tz="UTC"), op, fill,
                     stop, target, risk, pd.Timestamp(self.ts[j], tz="UTC"), reason, level, exit_fill, gross,
                     slip_cost, comm, net, net / risk_usd, gross / risk_usd, day, str(self.sym[i]))


def trades_frame(trades: list[Trade]) -> pd.DataFrame:
    return pd.DataFrame([asdict(t) for t in trades])
