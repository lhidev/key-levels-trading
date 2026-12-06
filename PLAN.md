# Stage 1 — Plan, ambiguities, data coverage, cost

Status: **waiting for approval.** Nothing has been bought or downloaded. No strategy code exists yet.
`config.yaml` is a **draft** holding my proposed defaults for the questions below. It will be
finalised from your answers and committed before any data run (stage 2). After that it never
changes to improve results.

---

## 1. Plan

### Architecture (Python 3.13, pandas/numpy, pytest)

```
config.yaml                 every setting; its SHA-256 is the "config hash"
runs.csv                    append-only log of every run on real data
src/klbt/
  data/providers.py         Provider interface: DatabentoProvider, CSVProvider (swappable)
  data/calendar.py          CME + NYSE sessions, holidays, early closes, DST (America/New_York)
  data/futures.py           volume roll, forward adjustment, raw+adjusted 1-min store
  data/bars.py              1H (clock hour) and daily (18:00-17:00 ET trade date) bars
  data/validate.py          gap/coverage checks -> raise and stop, never fill
  levels.py                 daily ATR, pivots, qualification, zone construction
  signals_a.py, signals_b.py  setup state machines (event-driven, one bar at a time)
  filter.py                 Mag 7 / VIX regime filter
  execution.py              1-min fills, stop/target/time exits, costs, daily loss limit
  backtest.py               run one version over one period
  report.py                 stats, bootstrap, random-entry benchmark, cost x2, sensitivity
  charts.py                 stage-3 setup charts (outcomes hidden)
tests/                      lookahead, hand-built cases, reconciliation
```

Design choices that serve honesty:
- **Event-driven core.** The engine walks forward one completed bar at a time and only reads the
  past, so lookahead is structurally hard. The lookahead test still checks it (see section 5).
- **Data checks fail loudly.** Any missing session, open-market hour with no bars, unknown roll
  or missing stock/VIX value at a decision time raises an error with a report. Nothing is filled.
- **Results are reproducible.** Every run records its git commit, config hash, version, period
  and results in `runs.csv`. The runner refuses to start if the working tree is dirty, so the
  logged commit is exactly the code that ran.
- **Keys** come from `DATABENTO_API_KEY` (and similar for other providers). In this cloud
  container the proxy injects the real key, so the variable only holds a placeholder. Keys are never
  logged and never written to disk.
- **MNQ economics on NQ data.** MNQ only listed in May 2019, so signals and prices come from NQ
  (same index, same price), and P&L uses MNQ specs ($2/pt, 0.25 tick).

### Periods
| Use | Dates (by CME trade date) | Trades? |
|---|---|---|
| NQ warm-up | 2013-01-02 – 2014-12-31 | no |
| Build | 2015-01-01 – 2021-12-31 | yes |
| Validation | 2022-01-01 – 2024-12-31 | yes, first run in stage 5 only |
| Final | 2025-01-01 → | **not downloaded** until you ask |

Warm-up length: the largest stress variant needs 300 sessions of pivots, plus ATR(17), plus a
5-6 session qualification window, which is about 330 sessions. Two years (~500 sessions) gives
margin. Stocks and VIX are needed from the last regular session of 2014 onward.

A trade belongs to the period of its entry date. Stage 4 runs with data ending 2021-12-31.
Stage 5 runs through 2024-12-31. Because there is no lookahead, the build-period trades must
come out identical in both runs, and that is checked.

---

## 2. Ambiguities — please answer (my proposed default is in **bold**)

You can reply "accept defaults except Qx, Qy". Each default is already written into the draft
`config.yaml` (or noted there as engine behaviour).

### Data and calendar
- **Q1. Roll rule.** **Download every NQ quarterly outright. Roll at the 18:00 ET open of session D
  when the next contract's total volume in completed session D-1 exceeded the current front's.
  Never roll back.** (Databento's `NQ.v.0` is close to this, but doing it myself makes it testable
  and gives both contracts' prices at the roll.)
- **Q2. Adjustment gap.** **Gap = old close − new close, taken at the latest minute in the final
  60 minutes of session D-1 in which both contracts traded. If there is no such minute, stop.**
  Gaps are multiples of 0.25, so adjusted prices stay on the tick grid. Positions never span a
  roll (flat by 15:55, roll at 18:00), so trade P&L is identical on raw and adjusted prices. Fills
  and stops are recorded in raw prices of the contract held.
- **Q3. CME holiday sessions** (MLK, Presidents, Memorial, July 4, Labor, Thanksgiving). Globex
  opens 18:00 the evening before, halts around 13:00 ET, and CME assigns those trades to the
  next trade date. Options: **(a) follow CME: fold them into the next daily bar**, or (b) treat
  the holiday as its own short daily bar. This changes pivot and ATR values.
- **Q4. Early-close flat time.** On early-close days (day after Thanksgiving, Christmas Eve,
  sometimes July 3), NQ equity futures close at 13:15 ET and stocks close at 13:00 ET.
  "5 minutes before an early close" is either 13:10 (CME) or **12:55 (NYSE)**. I lean NYSE
  because the filter needs live stock prices. Also: **no entry at or after the flat time** (so a
  13:00 confirmation on such a day is skipped).
  Note: both calendar libraries are wrong about CME early closes. `pandas_market_calendars` says
  13:00 for Black Friday 2019, `exchange_calendars` says 17:00 for 2019-07-03, and the real time
  was 13:15. **I'll use NYSE for stock days and early closes, CME for Globex sessions, and check
  both against the actual last-bar times in the data. A mismatch stops the run.**
- **Q5. Missing vs no-trade minutes.** Quiet overnight minutes with no NQ trades legitimately
  have no bar. **Stop the run if: any session in the calendar has no data; any clock hour while
  the market is open has zero bars; or any regular-hours minute (9:30-16:00) is missing for the
  front contract.** I'll produce a gap report.
- **Q6. Stock/VIX value at a decision time T.** **Use the close of the latest 1-min bar ending at
  or before T in today's regular session. If that bar is more than 5 minutes old, it counts as
  missing data and the run stops.** Prices are split-adjusted, not dividend-adjusted, so this is
  price return only.
- **Q7. VIX "prior regular-session close".** **The official 16:15 ET close of the prior trading
  day** (or the closest equivalent printed by the provider, validated against Cboe's free daily
  VIX history). The alternative is 16:00, to match the stocks.
- **Q8. Filter thresholds.** **Strict: Mag 7 mean return > 0 and VIX change < 0 for longs, the
  reverse for shorts. Exactly zero means no trade.** On US stock holidays the filter can't be
  computed, so there are no trades.

### Key levels
- **Q9. ATR formula** (daily and 1H): **Wilder's ATR (RMA of true range)**, or a simple moving
  average of true range?
- **Q10. Pivot ties.** **Pivot high: high strictly above the 3 highs on each side (lows mirrored).
  Any tie means no pivot.** The same rule applies to the 1H 2-bar swings.
- **Q11. Pivot window.** **A pivot is usable once its 3 right bars have closed and its bar lies
  inside the last 250 completed sessions.**
- **Q12. Qualification.** **Use daily ATR(14) as of the pivot bar's close. A pivot high qualifies
  if the lowest low of sessions p+1..p+5 is ≤ pivot high − 1 ATR (lows mirrored). It becomes usable
  at the close of the later of p+3 and the session where the move happened. Levels update only at
  the daily close (17:00 ET) and stay fixed through the next session.**
- **Q13. Zone construction** (deterministic, no overlap). Proposal:
  1. Collect qualifying pivot prices (high of pivot highs, low of pivot lows) and today's daily
     ATR (as of the last completed session).
  2. Among all windows with span ≤ 0.25 ATR holding ≥ 2 unused pivots, pick the one with the
     **most pivots**. Ties go to the narrower span, then the most recent pivot, then the lower
     price. That window becomes a zone: bottom = min pivot price, top = max pivot price.
  3. If the zone is narrower than 0.05 ATR, widen it **symmetrically around its midpoint** to
     0.05 ATR, rounded outward to the tick.
  4. Mark those pivots used. Discard a candidate whose (widened) zone would overlap an existing
     zone, including touching. Repeat until no window has ≥ 2 pivots.

  The alternative is a simple greedy sweep from the lowest price upward. I prefer
  most-pivots-first because it doesn't depend on direction.
- **Q14. Zones during a live setup.** **A setup keeps the zone it started with until it ends,
  even if the next day's rebuild drops or changes that zone.**

### Version A (reversal)
- **Q15. Strictness.** **Sweep = high > zone top (by ≥ 1 tick) and close < zone top. Rule 1 refers
  to the bar just before the sweep bar.** The long mirror uses the zone bottom.
- **Q16. Swing reference.** **The most recent 1H swing low (2/2, strict) whose 2nd right bar has
  closed by the sweep bar's close, of any age, read literally.** If none exists, no setup.
  Confirmation means a close below it in bars sweep+1..sweep+6. The sweep bar's own close
  doesn't count.
- **Q17. Bar counting.** **1H bars cover the full Globex session (including overnight), so the
  6/12/6-bar windows run through the night and across days.** If the confirming close falls
  outside 10:00-15:00 ET, **the setup ends with no trade** (it does not wait for a later bar).

### Version B (breakout)
- **Q18. Break ATR.** **1H ATR(14) as of the break bar's close, including the break bar.**
- **Q19. "Into the zone".** **Sweep bar low < prior bar's low AND low ≤ zone top, close > zone top
  (strict).** A low below the zone bottom still counts.
- **Q20. Sweep timing.** **Only the first sweep within bars break+1..break+12 counts. If it
  doesn't confirm within 6 bars, the setup ends** (a later sweep inside the 12 doesn't restart it).
  "Highest high between break and sweep" **includes both the break and sweep bars.** Rule 4
  (close below zone bottom) applies from break+1 to confirmation.

### Both versions
- **Q21. Overlapping setups.** **One live setup per zone per direction. A new trigger on that
  zone/direction is ignored while one is live. Different zones can have live setups at the same
  time. If several confirm on the same bar, take the earliest sweep (B: earliest break); a tie
  goes to the zone nearest the entry price.** While a position is open, confirmations are skipped,
  not queued.
- **Q22. Stop/target rounding and R.** **The stop is rounded to the tick away from entry. Entry
  fill = 1-min open with 2 ticks of adverse slippage; R = |fill − stop|; target = fill ± 2R, rounded
  to the tick away from entry. If the entry open is at or beyond the stop, skip the trade.** Exits
  are checked from the entry minute onward.
- **Q23. Exit fills.** Stop: stop price, or the bar's open if it gaps through (worse), then −2
  ticks slippage. **Target: the target price even if price gaps beyond it (no favourable gap fill),
  then −2 ticks slippage.** Time exit: **the open of the 15:55 bar** (or the 12:55 bar), or if
  that minute has no bar, the last close before it, −2 ticks. Stop and target in the same minute
  means the stop. Commission is $1.50 per round trip.
- **Q24. Daily loss limit.** **A "loss" is a trade with net P&L < $0 after costs (time exits
  count). After 2 of them, no new entries that day** (day = ET date of entry).
- **Q25. Reported R.** **Net R = net $ P&L / (R points × $2).** Gross R is also shown.

### Report and pass/fail mechanics
- **Q26. Random-entry benchmark.** **For each real trade, pick a random trading day in the same
  period, enter at the same minute of the day, same direction, same stop distance in points,
  with the same 2R target, exits and costs. Repeat 1,000 times. "Beats random" means the actual
  average R is above the 95th percentile of the random averages.** Fixed seed.
- **Q27. Bootstrap.** **10,000 resamples of trades, percentile 95% CI on average net R, fixed seed.**
- **Q28. Sensitivity list.** Proposed: **every numeric setting that defines the setup, stop or
  target** (table below). **Not included:** the 10:00-15:00 window, flat time, daily loss limit,
  contract size, costs (those get the separate ×2 test), and "2+ pivots per zone" (1 pivot isn't a
  zone). Tell me if you want any of those included.

  Rounding: compute ±20% and round to the nearest whole number. If that equals the base value,
  move one step further out.

  | Setting | Base | −20% | +20% | Used by |
  |---|---|---|---|---|
  | daily pivot bars each side | 3 | 2 | 4 | A, B |
  | pivot lookback (sessions) | 250 | 200 | 300 | A, B |
  | qualification move (× daily ATR) | 1.0 | 0.8 | 1.2 | A, B |
  | qualification window (sessions) | 5 | 4 | 6 | A, B |
  | daily ATR period | 14 | 11 | 17 | A, B |
  | zone max span (× daily ATR) | 0.25 | 0.20 | 0.30 | A, B |
  | zone min width (× daily ATR) | 0.05 | 0.04 | 0.06 | A, B |
  | 1H ATR period | 14 | 11 | 17 | A, B |
  | stop buffer (× 1H ATR) | 0.10 | 0.08 | 0.12 | A, B |
  | target (R) | 2.0 | 1.6 | 2.4 | A, B |
  | A confirm window (bars) | 6 | 5 | 7 | A |
  | A swing bars each side | 2 | 1 | 3 | A |
  | B break distance (× 1H ATR) | 0.25 | 0.20 | 0.30 | B |
  | B sweep window (bars) | 12 | 10 | 14 | B |
  | B confirm window (bars) | 6 | 5 | 7 | B |

  This gives 24 variants for A and 26 for B. The 80% rule means at least 20/24 (A) and 21/26 (B)
  must be net profitable in validation.
- **Q29. Point-in-time top 7.** I haven't found an affordable source of historical Nasdaq-100
  weights or market caps. **Default: report "not available" and skip it, unless you supply a file
  (date → 7 tickers) or approve buying one.** This also needs intraday data for every ticker that
  was ever in the top 7 (e.g. INTC, CSCO, CMCSA, PEP, AVGO, COST, ADBE), which adds cost.

---

## 3. Data coverage by symbol

| Symbol | Needed | Provider | Coverage | Notes |
|---|---|---|---|---|
| NQ (all quarterly outrights), ohlcv-1m | 2013-01 – 2024-12 | Databento GLBX.MDP3 | Dataset starts 2010-06-06 ✅ | Raw, unadjusted. I build the roll myself. |
| VIX index, 1-min | 2014-12-31 – 2024-12 | **Not on Databento** (no index data; CFE VX futures are a different series) | — | See options below |
| AAPL, MSFT, GOOGL, AMZN, NVDA, META/FB, TSLA, 1-min split-adjusted | 2014-12-31 – 2024-12 | Databento XNAS.ITCH | **Starts 2018-05-01 ❌**, and prices are not split-adjusted | Doesn't cover 2015-2018 |

Options for VIX and stocks (not verified from here; the container can't reach these sites):
- **FirstRate Data**: lists VIX 1-min from 2008-01-02 and sells split-adjusted 1-min stock data
  going back further. One-time purchase delivered as CSV, so it fits the CSV importer. One
  vendor for all 8 series. **My recommendation**, after you check the price and confirm its VIX
  bars include the 16:15 close.
- **Massive (formerly Polygon) Indices**: minute aggregates start 2023-02-14. **Too short for VIX.**
  Its stocks plans have adjusted minute bars, but the history depth depends on the tier (2015
  is ~12 years back, so likely the top tier).
- **Cboe DataShop**: official VIX intraday, sold à la carte. Probably the most expensive option.
- Databento XNAS.ITCH plus its adjustment-factor data would only cover 2018-05 onward, so it
  can't be the only source.

Ticker handling: META traded as FB until 2022-06-09, so both symbols are mapped to one series.
GOOGL (class A) has existed since 2014-04, so it covers the whole test.

Every series gets a coverage check before use (sessions present, RTH minutes present, prior
close available for every trading day 2015-2024). A gap stops the run, and I report it to you.

---

## 4. Cost quote

**Databento, exact, from the free `metadata.get_cost` call (2026-12-06). Nothing bought.**
Their GLBX historical rate for ohlcv-1m is $70/GB.

| Request (2013-01-01 to 2025-01-01, end exclusive) | Records | Billable | Cost |
|---|---|---|---|
| NQ.FUT parent, ohlcv-1m (all NQ contracts incl. spreads) | 5,460,744 | 0.306 GB | **$19.94** |
| NQ.FUT parent, definition (expiries, for the roll) | 103,744 | 0.054 GB | **$0.09** |
| **Total for the NQ plan** | | | **≈ $20.03** |
| (for reference) NQ.v.0 continuous only | 4,094,774 | 0.229 GB | $14.95 |
| (for reference) XNAS.ITCH 7 stocks, 2018-05 → 2024 only | 8,436,748 | 0.472 GB | $5.28 |

Coverage confirmed via `metadata.get_dataset_range`: GLBX.MDP3 ohlcv-1m from 2010-06-06 ✅;
XNAS.ITCH from 2018-05-01 only ❌ (2015-2018 missing, prices not split-adjusted).
Databento has no VIX index data. XCBF.PITCH is CFE VIX *futures*, a different series, and won't
be used as a substitute.

- **VIX + 7 stocks (FirstRate or similar):** price not verified. Please check the vendor's page,
  or allow the container to reach it.
- **Point-in-time top 7:** not quoted (see Q29).

---

## 5. Tests (stage 2)

- **Lookahead:** run the full period once. Then cut the input data at ≥ 200 random timestamps
  (fixed seed, including mid-hour, session boundaries, roll days and DST days) and rerun on the
  truncated data. Every zone set, setup state change, confirmation, entry, stop and target with a
  decision time ≤ the cut must match the full run exactly.
- **Hand-built cases** on small synthetic bar sets: pivots (including ties and the 250-session
  edge), qualification timing, zone merging/min width/no overlap, A sweep/confirm/cancel/expiry,
  B break/sweep/confirm/cancel/expiry, filter (each of the 4 quadrants plus zeros), roll and
  forward adjustment (past prices unchanged), DST switch days (1H bars and the 10:00-15:00 window
  in ET), gap through stop, same-minute stop+target, 15:55 and early-close flat, the daily loss
  limit, one position at a time.
- **Reconciliation:** for every trade, gross points × $2 − commission − slippage = net. The sum of
  trade nets equals the equity curve's end value and every reported total.

---

## 6. Stages
1. **This document** ← you are here
2. Data pipeline, engine, passing tests (after your answers and the data purchase)
3. Charts of 30 random build-period setups, outcomes hidden
4. Build-period report
5. Validation report + PASS/FAIL per version
6. Final period: only if one version passes **and** you ask

---

## 7. Databento purchase record (approved 2026-12-06, limit $21)

Re-quoted just before submitting: ohlcv-1m $19.9360 (5,460,744 records) + definition $0.0854
(103,744 records) = **$20.0214**. Batch download (not streaming), DBN + zstd, one file per job.
Window: `2013-01-01T00:00:00Z` to `2024-12-31T22:00:00Z` (end exclusive, = 17:00 ET close of the
last 2024 session, so no 2025 session is included).

| Job ID | Schema | Symbols | Submitted (UTC) |
|---|---|---|---|
| `GLBX-20261206-GQ8ET6LBN8` | ohlcv-1m | NQ.FUT (parent) | 2026-12-06 21:44:20 |
| `GLBX-20261206-4HNDKT5YUT` | definition | NQ.FUT (parent) | 2026-12-06 21:44:22 |

Re-download for free (until about 30 days after the job finishes): `python -m klbt.data.fetch_databento --download-only`,
or the Databento portal → Download center. **Never resubmit these jobs**; the fetch script checks
existing jobs and refuses to submit a duplicate.
