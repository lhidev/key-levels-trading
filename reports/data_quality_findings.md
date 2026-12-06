# NQ data quality: findings and decisions needed (stage 2a, part 1)

Source: Databento batch jobs `GLBX-20261206-GQ8ET6LBN8` (ohlcv-1m) and `GLBX-20261206-4HNDKT5YUT`
(definition). All SHA-256 checksums matched Databento's manifest. 5,460,744 rows, all instruments.
Generated tables: `reports/data_quality.md` and `reports/data_quality/*.csv`. **Nothing was filled,
dropped or corrected.**

The generated report used a 17:00 ET trade-date boundary for every year. That boundary is wrong
before 2015-09-18 (see finding 2), and as a result the generated "missing sessions" table lists
only 3 of the 6 missing sessions. The corrected facts are below.

## Clean
- Duplicates: 0 duplicate (instrument, minute) rows, 0 exact duplicates.
- Bad prices: 0 NaN, 0 non-positive, 0 OHLC inconsistencies, 0 off-tick prices, 0 zero-volume bars.
- Rolls: 48, all by the volume rule, none forced by expiry. Table: `reports/data_quality/rolls.csv`.
- Final period: last bar 2024-12-31 16:59 ET. Nothing from 2025 was downloaded.
- Early closes: on 25 of the 26 NYSE early-close days the last NQ bar ends at 13:15 ET, matching
  CME rules. The other day ends at 13:16 because of a print stamped 13:15. The calendar library
  says 13:00 on all 26, so it is wrong as expected, and the engine will not use it for closes.

## Bug found and fixed
CME raw symbols use a one-digit year (`NQZ5` is both Dec 2015 and Dec 2025), so contracts ten
years apart were merged. Contracts are now named by expiry year (`NQZ2015`), with a test. Two build
attempts crashed before finishing, on this bug and on a report-formatting bug. Neither produced
results or a runs.csv row. The completed build is logged.

## Finding 1: vendor gaps in the warm-up period (Databento has zero trades)
Free record counts confirm Databento has **no trades** in these windows, so the problem is the
vendor's history, not a truncated download. Databento does have `statistics` records (settlement
prices and similar) for some of these days. Using them would be a substitution, so I haven't.

| Missing | Effect |
|---|---|
| 2013-01-02, 18:00 (Jan 1) to 06:00 ET | first session starts at 06:00 |
| 2013-12-26 and 2014-01-02, 18:00 to 06:00 ET | sessions start at 06:00 |
| 2013-2014 CME holiday sessions (MLK, Presidents, Memorial, July 4, Labor, Thanksgiving) | no bars; the calendar expected trading. These fold into the next day anyway (Q3). |
| **2014-06-12, 2014-06-13** | whole sessions missing |
| **2014-09-23, 2014-09-24, 2014-09-25**, plus 2014-09-26 before 07:22 ET | whole sessions missing |
| **2014-12-31** | whole session missing (last warm-up day) |
| 2014-08-24 Sunday open | starts 22:00 instead of 18:00 |

All of these fall in the warm-up period (no trades). But early-2015 levels use the last 250
sessions, which covers all of 2014, so these gaps affect pivots and ATR until about January 2016.

## Finding 2: until 2015-09-18 the session ended at 17:15 ET, not 17:00
Through trade date 2015-09-18, NQ traded until 17:15 ET (16:15 CT). There are about 9,000
1-minute bars at 17:00-17:14 ET. With a 17:00 boundary they are wrongly placed in the *next* trade
date. After the change, 39 stray single prints (1-5 contracts) stamped 17:00 ET also occur,
mostly May-Aug 2018. Each of those currently becomes a fake one-minute "1H bar" in the next session.

## Finding 3: gaps inside the build/validation period (2015-2024)
| When (ET) | Open minutes with no bars | Likely cause (not verified) |
|---|---|---|
| 2015-06-30 17:15 to 20:45 | 165 | late open / exchange or vendor outage |
| 2018-04-29 Sunday open 18:00 to 18:30 | 30 | late open |
| 2019-02-26 19:41 to 22:45 | 184 | outage |
| 2020-03-16 overnight, several gaps (01:28-02:48, 05:17-06:07, 07:48-09:01, ...) | about 270 | futures locked limit-down (genuine market state) |
| 2020-06-30 18:00 to 20:00 | 120 | late open / outage |
| 2020-03-09, 03-12, 03-16, 03-18: 13-14 missing RTH minutes each | | market-wide circuit-breaker halts (genuine) |
| 2013-12-13 13:48 and 2014-06-16 14:43 (one RTH minute each) | 1 | no trade or vendor glitch (warm-up) |

The CME 16:15-16:30 ET daily halt shows up as expected until 2021-06-25. That's normal.
