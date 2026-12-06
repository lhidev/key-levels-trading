# Known limitations (documented, not corrected)

These are recorded so every later report can be read with them in mind. None of them was changed
to improve results, and config.yaml stays frozen.

1. **2018-06-08 roll gap (NQM2018 -> NQU2018).** Under the approved Q2 rule (latest common minute
   in the last 60 minutes of actual trading), the gap is measured on stray 1-lot prints stamped
   17:00 ET in both contracts: **-23.75**, versus **-25.75** at 16:59 under the earlier 17:00
   boundary. All adjusted prices after that roll differ by a constant 2.00 points from the
   earlier measurement. Patterns within a contract and trade P&L (raw prices) are unaffected.
   Only the adjusted price jump across that one roll is 2 points different. Left as is.
2. **Vendor gaps in the warm-up period.** Databento has no trades for 2014-06-12, 2014-06-13,
   2014-09-23, 2014-09-24, 2014-09-25 and 2014-12-31, plus partial sessions (see
   `data_quality_findings.md`). Used as-is (D2 a). Levels until about January 2016 are computed
   over a series missing these days. Later performance reports also show the build period
   without 2015 as a sensitivity check only.
3. **Four excluded trade dates** (2015-07-01, 2018-04-30, 2019-02-27, 2020-07-01) for overnight
   gaps whose cause (exchange or vendor) is not verified.
4. **Mag 7 hindsight.** The filter uses today's Mag 7 for all of 2015-2024. Point-in-time
   Nasdaq-100 constituents were not available, so the point-in-time repeat is not done (Q29).
5. **MNQ economics on NQ prices.** MNQ listed in May 2019, so earlier trades assume MNQ costs and
   point value on NQ prices.
6. **Market-holiday sessions.** Confirmations on CME sessions when NYSE is closed (e.g. MLK Monday)
   are outside the entry window, since the mandatory filter cannot be computed. Count at stage 2b:
   33 for Version A.
7. **Version B** was closed as FAIL at stage 2b (77 distinct setups 2015-2024, 17 in 2022-2024).
   Its code is kept but it is excluded from all later runs.
