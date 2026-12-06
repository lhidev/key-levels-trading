# Stage 2b: confirmed setup count (no outcomes)

Counts confirmed setups whose confirmation bar closes in the entry window (10:00-15:00 ET, NYSE
trading days, before the flat time), trade dates 2015-01-01 to 2024-12-31, with the D3 date
exclusions applied. **Not applied:** the VIX/Mag 7 filter, the one-position limit and the daily
loss limit. No P&L, win rate or other outcome was computed.
Gate (fixed in config.yaml): FAIL if fewer than 100 distinct confirmation bars across
2015-2024 or fewer than 30 in 2022-2024. Setups of the same version and direction
confirming on one bar count once.

Zones on trade dates in 2015-2024: {"trade_dates": 2516, "zone_days": 27025, "mean_zones_per_trade_date": 10.74, "distinct_zones": 939}

## Version A: gate **PASS**
Distinct confirmation bars 2015-2024: **374** (need >= 100); 2022-2024: **134** (need >= 30).

### Distinct confirmation bars (used for the gate), by year and direction
| year | long | short | total |
|---|---|---|---|
| 2015 | 22 | 23 | 45 |
| 2016 | 31 | 25 | 56 |
| 2017 | 3 | 3 | 6 |
| 2018 | 14 | 10 | 24 |
| 2019 | 35 | 26 | 61 |
| 2020 | 26 | 12 | 38 |
| 2021 | 3 | 7 | 10 |
| 2022 | 25 | 32 | 57 |
| 2023 | 20 | 18 | 38 |
| 2024 | 24 | 15 | 39 |

### Raw confirmed setups, by year and direction
| year | long | short | total |
|---|---|---|---|
| 2015 | 22 | 23 | 45 |
| 2016 | 31 | 25 | 56 |
| 2017 | 3 | 3 | 6 |
| 2018 | 14 | 10 | 24 |
| 2019 | 35 | 26 | 61 |
| 2020 | 28 | 12 | 40 |
| 2021 | 3 | 7 | 10 |
| 2022 | 25 | 32 | 57 |
| 2023 | 20 | 18 | 38 |
| 2024 | 24 | 15 | 39 |

### Funnel 2015-2024 (setups counted by the trade date they started; confirmations by the trade date of the confirmation)
| stage | long | short | total |
|---|---|---|---|
| sweeps (triggers) | 1456 | 1296 | 2752 |
| blocked: overlapping live setup | 380 | 365 | 745 |
| no confirmed swing reference | 0 | 0 | 0 |
| setups started | 1076 | 931 | 2007 |
| cancelled: close_beyond_sweep_extreme | 416 | 413 | 829 |
| cancelled: excluded_date | 1 | 1 | 2 |
| expired: no_confirmation | 216 | 180 | 396 |
| confirmed (all times) | 443 | 337 | 780 |
| confirmed outside entry window: not_nyse_trading_day | 20 | 13 | 33 |
| confirmed outside entry window: outside_10_15 | 218 | 152 | 370 |
| confirmed in entry window (raw) | 205 | 171 | 376 |
| confirmed in entry window (distinct bars) | 203 | 171 | 374 |
| confirmed outside entry window: at_or_after_flat_time | 0 | 1 | 1 |

## Version B: gate **FAIL**
Distinct confirmation bars 2015-2024: **77** (need >= 100); 2022-2024: **17** (need >= 30).

### Distinct confirmation bars (used for the gate), by year and direction
| year | long | short | total |
|---|---|---|---|
| 2015 | 8 | 3 | 11 |
| 2016 | 8 | 7 | 15 |
| 2017 | 2 | 0 | 2 |
| 2018 | 4 | 6 | 10 |
| 2019 | 5 | 6 | 11 |
| 2020 | 6 | 3 | 9 |
| 2021 | 1 | 1 | 2 |
| 2022 | 1 | 7 | 8 |
| 2023 | 3 | 1 | 4 |
| 2024 | 4 | 1 | 5 |

### Raw confirmed setups, by year and direction
| year | long | short | total |
|---|---|---|---|
| 2015 | 8 | 3 | 11 |
| 2016 | 8 | 7 | 15 |
| 2017 | 2 | 0 | 2 |
| 2018 | 4 | 6 | 10 |
| 2019 | 5 | 6 | 11 |
| 2020 | 6 | 3 | 9 |
| 2021 | 1 | 1 | 2 |
| 2022 | 1 | 7 | 8 |
| 2023 | 3 | 1 | 4 |
| 2024 | 4 | 1 | 5 |

### Funnel 2015-2024 (setups counted by the trade date they started; confirmations by the trade date of the confirmation)
| stage | long | short | total |
|---|---|---|---|
| breaks (triggers) | 882 | 877 | 1759 |
| blocked: overlapping live setup | 101 | 102 | 203 |
| setups started | 781 | 775 | 1556 |
| retest sweeps | 284 | 252 | 536 |
| cancelled: close_through_zone | 276 | 306 | 582 |
| cancelled: excluded_date | 2 | 1 | 3 |
| expired: no_confirmation | 90 | 91 | 181 |
| expired: no_sweep | 307 | 310 | 617 |
| confirmed (all times) | 106 | 67 | 173 |
| confirmed outside entry window: not_nyse_trading_day | 5 | 2 | 7 |
| confirmed outside entry window: outside_10_15 | 59 | 30 | 89 |
| confirmed in entry window (raw) | 42 | 35 | 77 |
| confirmed in entry window (distinct bars) | 42 | 35 | 77 |

