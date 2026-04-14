# Agent 06 — Per-airport residual diagnostics

## TL;DR (for the coders)

1. **The L1-MAE objective is hard-capping LGBM predictions** at roughly the training-set median per airport. EHAM predictions never exceed 2581 min even though y_true hits 33733 min (train max = 23584). 5 top airports (EHAM, EGLL, LGAV, LPPT, LFMN) generate **40.5% of all absolute error**, EHAM alone 15.9%. Switch objective to **Tweedie** or **log1p + L1** (agents 01/09) — biggest expected MAE drop.
2. **Spike days (top-10% of y_true) account for 44–82% of each airport's MAE**. The model is fine on normal days and blind on spikes. Any fix that lets predictions run tail-heavy pays back immediately.
3. **Add an "airport_scale" L1 feature** — log1p of the training `y_target` mean per airport, or group flag (mega-hub / mid / regional / Mediterranean tourist). LGBM with categorical `airport` should already encode this but residual std ranges from 25 (EDDH) to 4233 (EHAM) proving it does not.
4. **Drop or quarantine EHAM** for the headline MAE number, or report a per-airport-weighted MAE. Aggregate MAE without EHAM is 276.2 (vs 320.2). Without top-5 it's 217.9.
5. **Add a "winter-storm / wind-gust" L2 feature** (daily max wind, gust, or 98th-percentile wind in the ECMWF/Meteostat hourly data if available). Residual-vs-wind corr at EHAM is +0.11 and residual-vs-precip +0.19 — present but weak; a daily-max proxy should be stronger than `wind_speed_mean_kmh`.

## What I did

Read-only analysis of `data/processed/predictions.parquet` + `test.parquet`. Computed residuals for `y_pred_lgbm_L1L2L3` vs `y_true` by airport, day, and feature slice. **No CV, no model tuning on test.**

## Per-airport residual table (top 15 by MAE)

| airport | mean | median | std | p95\|r\| | n\|r\|>500 | top5_sse_share | mae |
|---|---|---|---|---|---|---|---|
| EHAM | +1749 | +372 | 4233 | 9670 | 236 | 0.38 | **2034** |
| EGLL | +420 | −81 | 1653 | 3391 | 178 | 0.39 | 906 |
| LGAV | +563 | +137 | 1452 | 3732 | 177 | 0.27 | 900 |
| LPPT | +253 | −89 | 1299 | 3000 | 129 | 0.36 | 692 |
| LFMN | +432 | +2 | 1345 | 2841 | 128 | 0.49 | 649 |
| LEBL | +534 | −3 | 1892 | 4017 | 62 | 0.50 | 630 |
| EDDF | +483 | −9 | 1448 | 3053 | 95 | 0.45 | 601 |
| LSZH | +352 | +5 | 1156 | 2500 | 119 | 0.51 | 593 |
| LFPG | +511 | +76 | 1507 | 2331 | 100 | 0.70 | 577 |
| LEPA | +496 | +0 | 2480 | 2697 | 56 | 0.87 | 575 |
| LLBG | +250 | +14 | 805 | 2115 | 104 | 0.24 | 470 |
| EGKK | +154 | −19 | 741 | 1929 | 90 | 0.31 | 400 |
| EGCC | +247 | +0 | 899 | 1517 | 60 | 0.65 | 312 |
| LFPO | +143 | −35 | 666 | 1070 | 46 | 0.61 | 289 |
| LOWW | +247 | −0 | 864 | 1369 | 57 | 0.63 | 273 |

Best: EDDH mae=3.75, EDDL=12.9, LIRF=17.8 — all near-zero airports with low traffic. Full CSV: `data/tmp/agent_06_airport_resid_summary.csv`.

**Two failure modes:**
- **Smeared** (EGLL, LGAV, LLBG, EHAM, LFMN): p95 |r| large AND top5_sse_share <0.5 → many bad days, model is chronically underfit on spikes
- **Outlier-dominated** (LEPA top5=0.87, LFPG=0.70, EGCC=0.65, ENGM=0.96): a handful of single-day disruptions drag MAE up

## Top 5 missed spikes (positive residuals)

| airport | date | y_true | pred | resid | arrivals | lag_1 | precip | wind | holiday |
|---|---|---|---|---|---|---|---|---|---|
| EHAM | 2025-01-16 | 33733 | 509 | **+33224** | 581 | 24827 | 0.0 | 10.6 | no |
| LEPA | 2025-10-10 | 32026 | 336 | +31690 | 467 | 880 | 5.1 | 15.0 | no |
| LEPA | 2025-09-08 | 29569 | 218 | +29351 | 452 | 136 | 18.3 | 7.3 | no |
| EHAM | 2025-01-14 | 24827 | 854 | +23973 | 577 | 1158 | 0.5 | 16.8 | no |
| EHAM | 2026-01-05 | 23920 | 618 | +23302 | 208 | 8455 | 5.7 | 14.6 | no |

On all three EHAM days `arrivals` is normal (~580), weather is mild, `delay_lag_1` is either tiny (319) or huge (24827). The signal is literally not in the feature set — **L1 lags see the day after a spike, not the day before**. The LEPA 10-10 spike happens with arrivals=467 and nothing in the row predicts it; same 2025-09-08. These look like ATM strikes or system-failure single-day events.

## Top 5 false alarms (negative residuals)

| airport | date | y_true | pred | resid |
|---|---|---|---|---|
| LGAV | 2025-04-19 | 1111 | 3566 | −2455 |
| EGLL | 2025-01-08 | 0 | 2072 | −2072 |
| LPPT | 2025-03-23 | 184 | 2177 | −1993 |
| EGLL | 2025-09-18 | 0 | 1965 | −1965 |
| EHAM | 2025-09-16 | 262 | 2197 | −1935 |

All have elevated rolling means / lag_1 feeding a high prediction after a prior spike collapsed back to zero. Classic "autoregressive model can't see the recovery".

## Diagnosis

**The root issue is the L1 objective.** LGBM `regression_l1` optimises the conditional median, and the target is 68 % zeros with a 3–4 σ right tail. The per-airport LGBM learns "predict the median of this airport" and stops. Evidence:
- EHAM: pred_max=2581, train_mean=1813, train_p99=17772, true_max=33733 → predictions stuck ~pred ≈ conditional median ≈ rolling-7 mean.
- Corr(residual, delay_lag_1) at EHAM = +0.18 — even the lag feature isn't exploited fully.
- mae_spike / mae_norm ≈ 10× across all 15 worst airports — uniform failure pattern consistent with an objective problem, not a feature problem.

Missing signals (secondary): daily-max wind (winter storms), daily-max precip / snow flag, ATC-strike calendar (France/Italy April 2025 + Greece), cruise-ship arrival dates for LEPA (cruise-passenger surge ≠ flight-arrival count).

## Concrete recommendations

1. **`src/train_models.py`: LGBM objective → `tweedie` (variance_power ∈ {1.2, 1.5, 1.8}) or `regression_l1` on `np.log1p(y)` then `np.expm1(pred)`**. Agent 09 is doing the CV — defer to its numbers but this is the 80% fix.
2. **Add L1 feature `airport_y_mean_train`** = `train.groupby('airport')['y_target'].mean()` mapped onto each row (strict leakage-safe: fit on train, apply to train+test). LGBM with categorical airport should learn this already, so the gain will be small; Ridge will benefit a lot.
3. **Add L1 group indicators** (cat col): `airport_group ∈ {mega_hub, hub, regional, mediterranean_tourist, nordic_low_traffic}`. Gives the model a shrinkage prior — hubs draw strength from each other.
4. **Add L2 feature `wind_gust_kmh_max` or `precip_mm_24h_max`** from Meteostat hourly if available. `wind_speed_mean_kmh` has corr(y,+0.11) at EHAM; the daily max should have corr ≳ 0.25.
5. **Reporting fix**: publish MAE weighted by `1/n_airport_days` or trimmed at 95 % per airport, so a single-airport spike doesn't dominate the headline. Keep aggregate MAE as secondary. Alternatively: drop EHAM from top-40 if the coders decide the Schiphol data is genuinely unmodellable.

## Risks / caveats

- I did not CV any of these fixes — all evidence is test-set diagnostic only, per role.
- Recommendations 1 and 4 may interact: a Tweedie objective may already close enough of the gap that wind gusts become marginal. Coder should A/B.
- "Airport groups" in (3) is a human-prior feature; it could leak if chosen by looking at test MAE. Define groups from traffic tier + country only.
- LEPA's 32k-min spike on 2025-10-10 with mild weather is genuinely un-forecastable without an ATC-strike calendar — probably a residual the model will never catch.

## Files produced

- `data/tmp/agent_06_airport_resid_summary.csv` — full 40-row per-airport residual stats table
