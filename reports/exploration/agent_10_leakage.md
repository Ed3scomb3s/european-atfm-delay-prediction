# Agent 10 — CV protocol & leakage audit

## TL;DR (for the coders)

**No leakage found.** All 5 structural checks on L1/L2/L3/master pass bit-for-bit,
and the 7-day embargo CV protocol changes aggregate MAE by only **+0.22 %** vs the
standard protocol — far below the 2 % "hidden leakage" trigger. **Keep the current
`TimeSeriesSplit(n_splits=5)` CV.** No code fix required in `src/`; the fail-loud
regression guards already in `build_l1_history.py`, `build_l2_weather.py`,
`build_l3_network.py`, and `assemble_master.py` are doing their job.

## Part 1 — pipeline leakage audit

All five hand-recompute / structural checks executed on `data/processed/train.parquet`
and `data/interim/l1_clean.parquet`:

| # | Check | Method | Result |
|---|-------|--------|--------|
| 1 | EDDF 2023-06-15 `delay_lag_1` | recompute `y[t-1]` from `l1_clean` | match (diff 0.0) |
| 1 | EDDF 2023-06-15 `delay_roll7_mean` | recompute `mean(y[2023-06-08..14])` | match (diff 0.0) |
| 1 | EDDF 2023-06-15 `delay_roll28_mean` | recompute `mean(y[2023-05-18..06-14])` | match (diff 0.0) |
| 1 | EDDF 2023-06-15 `upstream_delay_exposure` | recompute `Σ(n_flights_{O→EDDF, 2023-06} · y_O[2023-06-14]) / Σ n_flights` | match to 1e-12 |
| 2 | `y_target = y.shift(-1)` per airport | spot-check 3 dates at EDDF | `y_target[t] == y[t+1]` ✓ |
| 3 | `Y_TARGET_HIGH_THRESHOLD = 161.25` computed on training rows only | recompute `train.y_target.quantile(0.75)` = 161.25; `train+test` quantile = 184.25 (differs) | train-only ✓, class balance train = 0.2500, test = 0.2878 |
| 4 | L2 `weather_imputed` ffill respects airport boundaries | zero imputed rows sit on airport-first-row boundary; `build_l2_weather.forward_fill_short_gaps` uses `run_break = is_na.ne(is_na.shift()) \| airport_changes` AND `groupby('airport').ffill()` — double isolation | clean ✓ |
| 5 | L3 `upstream_delay_exposure` uses `y.shift(1)` before matmul | `D_shifted[0] = 0, D_shifted[1:] = D[:-1]`; first calendar day (2022-01-01) has all-zero upstream/downstream exposure | clean ✓ |

All `src/build_l1_history.py` rolling/lag features use `.shift(1).rolling(...)` — verified
at lines 206–209. `assemble_master.verify_feature_contract` already runs a 3-sample
`delay_lag_1[t] == y[t-1]` audit on every rerun. The pipeline is tight.

## Part 2 — sibling proposal review

Reviewed every sibling file that existed in `reports/exploration/` or `data/tmp/`.
Searched for the classic leak patterns: unshifted `transform`, target-informed
normalisation, cluster/PCA fit on train+test, rolling without prior shift, cross-group
ffill, same-day target-derived interactions.

| Agent | Source reviewed | Leakage found | Notes |
|-------|-----------------|---------------|-------|
| 01 objective | `data/tmp/agent_01_objective_cv.py` + `reports/exploration/agent_01_objective.md` | none | pure objective swap on existing features; `log1p/expm1` applied per-fold correctly |
| 02 interactions | `data/tmp/agent_02_run_interactions.py` | none | all 15 interactions multiply already-shifted L1/L2/L3 columns or calendar flags; `is_hub` is a static airport set |
| 03 momentum | `data/tmp/agent_03_momentum_cv.py` | none | EWMs use explicit `g_y.shift(1).ewm(...)`, others are arithmetic on existing shifted columns; has its own EDDF 2023-06-15 hand-check |
| 04 weather | `reports/exploration/agent_04_weather_cv.py` | none | threshold flags are same-day weather (weather is exogenous by design — already how L2 works); `diff(1).shift(1)` uses t-2→t-1; KMeans regime is fit per fold on training slice with train-median imputation |
| 05 network | `reports/exploration/agent_05_network_cv.py` | none | 2-hop uses `D_shift2` (t-2), hub-filtered uses `D_shift1` (t-1), decay3 uses existing shifted column; `upstream_spike_p95` percentile is re-fit per fold on train slice only |
| 06 residuals | `reports/exploration/agent_06_residuals.md` | none (test-set diagnostic only) | read-only on `predictions.parquet`; proposed `airport_y_mean_train` feature must be fit on train only (they flagged this themselves); "airport groups" feature must be defined from traffic tier + country, not test MAE — they flagged this too |
| 07 calendar | `data/tmp/agent_07_calendar_cv.py` | none | Easter, school windows, Ramadan, strike dates all hand-coded from external calendars; `days_since/to_holiday` reads the existing `is_holiday` (country+date, target-independent) |
| 08 Optuna MAE | `data/tmp/agent_08_optuna_mae.py` | none | pure hyperparameter tuning on existing features; note: TPE samples over 150 trials with MedianPruner — standard CV-overfit risk, not leakage |
| 09 Optuna Tweedie | `data/tmp/agent_09_optuna_tweedie.py` | none | same as 08 with Tweedie objective; `y.min() >= 0` asserted |
| 10 (self) | — | — | — |

Every sibling reviewed. No leakage in any proposal. Three soft concerns flagged for coders (not leakage, but CV-overfit / reporting hygiene): (a) agents 08/09 tune on TimeSeriesSplit so the reported best MAE is optimistically biased vs held-out 2025; coders should retrain at the chosen params and evaluate on `test.parquet` only once; (b) the `airport_y_mean_train` feature in agent 06 must be computed from `train.parquet` and mapped to both splits — not from the union; (c) agent 06's "airport groups" must be defined from traffic tier / country, never from test residuals.

## Part 3 — stricter CV vs standard

Same LGBM recipe as `src/train_models.py` (`regression_l1`, 2000 trees, lr=0.03,
num_leaves=63, early stop 100) on L1+L2+L3, 5 folds. Embargo drops the last
`7 × 40 = 280` rows from each training fold before fitting.

| fold | protocol | n_train | MAE | RMSE | R² | best_iter |
|---|---|---:|---:|---:|---:|---:|
| 0 | standard  |  7120 | 220.189 |  868.908 | 0.103 |  119 |
| 0 | embargo7d |  6840 | 219.816 |  865.368 | 0.110 |  144 |
| 1 | standard  | 14240 | 312.395 | 1072.447 | 0.142 |  730 |
| 1 | embargo7d | 13960 | 317.063 | 1085.776 | 0.120 |  588 |
| 2 | standard  | 21360 | 311.631 | 1151.596 | 0.128 |  121 |
| 2 | embargo7d | 21080 | 311.728 | 1138.866 | 0.148 |  572 |
| 3 | standard  | 28480 | 271.588 |  877.210 | 0.236 | 1281 |
| 3 | embargo7d | 28200 | 269.335 |  873.755 | 0.242 |  918 |
| 4 | standard  | 35600 | 396.355 | 1483.348 | 0.129 |  728 |
| 4 | embargo7d | 35320 | 397.573 | 1484.775 | 0.127 |  709 |
| **mean** | **standard**  | — | **302.43** | **1090.70** | **0.1475** | — |
| **mean** | **embargo7d** | — | **303.10** | **1089.71** | **0.1494** | — |

**MAE Δ = +0.22 %** (embargo vs standard). Threshold for "hidden leakage" was 2 %; we are an order of magnitude below it. The tiny +0.67 min MAE shift is within per-fold noise (per-fold MAE std ≈ 65 min from Agent 01).

## Recommendation: keep current CV

`TimeSeriesSplit(n_splits=5)` on `(date, airport)`-sorted rows is sufficient for this
pipeline. The target is `y.shift(-1)` per airport, every rolling/lag uses `shift(1)`
before `rolling()`, the training-window threshold is train-only, L2 ffill is
group-isolated, and L3 exposure is explicitly pre-shifted. The embargo experiment
confirms there is no label-leakage escaping the fold boundary. A 1-day (let alone
7-day) embargo is not needed.

## Concrete fixes for existing code

**None required** for leakage. Two optional defensive additions the coders may
consider but are not worth a rerun alone:

1. `src/train_models.py` line 171 — add a `max_train_size` argument or a 7-day
   embargo cushion only if a future feature reaches back more than 1 day (e.g.
   `delay_lag_7` is fine because the target uses `shift(-1)`, so lag 7 sits at
   t-6 relative to the target — still strictly < t+1).
2. `src/assemble_master.py verify_feature_contract` line 297 — bump the leakage
   spot-check from `n=3` random rows to `n=40` (one per airport, same-day). Costs
   nothing and makes the guard strictly stronger.

Neither of these is a bug fix; the pipeline is leakage-clean as shipped.

## Files produced

- `reports/exploration/agent_10_leakage.md` (this file)
- no scratch parquets written
