# Agent 07 — calendar / seasonality

## TL;DR (≤3 sentences for the coders)
Under the current MAE-regression LGBM recipe the **existing four calendar features (`dow`, `month`, `is_weekend`, `is_holiday`) already saturate the calendar signal**: across 15 single-feature candidates the biggest reliable delta is ≈0.6 min (noise-dominated, fold std ≈ 66 min) and a seven-feature combo comes back to Δ = +0.02 min vs baseline. **Do not ship any new calendar features on their own** — if you add something, ship only `days_to_holiday` (capped at 60, per-airport) and `is_spring_shoulder` as cheap insurance for the tail, and revisit once Agent 01's log1p / Tweedie objective or Agent 08's hyperparameter tuning lands.

## What I tried
Added one candidate at a time on top of the L1-only feature set, same recipe as `src/train_models.py` (5-fold `TimeSeriesSplit` on rows sorted by `(date, airport)`, `LGBMRegressor(objective='regression_l1', n_estimators=2000, lr=0.03, num_leaves=63, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, reg_lambda=1, random_state=42)`, early stopping 100 on fold-val L1). Candidates:
- Smooth seasonality: `doy_sin`, `doy_cos`
- Per-country school-holiday flag (hand-coded windows in `data/tmp/agent_07_calendar_cv.py`, covers all 20 country codes in `airport_list.csv`)
- LTFM Ramadan flag (4 windows given in the prompt)
- FR national ATC strike days (Jan–Jun 2023 pension reform wave, 18 dates)
- Easter weekend (Good Fri → Easter Mon via Meeus algorithm, spanning every year present)
- `is_summer_peak` (month ∈ {7,8}), `is_spring_shoulder`, `is_autumn_shoulder`
- `day_of_month`, `is_month_start` (≤5), `is_month_end` (≥26)
- `days_since_holiday`, `days_to_holiday` per-airport (clipped at 60, sees the existing `is_holiday`)
- The composite "all negative-delta winners" set

Scratch script + result CSV + full log live in `data/tmp/agent_07_calendar_cv.py`, `data/tmp/agent_07_calendar_results.csv`, `data/tmp/agent_07_cv.log`.

## Evidence (CV mean ± std over 5 folds)

L1 baseline: **MAE 301.960, std 65.68** (fold MAEs [218.0, 313.5, 310.0, 271.2, 397.1]).

| Candidate added             | mean MAE | fold std | Δ vs baseline |
|-----------------------------|---------:|---------:|--------------:|
| `days_to_holiday`           | 301.351  | 65.69    | **−0.608**    |
| `is_spring_shoulder`        | 301.375  | 66.57    | **−0.585**    |
| `day_of_month`              | 301.574  | 66.21    | −0.386        |
| `is_month_start`            | 301.716  | 66.78    | −0.244        |
| `is_school_holiday`         | 301.754  | 67.13    | −0.206        |
| `is_ramadan_ltfm`           | 301.897  | 65.72    | −0.063        |
| `is_summer_peak`            | 301.905  | 65.93    | −0.054        |
| `is_fr_strike`              | 301.987  | 65.88    | +0.027        |
| `is_easter_weekend`         | 302.023  | 65.98    | +0.063        |
| `is_month_end`              | 302.289  | 65.76    | +0.330        |
| `days_since_holiday`        | 302.463  | 65.94    | +0.503        |
| `is_autumn_shoulder`        | 302.707  | 66.93    | +0.747        |
| `doy_sin + doy_cos`         | 302.965  | 65.82    | +1.005        |
| `days_to + days_since_hol.` | 303.129  | 65.91    | +1.169        |
| **all 7 winners combined**  | 301.982  | 66.11    | **+0.023**    |

The fold-to-fold std of the L1 baseline alone is ~66 min; every delta here is **two orders of magnitude smaller** than fold noise. The "all winners" combo regressing to ~baseline confirms the negative deltas aren't additive and are most likely within-noise wins — i.e. the existing `month`/`dow`/`is_holiday` + 28-day rolling means already encode almost everything these features can see.

## Concrete recommendations for the coders
1. **Default: ship nothing new.** The honest read is that calendar is saturated; put the effort into objective (Agent 01), hyperparameters (Agent 08/09), or weather/network layers instead.
2. **Optional low-risk add (`src/build_l1_history.py`, inside `add_calendar_features`)** — `days_to_holiday` as an L1 feature:
   ```python
   df = df.sort_values(['airport','date']).reset_index(drop=True)
   def _next_hol_days(g):
       is_h = g['is_holiday'].to_numpy()
       dates = g['date'].to_numpy().astype('datetime64[D]')
       out = np.full(len(g), 60, dtype=np.int32)
       next_hol = None
       for i in range(len(g)-1, -1, -1):
           if is_h[i]:
               next_hol = dates[i]; out[i] = 0
           elif next_hol is not None:
               out[i] = min(60, int((next_hol - dates[i]) / np.timedelta64(1,'D')))
       return pd.Series(out, index=g.index)
   df['days_to_holiday'] = df.groupby('airport', group_keys=False).apply(_next_hol_days)
   ```
   Add `"days_to_holiday"` to `feature_columns.json["L1"]`. Leakage-free (forward sweep on deterministic calendar). Do **not** add `days_since_holiday` — it regressed by +0.5 min alone and the pair lost +1.2.
3. **Optional: `is_spring_shoulder`** = `((month==4) & (day>=15)) | (month==5)` as a plain boolean in the same function. Same L1 assignment.
4. **Drop / skip everything else in this sweep.** `doy_sin/cos` is outright harmful (+1.0), `is_autumn_shoulder` and `is_month_end` both hurt by 0.3–0.7. `is_fr_strike` and `is_easter_weekend` are noise. `is_school_holiday`, `is_ramadan_ltfm`, `is_summer_peak` are all duplicated by `month` + the existing 28-day rollings.
5. **Re-run this sweep after Agent 01 / Agent 08 land.** A different loss (log1p / Tweedie) or tuned tree depth may uncover real calendar lift that the current median-fitting `regression_l1` objective collapses.

## Risks / caveats / overfitting concerns
- **Sparse-flag overfitting:** `is_ramadan_ltfm` has only 90 positive rows / 42 720 (0.21 %), `is_fr_strike` 54 (0.13 %), `is_easter_weekend` 480 (1.1 %). Any of these can look like a fold-level win purely because one of the 5 CV validation slices happens to contain one of the few positive rows. I explicitly **did not** recommend Ramadan / FR-strike flags — their observed deltas (−0.06, +0.03) are well inside fold noise and the tree would be fitting on ~10 positive rows per fold in the worst case. If a future coder insists on Ramadan, gate it behind `min_child_samples ≥ 50` (already in the recipe) and monitor SHAP on the test 2025 Ramadan window specifically.
- **Aggregate-MAE blindness:** every delta here is in the noise floor of a 68 %-zero target. Calendar features are most likely to help **severe-day** MAE / classifier AUC on the rare spike days, which this aggregate-MAE protocol cannot see. Agent 06's per-airport diagnostics and Agent 08's Tweedie-objective runs should re-check `days_to_holiday` on the stratified top-5 % slice before we drop it entirely.
- **`doy_sin/cos` hurting is unusual** and suggests LGBM is partitioning smoothly enough on `month` that adding two mildly correlated continuous features just steals split budget from the lag features — another signal that the calendar well is dry under the current objective.
- **Test set (2025) untouched.** All 16 CV runs are on `data/processed/train.parquet` only. School-holiday windows and Ramadan dates are deterministic from the calendar → zero leakage risk.

## Files produced
- `data/tmp/agent_07_calendar_cv.py` — CV sweep script, contains the school-holiday dict, Ramadan list, French strike list, Easter algorithm and feature builders
- `data/tmp/agent_07_calendar_results.csv` — one row per candidate
- `data/tmp/agent_07_cv.log` — full stdout log
