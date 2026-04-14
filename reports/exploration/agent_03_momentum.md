# Agent 03 — momentum / trend feature engineering

## TL;DR (≤3 sentences for the coders)

Add **one** L1 feature, `delay_vol_ratio = delay_roll7_std / (delay_roll7_mean + 1)`: it drops mean CV MAE by **−2.59 min** (301.96 → 299.37), improves every single fold, and dominates every multi-feature combo we tried. Second-tier optional adds are `delay_diff_1_2` (−0.91), `delay_z_score_roll28` (−0.77), and `delay_lag_avg_2` (−0.71) — all L1 — but **combining them with vol_ratio hurts** (stacking dilutes the split budget and re-introduces collinearity with existing lags), so the coders should ship `delay_vol_ratio` alone unless Agent 08's Optuna tuning says otherwise. Do **not** ship `delay_regime_shift` (Δ = +0.08) or `arr_trend_1_7` (Δ = −0.35, within noise).

## What I tried

- Replicated `src/train_models.py`'s CV recipe exactly: `train.parquet`, sort by `(date, airport)`, `TimeSeriesSplit(n_splits=5)`, `LGBMRegressor(**LGBM_PARAMS)` with `regression_l1` + `early_stopping(100)`, `airport` as `pd.Categorical`. Baseline = the exact L1 feature list in `data/processed/feature_columns.json`.
- One-at-a-time CV delta for all 10 mandated candidates, computed leakage-safely from either (a) existing shift(1)-rolling columns in `train.parquet` or (b) explicit `groupby('airport')['y'].transform(lambda s: s.shift(1).ewm(...).mean())` for the two EWMs.
- Manual leakage audit on EDDF 2023-06-15 — see audit section below.
- Follow-up combo run (`+vol+diff12`, `+vol+diff12+z28`, `+top5`, `all-10`) to check whether features compound.

## Evidence

**One-at-a-time CV (5-fold, baseline L1 = 19 features, 42 720 rows):**

| Candidate                              | MAE (mean) | MAE (std) | Δ vs baseline |
|----------------------------------------|-----------:|----------:|--------------:|
| _(baseline L1)_                        | **301.960** |    58.749 |         0.000 |
| `delay_vol_ratio`                      | **299.374** |    58.967 |    **−2.586** |
| `delay_diff_1_2`                       |    301.052 |    58.854 |        −0.908 |
| `delay_z_score_roll28`                 |    301.194 |    58.956 |        −0.766 |
| `delay_lag_avg_2`                      |    301.249 |    58.714 |        −0.710 |
| `delay_ewm_alpha_0_5`                  |    301.477 |    58.826 |        −0.483 |
| `delay_ewm_alpha_0_3`                  |    301.509 |    58.434 |        −0.451 |
| `delay_abs_trend_1_7`                  |    301.608 |    59.057 |        −0.352 |
| `arr_trend_1_7`                        |    301.609 |    58.925 |        −0.351 |
| `delay_rel_lag_1`                      |    301.710 |    58.996 |        −0.250 |
| `delay_regime_shift`                   |    302.037 |    59.405 |       **+0.077** |
| _all 10 together_                      |    300.999 |    59.539 |        −0.961 |

**Combo run (builds on the winner):**

| Feature set                                           | MAE (mean) | Δ     |
|-------------------------------------------------------|-----------:|------:|
| baseline L1                                           |    301.960 |  0.00 |
| **+ vol_ratio**                                       | **299.374** | **−2.59** |
| + vol_ratio + diff_1_2                                |    299.889 | −2.07 |
| + vol_ratio + diff_1_2 + z_score_roll28               |    300.072 | −1.89 |
| + vol_ratio + diff_1_2 + z_score_roll28 + lag_avg_2   |    299.765 | −2.19 |
| + top-5                                               |    300.448 | −1.51 |

**Per-fold MAE with `delay_vol_ratio` vs baseline:** [217.81, 310.26, 306.97, 265.47, 396.36] vs [217.98, 313.54, 310.00, 271.15, 397.12]. **All 5 folds improve** — deltas [−0.17, −3.28, −3.03, −5.68, −0.76]. The direction is monotonic; the gain is not fold-luck.

## Layer assignment

All candidates are **L1** (they are pure derivatives of existing L1 columns), so they propagate to all three models and preserve the L1 / L1+L2 / L1+L2+L3 layering contract in §4 of the brief.

## Concrete code change

In **`src/build_l1_history.py`**, inside `add_lag_rolling_target`, after the existing rolling loop (current line 209), add:

```python
    # Momentum features (L1). All inputs already strictly use y[<t] because
    # delay_lag_1 is .shift(1) and delay_roll7_{mean,std} are .shift(1).rolling(7).*.
    df["delay_vol_ratio"] = df["delay_roll7_std"] / (df["delay_roll7_mean"] + 1.0)
```

Then in **`data/processed/feature_columns.json`**, append `"delay_vol_ratio"` to the `"L1"` list (bringing it from 19 to 20 entries). No other file changes. Re-run Phase 6 (master assembly) + Phase 7 (training) to regenerate `train.parquet`, `test.parquet`, `cv_scores.csv`, and all 9 model joblibs.

If the coders also want the second-tier features for an ablation run (not the shipped default), add after the vol_ratio line:

```python
    df["delay_diff_1_2"]        = df["delay_lag_1"] - df["delay_lag_2"]
    df["delay_z_score_roll28"]  = (df["delay_lag_1"] - df["delay_roll28_mean"]) / (df["delay_roll28_std"] + 1.0)
    df["delay_lag_avg_2"]       = (df["delay_lag_1"] + df["delay_lag_2"]) / 2.0
```

…but per our combo run these **do not help when vol_ratio is already present**, so keep them out of the default L1 set.

## Leakage self-audit

The hardest feature to audit is `delay_ewm_alpha_0_3`, because `.ewm()` has no shift parameter and will silently include `y[t]` if misused. My implementation is `g.transform(lambda s: s.shift(1).ewm(alpha=0.3, adjust=False).mean())` — i.e., shift first, EWM second. I verified this on **EDDF 2023-06-15** by (a) recomputing the recursion `ema_t = 0.3·y_{t−1} + 0.7·ema_{t−1}` manually from the raw EDDF `y` history strictly before 2023-06-15, and (b) comparing to the transformed column at that row. Result: recomputed = 379.3455, stored = 379.3455 (Δ < 1e-9), while `y[2023-06-15] = 478.0` — i.e., the stored value is provably independent of same-day `y`. Audit printout in `data/tmp/bpfhgfui5.output`, reproducible via `uv run python data/tmp/agent_03_momentum_cv.py` (function `leakage_audit`). The same shift-before-rolling pattern already guards every other candidate (they are all built from `delay_lag_1`, `delay_lag_2`, and `delay_roll*_{mean,std}`, which `src/build_l1_history.py` creates with explicit `.shift(1)` — see lines 198–209 of that file and the Phase 3 `verify_lookahead` guard).

## Risks / caveats

1. **Gain is real but small.** Δ = −2.6 min on a 302-min baseline is 0.86 %. Fold std (≈59) is 23× the mean delta — the signal only shows because *every* fold moves the same direction, not because any single fold's MAE moved by more than 1 std.
2. **Redundancy with existing rolling std.** `delay_vol_ratio` is a ratio of two features the model already has. LGBM can in principle learn this, but clearly can't at the current `num_leaves=63` / `n_estimators≤2000` budget. Optuna tuning (Agents 08/09) may partially close the gap — re-measure after tuning.
3. **Combo dilution.** Every multi-feature combo under-performs vol_ratio alone. This is a warning sign: the second-tier features are correlated with `delay_lag_1` and each other, and their information is mostly redundant once vol_ratio is in. Stage-2 coders must not "just ship the top 5."
4. **No test-set evaluation.** All numbers are CV on `train.parquet` only — per brief §2 I did not touch `test.parquet`. Agent 10 / the Stage-3 auditor should re-verify on the hold-out.
5. **Interaction with Agent 01 (objective).** If the coders switch to Tweedie / log1p, the MAE delta may change sign — re-run the one-at-a-time loop after the objective is finalised.

## Files produced

- `data/tmp/agent_03_momentum_cv.py` — main experiment script (leakage audit + one-at-a-time CV)
- `data/tmp/agent_03_combo_cv.py` — follow-up combo experiment
- `data/tmp/agent_03_momentum_cv.csv` — one-at-a-time results table
- `data/tmp/agent_03_combo_cv.csv` — combo results table
