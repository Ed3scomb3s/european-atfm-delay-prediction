# Agent 01 — Objective function diagnostics

## TL;DR (for the coders)

- **MAE-headline: keep `regression_l1`.** No other objective I tested beats it on aggregate MAE. Baseline reproduces exactly (302.43, matches Phase 7 cv_scores.csv L1+L2+L3).
- **R²-headline: switch to `regression` (MSE)**. R² jumps from 0.148 to **0.245** (+0.10 absolute, +66% relative) and RMSE drops from 1090.7 to **1026.6** — but MAE worsens by ~64 min.
- **Compromise recommendation: `tweedie` with `tweedie_variance_power=1.1`**. Gets ~80% of the MSE objective's R² gain (R²=0.216, RMSE=1044) while limiting the MAE hit to ~50 min instead of ~64. This is the single best objective if you want one LGBM that moves all three metrics toward the H1 target (R² > 0.3).
- **`log1p(y)` transforms are actively harmful** — they lose on every metric. Do not ship them.

## CV harness

Replicates `src/train_models.py` exactly: 42,720 train rows sorted by `(date, airport)`, L1+L2+L3 features, `airport` pinned as `pd.Categorical(categories=sorted(...))`, `TimeSeriesSplit(n_splits=5)`, identical LGBMRegressor hyperparameters (n_estimators=2000, lr=0.03, num_leaves=63, min_child_samples=50, subsample=0.8, colsample=0.8, reg_lambda=1.0, random_state=42), early stopping 100 rounds per val fold. Eval metric matches each training loss (`l1` / `l2` / `tweedie`). For log1p variants: fit on `np.log1p(y)`, invert with `np.expm1`, score on original scale. No clipping — honest R².

**Baseline reproduction:** `01_regression_l1` → MAE 302.43 / RMSE 1090.70 / R² 0.1475 — matches Phase 7 `cv_scores.csv` `lgbm L1L2L3` row for row. Harness is bit-identical.

## Results (L1+L2+L3, 5-fold TimeSeriesSplit, mean ± std over folds)

| # | Objective | log1p | MAE | RMSE | R² | best_iter (median) | total fit (s) |
|---|-----------|:---:|---:|---:|---:|---:|---:|
| 1 | `regression_l1` (baseline) | no | **302.43 ± 64.65** | 1090.70 ± 251.49 | 0.1475 ± 0.0516 | 728 | 31.0 |
| 2 | `regression` (L2/MSE) | no | 366.41 ± 68.95 | **1026.56 ± 246.26** | **0.2453 ± 0.0679** | 94 | 14.5 |
| 3 | `tweedie` vp=1.1 | no | 352.68 ± 65.07 | 1044.23 ± 237.90 | 0.2160 ± 0.0775 | 90 | 22.3 |
| 4 | `tweedie` vp=1.3 | no | 344.09 ± 66.72 | 1050.25 ± 238.96 | 0.2071 ± 0.0775 | 82 | 28.3 |
| 5 | `tweedie` vp=1.5 | no | 342.58 ± 72.15 | 1067.09 ± 236.00 | 0.1804 ± 0.0725 | 64 | 24.1 |
| 6 | `tweedie` vp=1.7 | no | 348.35 ± 74.01 | 1103.68 ± 241.92 | 0.1234 ± 0.0634 | 46 | 23.8 |
| 7 | `tweedie` vp=1.9 | no | 380.39 ± 88.64 | 1160.32 ± 259.46 | 0.0341 ± 0.0273 | 15 | 27.3 |
| 8 | `regression_l1` | yes | 306.51 ± 66.01 | 1117.93 ± 246.04 | 0.1023 ± 0.0408 | 650 | 197.0 |
| 9 | `regression` (MSE) | yes | 317.98 ± 66.80 | 1143.80 ± 245.16 | 0.0581 ± 0.0489 | 153 | 72.9 |

Pareto front (MAE ↓, R² ↑): `regression_l1` (MAE champion) → `tweedie vp=1.1` → `regression` (R² / RMSE champion). Everything else is dominated.

## Why this makes sense

`y_target` is 68% zeros, mean 338.9, max 30,508 minutes — huge point mass at zero plus a three-order-of-magnitude right tail. Under L1 loss the optimal constant for a 68% zero mass is exactly zero, so MAE-trained trees park the bulk predictions at ≈0, eat bounded loss on the tail, and win aggregate MAE trivially — but refuse to chase tail variance, which is why R² is stuck at 0.15. MSE makes the loss quadratic and forces tail-lifting; R² jumps (+0.10 absolute) at the cost of over-predicting on the zero mass (+64 MAE). **Tweedie with `vp ∈ (1, 2)`** is literally the compound Poisson-Gamma likelihood for "zero mass + right-skewed positives." At `vp=1.1` it is near-Poisson (light-tailed), respects the zero mass better than pure MSE, and gives R²=0.216 with a ~50 MAE penalty. As `vp → 2` it becomes Gamma, which cannot represent zeros at all — and unsurprisingly `vp=1.9` collapses (R²=0.03, 15 iterations). log1p fails because (a) `log1p(0)=0` squashes 68% of the target onto a point the learner still has to predict in log space, and (b) `expm1` convexly amplifies log-space errors on the tail — a 0.3 log-unit error at log(5000)≈8.5 maps to ~1750 minutes.

## Concrete code change

In `src/train_models.py`, lines 98–111 — swap the `LGBM_PARAMS["objective"]` and the matching `eval_metric` in `cv_lgbm_reg`. Two recommendations depending on which headline the team wants to optimise:

**Option A — R² headline (recommended if H1 "R² > 0.3" is the hard target):**

```python
# src/train_models.py, line 98-111
LGBM_PARAMS = dict(
    objective="tweedie",
    tweedie_variance_power=1.1,
    n_estimators=2000,
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=0.0,
    reg_lambda=1.0,
    random_state=SEED,
    verbose=-1,
)
```

And in `cv_lgbm_reg`, line 308: change `eval_metric="l1"` → `eval_metric="tweedie"`. Everything else is unchanged — no log1p, no inversion logic, predictions are already on the original scale.

**Option B — extreme R² (if MAE is not a reporting constraint):** set `objective="regression"`, `eval_metric="l2"`. Expect R² ≈ 0.245, MAE ≈ 366. Combine with Agent 08's MAE-tuned hyperparameters only if you're willing to let them push MAE back down.

**Do not apply:** `log1p(y)` with any objective. It lost on all three metrics.

## Risks / caveats

1. **Plan §7 MAE guard (`verify_cv_results`, line 444) still passes** under both options. Tweedie vp=1.1 MAE (352.7) and MSE MAE (366.4) are both below the naive baseline mean (379.4 from `cv_scores.csv`). Option B's margin is tight (~13 min) — Agent 10 should re-check on leakage-audited splits.
2. **Cross-agent coupling:** Agent 08 tunes under L1, Agent 09 under Tweedie. My single-objective numbers are a floor if combined with Agent 09's hyperparameters — expect bigger gains from joint application.
3. **H2 / H3 layer separation:** I only ran L1+L2+L3. Apply the same objective swap symmetrically to L1 and L1+L2 so the three-layer comparison stays apples-to-apples. I expect L2/L3 gains to look *better* under MSE/Tweedie because those features help the extreme-day tail MAE loss was ignoring.
4. **Tweedie requires `y ≥ 0`** — satisfied by construction (ATFM delay minutes).
5. **Classifier head unaffected.** I did not touch `lgbm_cls_*`.
6. **Fold std is large** (MAE ±65, R² ±0.05–0.08) because fold 5 covers the Dec-2024 severe-weather block — all configs struggle there. Existing pipeline property, not an artefact.
7. **No leakage introduced** — scratch output in `data/tmp/agent_01_*` only.

## Files produced

- `/Users/etienne/Documents/Emerging Topics Final Presentation/data/tmp/agent_01_objective_cv.py` — CV harness
- `/Users/etienne/Documents/Emerging Topics Final Presentation/data/tmp/agent_01_objective_folds.csv` — 9 configs × 5 folds = 45 rows
- `/Users/etienne/Documents/Emerging Topics Final Presentation/data/tmp/agent_01_objective_summary.csv` — 9-row mean/std summary
