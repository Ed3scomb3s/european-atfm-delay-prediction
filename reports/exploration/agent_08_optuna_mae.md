# Agent 08 — Optuna tuning (LightGBM MAE regressor, L1+L2+L3)

## TL;DR

150-trial Optuna TPE study on the existing L1+L2+L3 feature set, 5-fold TimeSeriesSplit CV, `regression_l1` objective. **Best CV MAE = 301.064** vs default-param CV MAE = **302.432** → **Δ = −1.37 min (−0.45%)**. Real but tiny. Tuning is not the lever that fixes the L1≈L1L2≈L1L2L3 plateau — features/objective/target transform are. Swap the dict below into `LGBM_PARAMS` to pocket the gain; do not expect hypothesis verdicts to move.

The brief's "320.10" is the **test-set** MAE; the fair CV-vs-CV comparison uses 302.43 from `models/cv_scores.csv`.

## What I ran

- `data/processed/train.parquet` (42,720 rows), sorted by `(date, airport)`; L1+L2+L3 features (31 numerical + `airport` categorical pinned as 40-ICAO Categorical — matches `prepare_lgbm_frame`).
- `TimeSeriesSplit(n_splits=5)`. Per fold: `LGBMRegressor(n_estimators=2000, objective='regression_l1', seed=42, n_jobs=1)` + `early_stopping(100)` on `(X_val, y_val)`, `categorical_feature=['airport']`.
- `create_study(direction='minimize', sampler=TPESampler(seed=42), pruner=MedianPruner(n_warmup_steps=20))`.
- Search space: exactly as in the brief.
- 150 trials completed, 0 pruned (with 5 folds and `n_warmup_steps=20` the pruner never fires — effectively a no-op).
- Best params re-fit per fold to capture per-fold MAEs, `best_iter`s, and importances.

## Results at best params

| Fold | val MAE | best_iter |
|------|---------|-----------|
| 0    | 217.83  | 370       |
| 1    | 313.75  | 1410      |
| 2    | 309.29  | 1351      |
| 3    | 269.74  | 1959      |
| 4    | 394.72  | 1814      |

**Mean ± std = 301.064 ± 65.018** (CV = **21.6 %**). Fold spread is huge (217.83 → 394.72, ratio 1.81×); fold 4 (last 20% of 2024) is much worse than the rest — same pattern as the default baseline. Default params on identical folds: `[220.19, 312.40, 311.63, 271.59, 396.36]`, mean 302.43. The tuned model is better on *every single fold*, so the improvement is consistent even though small.

**Overfitting check:** CV std/mean = 0.216, identical to baseline. Tuning did not inflate fold variance. Fold 3's `best_iter=1959` is uncomfortably close to the 2000 cap, but at lr=0.011 the loss curve is nearly flat by 1800 iterations — raising the cap is unlikely to help.

## Convergence

| after trial | best CV MAE |
|-------------|-------------|
| 10  | 302.440 |
| 50  | 301.482 |
| 100 | 301.471 |
| 150 | 301.064 |

Still dropping at 150 (late win at trial 149) but only by 0.4 min between 100 and 150 — TPE is in exploitation mode, diminishing returns. I would not extend the study.

## Best hyperparameters (drop-in replacement for `LGBM_PARAMS`)

```python
LGBM_PARAMS = dict(
    objective="regression_l1",
    n_estimators=2000,
    learning_rate=0.01109729614327177,
    num_leaves=78,
    max_depth=13,
    min_child_samples=59,
    feature_fraction=0.5547346105304122,   # aka colsample_bytree
    bagging_fraction=0.986532460326236,    # aka subsample
    bagging_freq=2,                        # aka subsample_freq
    lambda_l1=0.0007683220780112452,       # aka reg_alpha
    lambda_l2=0.019278046096902503,        # aka reg_lambda
    random_state=SEED,
    verbose=-1,
)
```

`src/train_models.py` currently uses sklearn names (`colsample_bytree`, `subsample`, `subsample_freq`, `reg_alpha`, `reg_lambda`). LightGBM accepts both.

## Top-15 feature importances (final tuned model, fold-4 fit, split count)

| rank | feature | importance |
|------|---------|------------|
| 1  | airport                  | 10,435 |
| 2  | delay_roll28_mean        |  7,505 |
| 3  | louvain_community_size   |  6,867 |
| 4  | delay_roll28_std         |  6,337 |
| 5  | pagerank                 |  6,169 |
| 6  | weighted_in_degree       |  6,138 |
| 7  | temp_mean_c              |  5,872 |
| 8  | weighted_out_degree      |  5,623 |
| 9  | dep_roll28_std           |  5,534 |
| 10 | arr_roll28_std           |  5,525 |
| 11 | pressure_hpa             |  5,147 |
| 12 | arr_roll7_std            |  4,736 |
| 13 | arr_roll7_mean           |  4,677 |
| 14 | delay_roll7_mean         |  4,646 |
| 15 | delay_roll7_std          |  4,633 |

`airport`, 28-day delay rollups, and L3 centrality dominate. Weather (`temp_mean_c`, `pressure_hpa`) ranks ahead of most L1 rollups. `is_holiday` (32) and `weather_imputed` (23) are near-dead and safe to drop.

## Concrete recommendations

1. **`src/train_models.py` lines 98–111**: replace `LGBM_PARAMS` with the dict above. Expected CV MAE drop ~1.4 min on L1+L2+L3; the L1 and L1+L2 runs are untuned (same harness → similar gain expected, but not verified).
2. **Do not raise `n_estimators` above 2000**: fold 3 hit 1959 but the remaining gradient is negligible at lr=0.011.
3. **Do not expect this to unlock H1 (R² > 0.3)**: aggregate CV MAE barely moved. The three-way L1≈L1+L2≈L1+L2+L3 tie is structural, not tuning-driven. Agents 01 (objective) and 03 (momentum) are the better bets.

## Risks / caveats

- **Pruner was a no-op.** 5 folds + `n_warmup_steps=20` means no intra-trial pruning ever fires. All 150 trials ran to completion. For compute savings next time, set `n_warmup_steps=2` or use `HyperbandPruner`.
- **CV std is enormous** (65 min, CV 21.6 %). A 1.4-min gain is within single-fold noise; I'm confident of the sign (tuned < default on every fold) but not that it survives a different fold split.
- **No test-set touch.** 100% on `train.parquet` CV.
- **Results are deterministic** (`seed=42` everywhere); rerun reproduces exactly. Wall-clock ~2.5 h with `n_jobs=1` under heavy parallel-agent contention.

## Files produced

- `data/tmp/agent_08_optuna_mae.py` — the study script
- `data/tmp/agent_08_best_params.json` — final best params + trial number
- `data/tmp/agent_08_study.pkl` — pickled Optuna `Study` (all 150 trials)
- `data/tmp/agent_08_result.json` — per-fold MAEs, best_iters, importances, convergence trace
- `data/tmp/agent_08_optuna_log.txt` — line-per-trial log with best-so-far
- `data/tmp/agent_08_stdout.log` — full stdout from the run
