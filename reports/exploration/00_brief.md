# Model Improvement Sprint — Agent Brief

Read this file first, then your role-specific prompt, then start. If anything here conflicts with your role prompt, **this brief wins**.

## The project in 30 seconds

We predict **next-day arrival ATFM delay minutes** for the top 40 European airports using a three-layer feature model:
- **L1** = delay history (lags, rolling means/std, calendar)
- **L2** = daily weather (Meteostat)
- **L3** = flight network (OPDI OD graph, centrality, upstream/downstream delay exposure)

**Training window:** 2022-01-29 → 2024-12-31 (42,720 rows = 1,068 days × 40 airports)
**Hold-out test:** 2025-01-01 → 2026-01-30 (15,800 rows = 395 days × 40 airports)

## Where the pipeline stands (Phase 10 done, Phase 11 not started)

- Canonical train/test: `data/processed/{train,test}.parquet`
- Feature contract: `data/processed/feature_columns.json` (19 L1 + 6 L2 + 6 L3 numerical + `airport` categorical)
- 9 trained models in `models/` (3 Ridge + 3 LGBM reg + 3 LGBM cls, all L1 / L1L2 / L1L2L3)
- Headline numbers: `reports/tables/headline_metrics.csv`
- Training recipe: `src/train_models.py` (authoritative — read this for CV fold setup, categorical handling, early stopping)
- Progress log: `Progress.md` (top entries are freshest; Phase 7 & 8 entries contain all known model weaknesses)
- Execution plan: `PROJECT_PLAN.md`
- Proposal & hypotheses: `Proposal_Hybrid_Model.docx.md` (§4)

## Current results you are trying to beat

| Model | Layer     | MAE    | RMSE    | R²   |
|-------|-----------|--------|---------|------|
| naive | L1        | 416.20 | 1204.54 | 0.15 |
| lgbm  | L1        | 320.10 | 1179.68 | 0.18 |
| lgbm  | L1+L2     | 320.15 | 1175.74 | 0.19 |
| lgbm  | L1+L2+L3  | 320.17 | 1173.08 | 0.19 |
| ridge | L1+L2+L3  | 422.13 | 1113.47 | 0.27 |

**Known weaknesses** (per Phase 7/8 Progress entries):
- LGBM aggregate MAE is a three-way tie across layers (L1 ≈ L1+L2 ≈ L1+L2+L3, within 0.1 min)
- Aggregate R² = 0.19, proposal hypothesis target = 0.3
- L2 / L3 gains only show up on severity-stratified slices (top-5% worst days) and RMSE
- Ridge α pinned at grid max {0.1, 1, 10, 100} → 100 → never found true optimum
- Hyperparameters are "reasonable defaults from plan," never tuned
- Target is 68% zeros with a heavy right tail — current `regression_l1` objective defaults to median (≈0)

## Proposal hypotheses you must still support

1. **H1** — LGBM MAE < naive AND R² > 0.3 (currently ✓ / ✗)
2. **H2** — L2 adds 10–20% MAE over L1 (currently ✗ on aggregate, ✓ on severe days)
3. **H3** — L3 helps hubs most (currently ✓ on SHAP 5.6–10.7×, ✗ on aggregate MAE)

Your changes should make these hypotheses land **more convincingly** — not abolish the three-layer structure that makes them testable.

## Hard constraints (violating any of these invalidates your findings)

1. **No leakage.** Every feature at date `t` must be computable only from info at dates `< t`. Rolling/lag features must be strictly `.shift(≥1)` before windowing. Normalisation (z-scores, cluster fits, etc.) must be fit on training rows only, applied to train+test.

2. **Test set is sacred.** `test.parquet` (2025-01-01 → 2026-01-30) may be **read** for analysing existing predictions (Agent 06) but NEVER used for feature selection, hyperparameter tuning, CV, or any choice that affects the model. All CV runs are on `train.parquet` only.

3. **Preserve L1 / L2 / L3 layering.** Your proposed features must carry an explicit layer assignment so the three-model comparison remains possible. A feature in the L1 layer is seen by all three models; L2 by L1+L2 and L1+L2+L3; L3 only by L1+L2+L3.

4. **Write only to `reports/exploration/` and `data/tmp/`.** Do not touch `data/processed/`, `models/`, `src/`, `reports/tables/`, `reports/figures/`, or any file outside those two directories. Scratch parquets go in `data/tmp/agent_NN_*.parquet`. `uv add <pkg>` is fine if you need a package.

5. **Reproducibility.** Use `random_state=42` / `seed=42` everywhere. Pin Optuna seeds. Write enough detail in your findings that a coder can replicate your results in 10 minutes.

## Environment

```bash
cd "/Users/etienne/Documents/Emerging Topics Final Presentation"
uv run python -c "import pandas, lightgbm, shap, networkx, sklearn; print('ok')"
# optuna: `uv add optuna` if not already installed
```

Training recipe lives in `src/train_models.py` — read `prepare_lgbm_frame`, the CV loop, and the categorical-handling code especially. Replicate that recipe in your CV experiments so your numbers are directly comparable to the existing headline.

## Output contract

Write your findings to **exactly one file**: `reports/exploration/agent_NN_<role>.md` where `NN` is your zero-padded agent number (01..10).

```markdown
# Agent NN — <role>

## TL;DR (≤3 sentences for the coders)

## What I tried
- Short list of experiments run

## Evidence (CV numbers, tables)

## Concrete recommendations for the coders
1. <file path>: <change>
2. ...

## Risks / caveats / overfitting concerns

## Files produced
- `data/tmp/...` (if any)
```

**Max length: 800 words** excluding code/tables. Be concrete. "Add log1p target transform via `y_train = np.log1p(y); model.fit(X, y_train)`; invert with `np.expm1`" is useful. "Consider better features" is not.

## The team (parallel, independent)

| Agent | Role |
|-------|------|
| 01    | Objective function — Tweedie / log1p / L2 vs current MAE |
| 02    | Feature interactions |
| 03    | Momentum / trend features |
| 04    | Weather feature engineering |
| 05    | Network feature engineering |
| 06    | Per-airport residual analysis & diagnostics |
| 07    | Calendar / seasonality deep-dive |
| 08    | Optuna tuning (MAE objective) |
| 09    | Optuna tuning (Tweedie objective) |
| 10    | CV protocol & leakage audit (reviews siblings as they land) |

You may read other agents' findings files if they exist. You may NOT assume any of them have finished. Work independently.

**Stage 2** — two coder agents implement the consolidated plan.
**Stage 3** — one auditor verifies everything and hunts for bugs.

---

Ultrathink through every decision. Rigor > volume. One honest CV run beats five sloppy ones.
