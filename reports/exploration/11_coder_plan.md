# Consolidated coder plan (Stage 2)

**Status:** All 10 explorer agents finished. Agent 10 confirmed zero leakage across all proposals. User picked "ship tuned L1-objective only" — no Tweedie/MSE comparator models.

This file is the authoritative spec for both coders. If anything you read in an explorer findings file conflicts with this spec, **this spec wins**.

---

## Division of labour

- **Coder A** — feature pipeline changes (blocks Coder B)
- **Coder B** — modelling / evaluation / SHAP / case studies (runs after A finishes)

---

## Hard constraints (same as explorer brief, repeated for safety)

1. **No leakage.** Every feature at date `t` must be computable only from info at dates `< t`. `upstream_spike_p95` percentiles must be fit on TRAIN rows only and the per-airport dict persisted for reproducibility.
2. **Preserve L1/L2/L3 layering.** Each new feature has an explicit layer assignment. The three-model comparison (L1, L1+L2, L1+L2+L3) must remain possible.
3. **Reproducibility.** Every script must be idempotent. `random_state=42` / `seed=42` everywhere.
4. **Test set is sacred.** No fitting on test, no selection on test.
5. **Regression guards.** Every existing `verify_*` function in every Phase 0–10 script must still pass. Do not silently remove assertions; if one becomes impossible, raise it to the user.

---

## FEATURES TO ADD (9 new features total)

### L1 layer (2 new features, edit `src/build_l1_history.py`)

1. **`delay_vol_ratio`** — Agent 03 winner, −2.59 MAE, monotonic across all 5 folds
   ```python
   df["delay_vol_ratio"] = df["delay_roll7_std"] / (df["delay_roll7_mean"] + 1.0)
   ```
   Add after the existing rolling features are computed. Leakage-safe because `delay_roll7_std` and `delay_roll7_mean` are already shifted by 1.

2. **`delay_roll_interaction`** — Agent 02, −1.39 MAE
   ```python
   df["delay_roll_interaction"] = df["delay_roll7_mean"] * df["delay_roll28_mean"]
   ```
   Same location. Leakage-safe (both inputs pre-shifted).

### L2 layer (2 new features, edit `src/build_l2_weather.py`)

3. **`severe_weather`** — Agent 04, −0.73 MAE
   ```python
   df["severe_weather"] = (
       (df["wind_speed_mean_kmh"] >= 40.0)
       | (df["precip_mm"] >= 15.0)
       | (df["pressure_hpa"] <= 1000.0)
   ).astype("int8")
   ```
   Handle NaN: if any of the three inputs is NaN, the comparison returns False, which is OK — no-data defaults to "not severe". Document this in a one-line comment.

4. **`wind_hub_interaction`** — Agent 02, −1.00 MAE
   - Compute `is_hub` per row from the airport column:
     ```python
     HUB_AIRPORTS = frozenset({"EHAM","EDDF","EGLL","LFPG","LEBL","LEMD","EDDM","LIRF","EGKK","LTFM"})
     df["is_hub"] = df["airport"].isin(HUB_AIRPORTS).astype("int8")
     df["wind_hub_interaction"] = df["wind_speed_mean_kmh"] * df["is_hub"]
     ```
   - **Do NOT add `is_hub` to `feature_columns.json`** — it's purely used as an input to the interaction, not fed to the model directly (otherwise the model gets redundant info the airport categorical already encodes). Only the interaction `wind_hub_interaction` is registered.
   - Actually wait — if `is_hub` isn't a feature, don't leave it in the parquet either. Compute the interaction inline and drop the scratch column:
     ```python
     hub_mask = df["airport"].isin(HUB_AIRPORTS)
     df["wind_hub_interaction"] = df["wind_speed_mean_kmh"] * hub_mask.astype("float32")
     ```

### L3 layer (1 new feature in `src/build_l3_network.py`, 2 more in `src/assemble_master.py`)

5. **`upstream_hub_filtered`** — Agent 05, −0.53 MAE. **Edit `src/build_l3_network.py`.**
   - At exposure-computation time, additionally compute a second upstream exposure where the 40×40 weight matrix `W` is zeroed out for origin rows whose pagerank (for the same month) is ≤ 0.02. Re-use the existing matmul path.
   - The pagerank threshold 0.02 is fit on the per-month pagerank distribution — it's a static heuristic from Agent 05, not data-dependent, so no leakage concern. Hard-code as `HUB_PAGERANK_THRESHOLD = 0.02` near the existing constants.
   - Produces column `upstream_hub_filtered` in `data/processed/l3_features.parquet`.

6. **`upstream_spike_p95`** — Agent 05, −0.75 MAE. **Edit `src/assemble_master.py`.**
   - Compute per-airport 95th percentile of `upstream_delay_exposure` on **training-window rows only** (`2022-01-29 ≤ date ≤ 2024-12-31` per `config.py`).
   - `df["upstream_spike_p95"] = (df["upstream_delay_exposure"] > df["airport"].map(train_p95_dict)).astype("int8")`
   - Persist the per-airport p95 dict to `models/upstream_p95_by_airport.json` so reruns are reproducible.
   - On re-run, recompute and fail loud if the persisted dict differs by > 1e-6 from the recomputed values.
   - **Layer assignment: L3** (feeds only the L1+L2+L3 model).

7. **`precip_pagerank`** — Agent 02, −0.93 MAE. **Edit `src/assemble_master.py`** (cross-layer interaction — needs both L2 and L3 columns, so compute after the L2+L3 merge).
   ```python
   df["precip_pagerank"] = df["precip_mm"].fillna(0.0) * df["pagerank"].fillna(0.0)
   ```
   - **Layer assignment: L3** (even though one input is L2, the feature only makes physical sense when pagerank is available, so it lives with L3 to preserve the "adding L3 = adding network awareness" story).

### `feature_columns.json` updates

After all features are built, extend `data/processed/feature_columns.json`:
```json
{
  "L1": [... existing 19 ..., "delay_vol_ratio", "delay_roll_interaction"],
  "L2": [... existing 6 ..., "severe_weather", "wind_hub_interaction"],
  "L3": [... existing 6 ..., "upstream_hub_filtered", "upstream_spike_p95", "precip_pagerank"]
}
```

New totals: L1 = 21, L2 = 8, L3 = 9 → 38 numerical + 1 categorical (`airport`).

### Dead features — discuss before removing

Agent 08 flagged `is_holiday` and `weather_imputed` as near-zero importance in the tuned model. **Coder A should NOT remove these** in this pass — Agent 10's hygiene rules say removal should be an explicit user decision, and removing them would also require Phase 9 (SHAP) and Phase 10 (case studies) to regenerate with a different feature vector. Leave them in; flag in the Progress.md Phase 11 entry.

---

## HYPERPARAMETER CHANGES (Coder B — `src/train_models.py`)

### LGBM regressor and classifier — use Agent 08's Optuna best params

Replace the `LGBM_PARAMS` dict (or whatever the regressor params live in) with:

```python
LGBM_PARAMS = dict(
    n_estimators=3000,
    num_leaves=78,
    learning_rate=0.01110,
    max_depth=13,
    min_child_samples=59,
    feature_fraction=0.5547,
    bagging_fraction=0.9865,
    bagging_freq=2,
    lambda_l1=7.68e-4,
    lambda_l2=0.0193,
    random_state=42,
    verbose=-1,
)
```

Keep `objective='regression_l1'`, `metric='l1'` for the regressors. Keep early stopping 100 on val folds.

For the **classifier head** (`lgbm_cls_*`), apply the same structural hyperparameters but keep `objective='binary'`, `metric='auc'`. Re-run 5-fold CV and retrain at median best-iter.

### Ridge widened grid

Replace the current `{0.1, 1, 10, 100}` α grid with `{1, 10, 100, 300, 1000, 3000, 10000}`. Same CV protocol, same pipeline (`SimpleImputer(median) → StandardScaler → Ridge`). Retrain all three Ridge models (L1, L1+L2, L1+L2+L3) at the new best α.

**If the new α grid optimum lands at 10000 again**, raise to user — probably widen further.

### Regression guards (must still pass)

- CV MAE: LGBM L1+L2+L3 < naive (hard assert)
- `cv_scores.csv` still tidy 35-row layout
- Early stopping fires cleanly on every fold (best_iter < 3000)
- Classifier AUC > 0.5 on every fold

---

## REGENERATION PIPELINE (Coder B)

Run in order, verifying each step before moving to the next:

1. `uv run python -m src.train_models` → writes all 9 `.joblib` files + `cv_scores.csv` + `cv_scores_cls.csv` + `baseline_train_predictions.parquet`
2. `uv run python -m src.evaluate` → writes `data/processed/predictions.parquet`, `reports/tables/headline_metrics.csv`, `metrics_by_{airport,season,severity}.csv`, `calibration_curves.csv`, `headline_mae_bar.png`, `calibration_curve.png`, `pred_vs_actual_EDDF_2025.png`
3. `uv run python -m src.shap_analysis` → writes `reports/figures/shap_global_{bar,beeswarm}.png`, `shap_airport_{EDDF,EHAM,LFPG,EDDH,LKPR,EGPH}.png`, `reports/tables/shap_per_airport.csv`
4. `uv run python -m src.case_studies` → writes `reports/figures/case_study_{1,2,3}/*.png` + `caption.txt`

After all four scripts succeed, compare the new `headline_metrics.csv` to the previous version (snapshot the old file at `data/tmp/headline_metrics_before_sprint.csv` BEFORE running train_models) and write a brief delta report to `reports/exploration/12_coder_delta_report.md`:

- Old vs new MAE per model/layer
- Old vs new R² per model/layer
- Old vs new classifier AUC
- Any regression in ANY metric (fail-loud if catastrophic)
- Any airport whose per-airport MAE worsened by more than 20%

---

## Coder A output contract

When Coder A finishes, write `reports/exploration/13_coder_a_done.md` with:
- List of files edited in `src/`
- Row counts of `train.parquet` and `test.parquet` before and after (should be unchanged: 42720 and 15800)
- New `feature_columns.json` layer totals (should be L1=21, L2=8, L3=9)
- Hand-verification of 1 random row per new feature (show the expected value from raw inputs vs the parquet value, ≤ 1e-9 mismatch)
- Any deviations from this spec with justification

## Coder B output contract

When Coder B finishes, write `reports/exploration/14_coder_b_done.md` with:
- List of files edited in `src/`
- New headline metrics table (10 rows, same columns as before)
- Old-vs-new delta (see step above)
- Every regression guard that still passes (named explicitly)
- Any model whose CV MAE got **worse** after the new hyperparameters (flag loud — Optuna CV should carry through to fresh retrain)

---

## File ownership map (to avoid stepping on each other)

Only Coder A writes:
- `src/build_l1_history.py`
- `src/build_l2_weather.py`
- `src/build_l3_network.py`
- `src/assemble_master.py`
- `data/processed/l1_features.parquet`
- `data/processed/l2_features.parquet`
- `data/processed/l3_features.parquet`
- `data/processed/train.parquet`
- `data/processed/test.parquet`
- `data/processed/feature_columns.json`
- `models/upstream_p95_by_airport.json`
- `reports/exploration/13_coder_a_done.md`

Only Coder B writes (and ONLY after Coder A's done-file exists):
- `src/train_models.py`
- `src/evaluate.py` (if minor fixes needed)
- `src/shap_analysis.py` (if minor fixes needed)
- `src/case_studies.py` (if minor fixes needed)
- Every `models/*.joblib`
- `models/cv_scores.csv`, `models/cv_scores_cls.csv`
- `data/processed/predictions.parquet`
- Every file under `reports/tables/` and `reports/figures/`
- `reports/exploration/14_coder_b_done.md`

Neither coder touches: `data/raw/`, `data/interim/`, `PROJECT_PLAN.md`, `Proposal_Hybrid_Model.docx.md`, `Progress.md`, `reports/exploration/*` except their own done-file.

---

## Ultrathink

Make changes surgically. Every line you add must trace back to a specific explorer finding in this spec. No scope creep, no "while I'm at it" refactoring.
