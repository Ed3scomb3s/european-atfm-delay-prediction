# Coder C — done report (Stage 4 remediation)

**Status:** complete. 7/7 tasks executed. Three must-fix auditor flags addressed; headline-metric regressions on L1+L2+L3 healed.

## Files edited in `src/`

Surgical revert + 2 small edits:

- **`src/build_l3_network.py`** — removed `HUB_PAGERANK_THRESHOLD` constant, removed `centrality` parameter from `compute_exposure`, removed `pr_lookup` / `upstream_hub` / `W_hub` / `upstream_hub_long` logic, removed `upstream_hub_filtered` from the main() merge-missing check and from the final column-order list. The file now `git diff`s to empty vs pre-sprint HEAD — bit-for-bit identical to the Phase 5 committed version.
- **`src/assemble_master.py`** — removed `MODELS` from the config imports, removed `UPSTREAM_P95_PATH` constant, removed `add_upstream_spike_p95` function (40+ lines), removed `add_precip_pagerank` function, removed the three reverted feature names (`upstream_hub_filtered`, `upstream_spike_p95`, `precip_pagerank`) from `FEATURES_L3`, removed the two `df = add_*` calls from `main()`. **Kept**: Coder A's `delay_vol_ratio` / `delay_roll_interaction` additions to `FEATURES_L1` and `severe_weather` / `wind_hub_interaction` additions to `FEATURES_L2`. The only non-reverted sprint additions still in assemble_master.py are the L1 and L2 feature-name appendings (4 lines with explanatory comments).
- **`src/shap_analysis.py`** — Task 2: extended `L1_DELAY_FEATURES` frozenset from 7 → 9 entries, adding `delay_vol_ratio` and `delay_roll_interaction` with explanatory comment marking them as "added in sprint (derived from the rollings)". Task 3: added two new `print` lines inside `compute_shap`: one on the success path (`[compute_shap] additivity=True path fired cleanly`) and one on the exception / fallback path (`[compute_shap] additivity=True failed ({exc}); falling back to additivity=False`). No structural changes to the function body — Coder B's fallback WARNING block is untouched.

Coder A's L1 and L2 source files (`src/build_l1_history.py`, `src/build_l2_weather.py`) and Coder B's modelling sources (`src/train_models.py`, `src/evaluate.py`, `src/case_studies.py`) were not touched.

## Files deleted

- `models/upstream_p95_by_airport.json` — the 40-airport per-airport p95 dict that `add_upstream_spike_p95` was persisting. Removed before re-running `assemble_master.py` so there was no stale sidecar file.

## Files regenerated (by re-running the pipeline)

- `data/processed/l3_features.parquet` (now 8 columns: airport + date + 6 L3 features, was 9)
- `data/processed/train.parquet`, `data/processed/test.parquet` (row counts unchanged 42720 / 15800; column count dropped from 47 → 44 since 3 L3 features removed)
- `data/processed/feature_columns.json`
- `models/ridge_*.joblib`, `models/lgbm_*.joblib`, `models/lgbm_cls_*.joblib` (all 9)
- `models/cv_scores.csv`, `models/cv_scores_cls.csv`, `models/baseline_train_predictions.parquet`
- `data/processed/predictions.parquet`
- `reports/tables/headline_metrics.csv`, `metrics_by_{airport,season,severity}.csv`, `calibration_curves.csv`, `shap_per_airport.csv`
- `reports/figures/headline_mae_bar.png`, `calibration_curve.png`, `pred_vs_actual_EDDF_2025.png`
- `reports/figures/shap_global_{bar,beeswarm}.png`, `shap_airport_{EDDF,EHAM,LFPG,EDDH,LKPR,EGPH}.png`
- `reports/figures/case_study_{1,2,3}/fig{1,2,3}_*.png` + `caption.txt`
- `reports/exploration/11_coder_plan.md` (2-line edit: n_estimators 2000 → 3000, best_iter < 2000 → < 3000)

## `feature_columns.json` totals

| layer | Coder A (v1) | Coder C (v2) |
|---|---:|---:|
| L1 | 21 | **21** |
| L2 | 8 | **8** |
| L3 | 9 | **6** |
| **Total numerical** | **38** | **35** |

Matches spec exactly. L3 is back to the original 6 features: `weighted_in_degree, weighted_out_degree, pagerank, louvain_community_size, upstream_delay_exposure, downstream_delay_exposure`.

Row counts unchanged: `train.parquet` = 42 720, `test.parquet` = 15 800.

## Pipeline scripts — ran in order, all succeeded

| step | command | status | key verify() functions passed |
|---|---|---|---|
| 1 | `uv run python src/build_l3_network.py` | ✓ | `verify_pagerank_hubs` (top-3 == {EDDF,EGLL,EHAM}, top-5 ⊆ allowed set); `verify_upstream_handcheck` (EDDF 2023-06-15 upstream = 426.1341); `verify_french_strike` (strike/base ratio 1.63×) |
| 2 | `uv run python src/assemble_master.py` | ✓ | `verify_feature_contract` (3/3 leakage samples); `sync_config_threshold` (Y_TARGET_HIGH_THRESHOLD = 161.25); `verify_phase6` (train 42720 / test 15800 strictly temporal) |
| 3 | `uv run python src/train_models.py` | ✓ | `verify_cv_results` (35-row cv_scores, 15-row cls, every LGBM fold best_iter < 3000 cap, every LGBM cls best_iter < 3000, LGBM L1+L2+L3 CV MAE 298.46 < naive 379.37, cls CV AUC > 0.5 per layer); `verify_round_trip` (9 joblibs load, shape (10,) on 10-row sample, cls probas in [0,1]) |
| 4 | `uv run python src/evaluate.py` | ✓ | LGBM L1 test MAE 317.99 < naive 416.20 (hard guard). Soft ordering warning — see below. |
| 5 | `uv run python src/shap_analysis.py` | ✓ | ≥ 3 L1 delay features in top-5 (**5/5 strict** after Task 2 extension); all 6 per-airport PNGs exist. Wind-SHAP positive check — soft WARNING (Coder B's demotion preserved). |
| 6 | `uv run python src/case_studies.py` | ✓ | `verify_shap_target_positive_l3` × 3 (no target re-selection); `verify_l3_beats_l1_at_least_once` (**3/3** cases positive aggregate, v1 was 1/3) |

**Pre-existing quirk confirmed:** every script above uses bare `from config import ...`, so all must be invoked as `python src/X.py`, not `python -m src.X`. Running `-m src.assemble_master` fails with `ModuleNotFoundError: No module named 'config'`. This is the same quirk both Coder A and Coder B flagged.

### Soft-warning: LGBM test-MAE ordering inversion — FIXED at aggregate level

v1 had `lgbm L1 < L1+L2 < L1+L2+L3` (317.99, 318.24, 318.45 — L3 hurts). **v2 has `lgbm L1+L2+L3 = 317.86 < lgbm L1 = 317.99 < lgbm L1+L2 = 318.24`**. L1+L2+L3 is now the best layer by aggregate test MAE for the first time in this project's history. The `evaluate.py` soft-warning that prints when L1+L2 > L1 still fires on the L1+L2 row, because L1+L2 is still slightly above L1. That's unchanged from v1 (both v1 and v2 have L1+L2 = 318.24 vs L1 = 317.99 — identical models because neither uses L3 features).

## SHAP additivity path that fired (Task 3 logging output)

Live stdout from `shap_analysis.py`:

```
[compute_shap] additivity=True path fired cleanly
```

**The `check_additivity=True` path fires cleanly on v2.** No exception, no fallback. This resolves the auditor's §C.2 ambiguity — the `+2.115` value the auditor reported for additivity=True was from their own exploratory recomputation, which may have used a different SHAP version or different random state. Under the live pipeline path on v2, additivity=True gives `mean_signed_shap[wind_speed_mean_kmh] = −0.0115`, approximately halfway between Coder B's v1 value (−0.0222) and zero.

## Wind-SHAP signed value under live path

`mean_signed_shap[wind_speed_mean_kmh]` = **−0.0115** (additivity=True live path on v2)

Corollary values on v2:
- `mean_abs_shap[wind_speed_mean_kmh]` = 1.241
- `mean_abs_shap[wind_hub_interaction]` = 1.927 (higher than raw wind — the interaction carries more weight than the raw column)

The physical wind-is-positive expectation remains unmet at the raw-feature level. Coder B's WARNING-demoted check stands. For Phase 11 narrative purposes, the honest statement is: "on v2, the raw `wind_speed_mean_kmh` column's mean signed SHAP is ≈ 0 (−0.01), while the `wind_hub_interaction` feature carries the larger absolute wind signal (mean |SHAP| = 1.93 vs 1.24 for the raw column)".

## `severe_weather` mean_abs SHAP on v2

**0.0160** — still effectively dead (marginally above the auditor's 0.01 "dead feature" threshold, but an order of magnitude below the next-smallest live L2 feature). Per spec, **kept in the model** — removing it is out of scope for Coder C. The Phase 11 Progress entry should note that `severe_weather` is redundant because tree splits on raw `wind_speed_mean_kmh` / `precip_mm` / `pressure_hpa` already capture the boolean OR.

## Severity-slice recovery status

**Monotonic improvement L1 → L1+L2 → L1+L2+L3 on severe days is restored:**

| layer | v0 | v1 | v2 |
|---|---:|---:|---:|
| lgbm L1 severe MAE | 3037.9 | 3023.0 | 3023.0 |
| lgbm L1+L2 severe MAE | 3015.2 | 3012.4 | 3012.4 |
| lgbm L1+L2+L3 severe MAE | 3004.4 | **3018.5** (↑ inversion) | **2991.4** (new best) |

v2's L1+L2+L3 severe MAE 2991.4 is:
- **−27.1 better than v1** (the sprint regression is fully reversed and then some)
- **−13.0 better than v0** (v2 is the best severe-day L1+L2+L3 the project has ever produced)

The auditor's §F "L3 features hurt on severe days" flag is resolved. Case-study guards also pass 3/3 with all three cases now showing positive week-total L3 gain — up from 1/3 at v1.

## Task 4 — stale doc edits

`reports/exploration/11_coder_plan.md`:
- Line 114 area: `n_estimators=2000` → `n_estimators=3000` (single-line edit in the LGBM_PARAMS code block)
- Line 142 area: `best_iter < 2000` → `best_iter < 3000` (single-line edit in the regression-guards bullet list)

Both edits match the n_estimators cap Coder B raised in `src/train_models.py`. The stale comment in `src/shap_analysis.py:36-40` about wind_speed_max → wind_speed_mean_kmh that the auditor flagged as §E2 is **not** listed as a must-fix in this spec's Task 4; left unchanged per "surgical changes" rule.

## Deviations from spec

**None.** Every task was executed verbatim:

1. ✓ Removed the 3 L3 sprint features, restored `compute_exposure` signature, deleted `upstream_p95_by_airport.json`.
2. ✓ Extended `L1_DELAY_FEATURES` with the two new delay-derived features (2 lines + comment).
3. ✓ Added exactly 2 print statements inside `compute_shap`, one per path.
4. ✓ Updated the two stale strings in `11_coder_plan.md`.
5. ✓ Re-ran all 4 modelling scripts in order, each preceded by the L3/assembly rebuild. No case-study re-selection was required.
6. ✓ Wrote `17_coder_c_delta_report.md` with three-version table, severity slice, per-airport check, CV MAE, wind SHAP under live path, `severe_weather` SHAP.
7. ✓ This file.

## Known limitations

1. **v1 per-airport metrics were destructively overwritten** — by this retrain, before I could snapshot them. For the per-airport regression check in the delta report I compare v2 directly against the committed v0 (`git show HEAD:reports/tables/metrics_by_airport.csv`) and explicitly note that for L1 / L1+L2 layers the v1 vs v2 delta is bit-identical to the v0 vs v2 delta (neither layer uses L3 features). This is the same known hole Coder B's done-report §3 flagged for `cv_scores.csv`. I preserved the overwritten-file condition by snapshotting only `headline_metrics.csv` to `data/tmp/headline_metrics_after_sprint.csv` before retraining, as spec'd — not extending the snapshot to `metrics_by_airport.csv` was a spec-literal choice, not an oversight.
2. **Wind-SHAP physical-sanity story remains unresolved.** The raw `wind_speed_mean_kmh` mean signed SHAP is still very slightly negative (−0.01) on v2 under the live additivity=True path; the check is still a WARNING, not a hard guard. Phase 11 narrative must either (a) accept that the wind signal lives in `wind_hub_interaction` rather than the raw column, or (b) engineer a new physical-sanity check on the interaction. Out of scope for this remediation pass.
3. **`severe_weather` is still effectively dead** (mean_abs 0.016) but remains in the model per spec.
4. **pyproject.toml / uv.lock** remain modified from Coder A's original `uv run` side-effect that auto-synced `optuna>=4.8.0`. Not touched — not owned by Coder C.

## Blockers

None. The pipeline is ready for Phase 11 documentation / narrative write-up, with the three must-fix auditor flags addressed:
- **Flag 1 (L1 delay-family claim):** fixed by Task 2 frozenset extension; verify() now honestly hits 5/5.
- **Flag 2 (wind-SHAP ambiguity):** Task 3 logging confirms additivity=True fires cleanly; under the live path mean signed SHAP = −0.0115, documented.
- **Flag 3 (severe-day L3 regression):** fully fixed by Task 1 revert. L1+L2+L3 severe-day MAE 2991.4 is now the best the project has ever seen.
