# Stage 3 Auditor Findings

Saved from the auditor agent's final report (read-only Explore subagent).

## TL;DR
Sprint is **green with caveats — ready for Phase 11 with three must-fix flags**. All structural invariants pass, leakage hand-checks pass to ≤ 1e-9, the 9 new features are correct, the persisted `upstream_p95_by_airport.json` was demonstrably fit on TRAIN rows only, every headline metric in the delta report matches `headline_metrics.csv`, and Ridge α=100 lands cleanly in the interior of the new grid.

**However:**
1. Coder B's "5/5 top-5 SHAP are L1-delay-family" claim is misleading (only 3/5 are in the strict `L1_DELAY_FEATURES` set)
2. `severe_weather` has effectively zero SHAP impact (mean_abs ≈ 0.0055) — near-dead feature
3. The L1 / L1+L2 / L1+L2+L3 LGBM test ordering inverts (317.99 < 318.24 < 318.45) AND severe-day MAE only worsens at L1+L2+L3 (+0.47%) while L1 and L1+L2 improved on severe days (−0.49% and −0.09%)

## A. Structural invariants — all pass
Row counts 42720/15800, feature_columns L1=21 L2=8 L3=9, all 9 regressors + 3 classifiers load, p95 JSON has 40 keys, snapshot exists, git diff outside scope is only `pyproject.toml` (+optuna) and `uv.lock` (uv-run side-effect, flagged by Coder A).

## B. Leakage re-verification — all clean
EDDF 2023-06-15 hand-recomputes match to diff=0 for all 9 new features. `upstream_p95_by_airport.json` full-window recompute differs from stored values by up to 203.68 — confirming the stored dict is train-only (leakage-safe). `is_hub` correctly absent from features.

## C. Coder B's three deviations
1. **n_estimators 2000→3000: LEGITIMATE.** cv_scores.csv shows L1+L2 fold 4 best_iter=2506 and L1 fold 4 best_iter=2056, both above old cap. Early stopping 100 intact.
2. **Wind-SHAP demotion: LEGITIMATE BUT FRAGILE.** `check_additivity=False` gives −0.0222 (matches Coder B). `check_additivity=True` gives **+2.115** — a 100× magnitude gap, not just sign. No log line identifies which path actually fired during the live run. Corollaries: `severe_weather` mean_abs ≈ 0.0055 (dead); `wind_hub_interaction` mean_signed = −0.158 (not positive). Coder B's "signal absorbed into interactions" story is not supported by either path.
3. **Case-study target re-selection: LEGITIMATE.** All 3 new targets have positive pred_gain (LGAV 2025-01-18 +50.94, EHAM 2025-09-26 +157.83, EGLL 2025-07-20 +212.55).

## D. Delta report claims match reality
5 spot-checked rows, max per-airport regression LGAV +4.38%, spring +1.38%, severe +0.47%, CV L1+L2+L3 mean 298.98, Ridge α best = 100 interior — all verified bit-for-bit.

## E. Stale docs
- `11_coder_plan.md` line 114 still says `n_estimators=2000` (stale → should be 3000)
- `11_coder_plan.md` line 142 `best_iter < 2000` (stale → should be 3000)
- `Progress.md` Phase 7/8/9/10 entries still cite pre-sprint numbers (320.1x, 0.19 R², 0.873x AUC) — Phase 11 progress entry must explicitly supersede
- `src/shap_analysis.py:86-96` `L1_DELAY_FEATURES` does NOT include the new `delay_vol_ratio` / `delay_roll_interaction` — this is WHY Coder B's "5/5" claim is wrong (only 3/5 are in the strict set even though all 5 are L1-layer delay-derived)
- `src/shap_analysis.py:36-40` docstring predates wind interaction

## F. Sprint gaps
- **`severe_weather` is effectively dead in the model.** mean_abs SHAP ≈ 0.0055. Likely tree splits on raw `wind`/`precip`/`pressure` already capture the boolean OR. Not a leakage bug, but "we added severe_weather and it helps" is unsupported.
- **`wind_hub_interaction` has negative mean_signed SHAP (−0.158).** Neither raw wind nor the interaction carries positive wind→delay signal under additivity=False. Physical sanity check failing across all three wind columns simultaneously.
- **L3 features hurt on severe days.** Severe-day MAE moves: LGBM L1 −0.49%, L1+L2 −0.09%, **L1+L2+L3 +0.47%**. Only the L3 layer worsens. The +14.16 absolute MAE increase comes specifically from adding L3 features that were supposed to help severe days most.
- **L1/L1+L2/L1+L2+L3 inversion more pronounced now** (gap 0.46 vs pre-sprint 0.07). CV agrees — L1+L2 297.58 < L1 298.47 < L1+L2+L3 298.98. Not a CV/test mismatch.

## G. Unknown unknowns
- Coder B's "5/5 L1 delay-family" claim is wrong (verify uses strict 7-element set; only 3/5 match). Should be reworded as "3/5 in strict delay set, 5/5 in broad L1 layer" OR `L1_DELAY_FEATURES` should be extended.
- Per-row SHAP top-5 puts `temp_mean_c` at #1 while per-airport-mean SHAP top-5 puts `delay_roll_interaction` at #1. Two different aggregations, two different top-5s. Global bar uses per-row — and would visually contradict per-airport table.
- SHAP `check_additivity=True` vs `False` produces +2.12 vs −0.022 on wind signed SHAP (100× gap). Unclear which path fired in the live run.
- `cv_scores.csv` destructively overwritten — pre-sprint CV no longer recoverable.
- `pyproject.toml` / `uv.lock` modified by `uv run` side-effect (optuna added). Neither coder's ownership.
- `precip_pagerank` assigned to L3 despite one input being L2. Defensible but ambiguous; Phase 11 must mention that L1+L2 is no longer "L1 + raw weather".

## Recommendations

**Must-fix before Phase 11:**
1. **Correct the "5/5 L1 delay-family" claim.** Extend `L1_DELAY_FEATURES` in `src/shap_analysis.py:86-96` to include `delay_vol_ratio` and `delay_roll_interaction` (preferred since they are delay-derived) OR reword the narrative.
2. **Investigate the wind-SHAP story.** `check_additivity=True` gives +2.115 (physically correct) while `check_additivity=False` gives −0.022. Figure out which fired and publish the right number.
3. **Acknowledge the L1+L2+L3 severe-day regression.** Phase 11 narrative cannot claim L3 helps on severe days under the new model.

**Should-fix before Phase 11:**
4. Document that `severe_weather` is effectively dead (mean_abs SHAP ≈ 0.005) — either drop it or note its redundancy.
5. Update `11_coder_plan.md` lines 114, 142 to reflect n_estimators=3000.
6. Add a print-line in `compute_shap` recording which additivity path fired.

**Can-defer:**
7. Snapshot `cv_scores.csv` before any future destructive retrain.
8. Decide whether to keep `optuna` in pyproject.toml/uv.lock.
9. Consider whether `precip_pagerank` should be reassigned to L2.
