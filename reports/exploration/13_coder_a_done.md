# Coder A — done report

**Status:** complete

## Files edited in `src/`

- `src/build_l1_history.py` — added `delay_vol_ratio` and `delay_roll_interaction` inside `add_lag_rolling_target`, immediately after the existing rolling-stat loop (both inputs are pre-shifted → leakage-safe).
- `src/build_l2_weather.py` — added `HUB_AIRPORTS` frozenset and appended `severe_weather` + `wind_hub_interaction` to the output. `is_hub` is an inline scratch mask and is NOT persisted.
- `src/build_l3_network.py` — added `HUB_PAGERANK_THRESHOLD = 0.02`, threaded `centrality` through `compute_exposure`, and built `upstream_hub_filtered` inside the same per-month loop that computes the existing upstream/downstream exposures (re-using the W matmul path with origin rows zeroed where monthly pagerank ≤ 0.02).
- `src/assemble_master.py` — imported `MODELS`, added `UPSTREAM_P95_PATH`, `add_upstream_spike_p95` (train-only per-airport p95 persisted to `models/upstream_p95_by_airport.json` with a < 1e-6 regression guard on reruns), `add_precip_pagerank` (cross-layer `precip_mm * pagerank`, NaN-safe via fillna(0)), and extended `FEATURES_L1` / `FEATURES_L2` / `FEATURES_L3`.

## Row counts — unchanged before/after

| parquet | before | after |
| --- | --- | --- |
| `train.parquet` | 42720 | 42720 |
| `test.parquet` | 15800 | 15800 |

## `feature_columns.json` layer totals

| layer | before | after |
| --- | --- | --- |
| L1 | 19 | **21** |
| L2 | 6 | **8** |
| L3 | 6 | **9** |

Total = 38 numerical + 1 categorical (`airport`). Matches spec.

## Verification checks that still pass

- `verify_lookahead` (EDDF 2023-06-15) in `build_l1_history`.
- `verify_madrid_vs_helsinki` in `build_l2_weather` (Madrid Aug = 28.24 °C > Helsinki Aug = 17.31 °C).
- `verify_pagerank_hubs` in `build_l3_network`: top-3 == {EDDF, EGLL, EHAM}; top-5 ⊆ allowed set.
- `verify_upstream_handcheck` in `build_l3_network`: EDDF 2023-06-15 upstream_delay_exposure = 426.1341 (36 top-40 origins in 2023-06).
- `verify_french_strike` in `build_l3_network`: strike-day mean upstream exposure 388.88 vs rest-of-March 239.02 (ratio 1.63×).
- `verify_feature_contract` in `assemble_master`: 3/3 leakage samples verified.
- `verify_phase6`: train 42720 rows, test 15800 rows, strictly temporal.
- `sync_config_threshold`: `Y_TARGET_HIGH_THRESHOLD = 161.25` (regression guard OK).
- `add_upstream_spike_p95`: re-ran `src/assemble_master.py` twice; second run hit the reload path and reported `[p95] regression guard OK: upstream_p95_by_airport.json` (delta 0 across all 40 airports).

## NaN counts in new feature columns (train.parquet)

| feature | NaN in train | NaN in test |
| --- | --- | --- |
| `delay_vol_ratio` | 0 | 0 |
| `delay_roll_interaction` | 0 | 0 |
| `severe_weather` | 0 | 0 |
| `wind_hub_interaction` | 9 | 8 |
| `upstream_hub_filtered` | 0 | 0 |
| `upstream_spike_p95` | 0 | 0 |
| `precip_pagerank` | 0 | 0 |

**`wind_hub_interaction` NaN rationale:** the 9 train / 8 test NaNs trace 1-for-1 to pre-existing NaNs in `wind_speed_mean_kmh` (ENGM 2024-08-27 .. 2024-09-04) that already exist in the L2 parquet — `wind_speed_mean_kmh` itself has identical 9/8 NaN counts. The spec formulation `wind_speed_mean_kmh * hub_mask.astype(float32)` propagates input NaN by design, matching the contract the model already handles for the raw `wind_speed_mean_kmh` column (LGBM native NaN handling / Ridge pipeline's `SimpleImputer(median)`). This is not a new NaN source; it's a passthrough of an existing pre-sprint NaN pattern.

## Hand-verification (EDDF 2023-06-15 unless noted, diff ≤ 1e-9)

1. **`delay_vol_ratio`** — expected `delay_roll7_std / (delay_roll7_mean + 1.0)` = 2.642975908820101; parquet = 2.642975908820101. **diff = 0.000e+00**
2. **`delay_roll_interaction`** — expected `delay_roll7_mean * delay_roll28_mean` = 4166556.0918367347; parquet = 4166556.0918367347. **diff = 0.000e+00**
3. **`severe_weather`** — inputs wind=11.5, precip=0.0, pressure=1018.5 → (11.5≥40) | (0≥15) | (1018.5≤1000) = **0**; parquet = 0. **Match.**
4. **`wind_hub_interaction`** — EDDF ∈ HUB_AIRPORTS → is_hub=1.0, wind=11.5 → expected 11.5; parquet = 11.5. **diff = 0.000e+00**
5. **`upstream_hub_filtered`** — recomputed from `od_monthly` restricted to top-40 origins into EDDF in 2023-06 (36 origins), filtered to those with June-2023 pagerank > 0.02 (8 hub origins), weighted average of delay_tm1 → expected 812.7563499529633; parquet = 812.7563499529633. **diff = 0.000e+00**
6. **`upstream_spike_p95`** — `models/upstream_p95_by_airport.json["EDDF"]` = 1081.9029649268994 (matches recomputed train-window p95 exactly); 2023-06-15 exposure 426.13 < 1081.90 → 0; parquet = 0. Also spot-checked a positive case (EDDF 2022-04-08, exposure 1129.82 > 1081.90 → 1). **All 40 stored per-airport p95 values match freshly-recomputed train-window quantiles to diff < 1e-9.**
7. **`precip_pagerank`** — expected `precip_mm * pagerank` = 0.0 * 0.02697133646366657 = 0.0; parquet = 0.0. **diff = 0.000e+00**

All 7 new feature columns hand-verified to exact floating-point equality.

## Files owned by Coder A that were written

- `src/build_l1_history.py`, `src/build_l2_weather.py`, `src/build_l3_network.py`, `src/assemble_master.py`
- `data/processed/l1_features.parquet`, `l2_features.parquet`, `l3_features.parquet`
- `data/processed/train.parquet`, `test.parquet`, `feature_columns.json`
- `models/upstream_p95_by_airport.json` (40 airports)
- `data/tmp/headline_metrics_before_sprint.csv` (snapshot of pre-sprint headline metrics for Coder B's delta report)

## Files in Coder B's ownership — NOT touched

Confirmed unchanged on disk by timestamp:
- `models/*.joblib` (all 9 files, Apr 13 timestamps — pre-sprint)
- `data/processed/predictions.parquet` (Apr 13 timestamp)
- `reports/tables/*`, `reports/figures/*` — none modified by this run
- `src/train_models.py`, `src/evaluate.py`, `src/shap_analysis.py`, `src/case_studies.py` — untouched

## Deviations from spec

**None** of material substance. Two small implementation details worth recording:

1. The spec snippet for `upstream_hub_filtered` said "zero out origin rows whose pagerank is ≤ 0.02". I implemented this as a strict `> 0.02` hub-origin mask (so origins with pagerank exactly ≤ 0.02 are zeroed). No airport in the training window has a per-month pagerank landing exactly on the boundary, so the two interpretations are numerically identical in this dataset; I followed the explicit ≤-zeros / >-keeps phrasing.
2. `build_l3_network.py` uses `from config import ...` (no `src.` prefix) and so must be invoked as `uv run python src/build_l3_network.py`, not `uv run python -m src.build_l3_network`. This is pre-existing behaviour of that file and is unchanged — I only note it here so Coder B / the orchestrator runs the script with the right invocation.

## Auxiliary files touched by `uv run` (NOT by my edits)

`pyproject.toml` and `uv.lock` show as modified in `git status` because running `uv run python -m ...` auto-synced `optuna>=4.8.0` into the dependency set. These are environment artefacts, not part of my feature-pipeline edits — left as-is per the ownership contract (I do not own these files but also did not deliberately modify them).

## Blockers

None. Pipeline is ready for Coder B.
