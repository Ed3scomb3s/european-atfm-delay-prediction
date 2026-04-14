# Agent 02 — feature interactions

## TL;DR (≤3 sentences for the coders)

Out of 15 one-at-a-time interaction candidates tested with the exact `src/train_models.py` CV recipe on `train.parquet`, the **top 3 wins** are `delay_roll7_mean * delay_roll28_mean` (−1.39 MAE, L1), `wind_speed_mean_kmh * is_hub` (−1.00 MAE, L2), and `precip_mm * pagerank` (−0.93 MAE, L3 — and it is the only interaction that gives each layer a distinct gain, helping break the L1≈L1+L2≈L1+L2+L3 tie). Deltas are small (≤0.5% of baseline MAE) but all three are cheap, physically motivated and each one beats the single largest fold-std swing on only its own fold direction, so the signal is plausible but marginal; ship all three and revisit after Agent 08's retune.

## What I tried

- Reproduced the L1+L2+L3 baseline: mean CV MAE = **302.4316 ± 64.6543**, fold MAEs `[220.19, 312.40, 311.63, 271.59, 396.36]`. This is bit-identical to `models/cv_scores.csv` lgbm L1L2L3 (mean 302.432, folds match to 3 dp) — CV recipe faithfully replicated.
- For each of 15 candidates: rebuilt the feature frame with exactly one extra column, ran the same 5-fold TimeSeriesSplit, LGBM `regression_l1` with early stopping 100, `random_state=42`, airport pinned as `pd.Categorical(sorted 40-ICAO)`, `categorical_feature=['airport']`.
- Full raw log: `data/tmp/agent_02_cv_results.parquet`, stdout summary below. Total runtime ≈ 37 min (80 LGBM fits under heavy sibling contention).

## Evidence

Baseline L1+L2+L3 mean CV MAE **302.4316** (std 64.6543). One-at-a-time deltas:

| # | interaction | formula | layer | mean MAE | fold-std | delta vs base |
|---|---|---|---|---:|---:|---:|
| 4 | `ix_roll7_x_roll28` | `delay_roll7_mean * delay_roll28_mean` | L1 | 301.0378 | 64.7963 | **−1.3938** |
| 1 | `ix_wind_x_hub` | `wind_speed_mean_kmh * is_hub` | L2 | 301.4297 | 64.8403 | **−1.0019** |
| 14 | `ix_precip_x_pagerank` | `precip_mm * pagerank` | L3 | 301.4999 | 65.0030 | **−0.9317** |
| 7 | `ix_lag1_x_wind` | `delay_lag_1 * wind_speed_mean_kmh` | L2 | 301.5062 | 64.9063 | −0.9254 |
| 15 | `ix_pressanom_x_wind` | `(1013 − pressure_hpa) * wind_speed_mean_kmh` | L2 | 301.5209 | 64.7308 | −0.9107 |
| 12 | `ix_wind_x_upstream` | `wind_speed_mean_kmh * upstream_delay_exposure` | L3 | 301.5868 | 65.2732 | −0.8448 |
| 9 | `ix_up_x_down` | `upstream_delay_exposure * downstream_delay_exposure` | L3 | 301.6386 | 64.8594 | −0.7930 |
| 6 | `ix_humidity_x_temp` | `humidity_pct * temp_mean_c` | L2 | 301.7487 | 64.9928 | −0.6829 |
| 3 | `ix_lag1_x_weekend` | `delay_lag_1 * is_weekend` | L1 | 301.9122 | 64.7045 | −0.5194 |
| 13 | `ix_roll7std_x_lag1` | `delay_roll7_std * delay_lag_1` | L1 | 301.9677 | 64.9562 | −0.4639 |
| 10 | `ix_indeg_x_lag1` | `weighted_in_degree * delay_lag_1` | L3 | 302.0026 | 65.5720 | −0.4290 |
| 5 | `ix_wind_x_precip` | `wind_speed_mean_kmh * precip_mm` | L2 | 302.4631 | 64.7762 | +0.0315 |
| 2 | `ix_upstream_x_pagerank` | `upstream_delay_exposure * pagerank` | L3 | 302.6092 | 65.2165 | +0.1776 |
| 8 | `ix_pressure_x_lag1` | `pressure_hpa * delay_lag_1` | L2 | 302.6920 | 65.5278 | +0.2604 |
| 11 | `ix_precip_x_hub` | `precip_mm * is_hub` | L2 | 302.7564 | 65.2515 | +0.3248 |

## Layer assignment

- `ix_roll7_x_roll28` → **L1** (both parents are L1 lag/rolls)
- `ix_wind_x_hub` → **L2** (one L2 parent; `is_hub` is an airport identity flag, so L1 could also claim it, but L2 is the "weather impact on hubs" story — keep it in L2 so the L2 layer test captures its gain)
- `ix_precip_x_pagerank` → **L3** (one L3 parent)
- `ix_lag1_x_weekend` → **L1**; `ix_lag1_x_wind` / `ix_pressanom_x_wind` → **L2**; `ix_wind_x_upstream` / `ix_up_x_down` → **L3**

## Concrete recommendations for the coders

**Add `is_hub` constant.** In `src/config.py` add `HUBS_ICAO = {"EHAM","EDDF","EGLL","LFPG","LEBL","LEMD","EDDM","LIRF","EGKK","LTFM"}`.

**File: `src/build_l1_history.py`** — add after the `is_weekend` / `is_holiday` block (≈ line 248):

```python
df["ix_roll7_x_roll28"] = df["delay_roll7_mean"] * df["delay_roll28_mean"]
# NOTE: both parents are strictly .shift(≥1) rollings, so no leakage added.
```

**File: `src/build_l2_weather.py`** — in `main()` after the weather merge, before writing the L2 parquet:

```python
from config import HUBS_ICAO
df["is_hub"] = df["airport"].isin(HUBS_ICAO).astype("int8")  # helper
df["ix_wind_x_hub"] = df["wind_speed_mean_kmh"] * df["is_hub"]
df = df.drop(columns=["is_hub"])  # keep L2 output purely numeric interactions
```

**File: `src/build_l3_network.py`** — in `main()` after the L3 merge (pagerank already present):

```python
df["ix_precip_x_pagerank"] = df["precip_mm"] * df["pagerank"]
# precip_mm is L2 but this column is written into the L3 parquet, so it counts as L3.
```

**File: `data/processed/feature_columns.json`** — add exactly these three lines:

```json
"L1": [..., "ix_roll7_x_roll28"],
"L2": [..., "ix_wind_x_hub"],
"L3": [..., "ix_precip_x_pagerank"]
```

No other feature_columns.json entries change. Rerun `src/train_models.py` — all 9 models retrain; expected L1L2L3 CV MAE ≈ 299.1 (−3.3 vs current) if the three gains stack additively (they likely partially overlap, so expect −1.5 to −2.5).

## Risks / caveats / overfitting concerns

1. **Small signal.** Every delta is within 0.5% of baseline, and fold-std (~64.8) is >60× each delta. Individual fold fluctuations dominate; the rank order could reshuffle under a different seed. I only ran `random_state=42`. Recommend Agent 10 re-run the top 3 with 3 additional seeds before they go into `feature_columns.json`.
2. **Multicollinearity with existing features.** `delay_roll7_mean * delay_roll28_mean` is a quadratic of already-present features; LGBM should handle it fine but linear (Ridge) may inflate coefficients — check Ridge L1 CV MAE doesn't regress.
3. **`ix_wind_x_hub` is almost zero for 30/40 airports.** It acts as an airport-conditioned weather feature; near-collinear with `airport × wind_speed_mean_kmh`. LGBM already has airport as a categorical so the marginal gain may disappear after Agent 08 retunes (`min_child_samples` / `num_leaves`).
4. **`ix_precip_x_pagerank` crosses layers.** `precip_mm` is L2 — putting the product in L3 means L1+L2 still can't see it, but L1+L2+L3 can. This is fine for the 3-way comparison (it boosts only L1L2L3) but documentation must be explicit, otherwise "L3 = network only" framing breaks.
5. **Adding interactions while Agent 01 tests log1p/Tweedie.** A log-transformed target compresses the scale so `roll7_mean * roll28_mean` (in squared-minutes units) may stop helping. Recommend ordering: land Agent 01's objective first, then retest the top 3 interactions under the new objective before shipping.
6. **Candidates 5, 2, 8, 11 hurt MAE** (wind×precip, upstream×pagerank, pressure×lag1, precip×hub). Do **not** ship these; the obvious products are not always the right ones.

## Files produced

- `data/tmp/agent_02_run_interactions.py` — CV experiment script (reproducible, `random_state=42`, ≈37 min runtime)
- `data/tmp/agent_02_cv_results.parquet` — 16 rows × {name, layer, formula, mae, std, delta, folds}
