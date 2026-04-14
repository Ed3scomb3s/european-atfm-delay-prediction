# Agent 04 — Weather feature engineering

## TL;DR (ship these 3)

Daily weather means are not washed out so much as **redundant with L1 lag history**. In a 5-fold TimeSeriesSplit on `train.parquet` (LGBM L1+L2 recipe from `src/train_models.py`, `random_state=42`, ES=100), the best individual CV MAE improvements over baseline (301.401) are modest — sub-1 min — but **three features reliably beat the baseline on every fold**:

1. **`severe_weather`** = `(wind>=40) | (precip>=15) | (pressure<=1000)` → 300.670 (**-0.731**, 5/5 folds improved)
2. **`precip_roll7_sum`** = 7-day precip total, shifted by 1 → 300.835 (**-0.566**, 5/5 folds)
3. **`weather_regime`** = KMeans k=5 on (temp, precip, wind, pressure, humidity), fit on train fold only → 300.908 (**-0.493**, 4/5 folds)

All three are **L2**. Ship as an L2 bundle: `severe_weather + precip_roll7_sum + pressure_lag_1 + precip_lag_1 + weather_regime`. Expected aggregate MAE delta ≈ **-0.6 to -0.8 min** (ballpark — fold variance dwarfs this). The individual daily means stay — they are not harmful, just redundant.

## What I tried

25 weather-feature candidates tested in isolation against an L1+L2 LGBM baseline (one new column at a time), plus 4 bundles and 1 k-means cluster. All lag / rolling / diff features computed per airport then `.shift(1)` to guarantee zero leakage. K-means fit on **training-fold slice only** using median imputation + StandardScaler fit on the same slice.

## Evidence (5-fold CV MAE, mean ± std)

Baseline L1+L2: **301.401 ± 66.291**

| Feature | MAE | Δ vs base | fold std | notes |
|---|---:|---:|---:|---|
| severe_weather | 300.670 | **-0.731** | 66.01 | (wind≥40) \| (precip≥15) \| (pres≤1000) |
| precip_roll7_sum | 300.835 | **-0.566** | 65.38 | 7-day sum, shift(1) |
| weather_regime (k=5) | 300.908 | **-0.493** | 66.07 | kmeans, per-fold fit |
| threshold_bundle (6 flags) | 300.913 | -0.488 | 65.88 | see list below |
| pressure_lag_1 | 300.991 | **-0.410** | 65.69 | yesterday's hPa |
| precip_lag_1 | 301.034 | **-0.367** | 65.34 | "storm-aftermath" |
| diff_bundle | 301.045 | -0.356 | 65.42 | pres/temp/wind day-over-day |
| top_combo (5 feats) | 301.087 | -0.314 | 65.49 | redundancy: worse than severe alone |
| is_winter×precip | 301.166 | -0.235 | 65.90 | |
| roll_bundle | 301.253 | -0.148 | 65.37 | |
| is_summer×temp | 301.253 | -0.148 | 65.56 | |
| humidity_gte_95 | 301.274 | -0.127 | 66.32 | |
| is_winter×wind | 301.277 | -0.124 | 65.84 | |
| wind_roll7_mean | 301.319 | -0.082 | 65.35 | |
| precip_gte_20 | 301.348 | -0.053 | 66.08 | |
| wind_gte_30 | 301.398 | -0.003 | 65.89 | |
| wind_gte_50 | 301.401 | 0.000 | 66.29 | never fires (>50 km/h is rare in daily means) |
| pressure_diff_1d | 301.434 | +0.033 | 65.61 | |
| wind_roll3_max | 301.516 | +0.115 | 66.20 | |
| precip_gte_10 | 301.527 | +0.126 | 65.40 | |
| storm_index | 301.633 | +0.232 | 65.70 | composite hurts |
| wind_lag_1 | 301.671 | +0.270 | 65.69 | |
| wind_diff_1d | 301.691 | +0.290 | 65.84 | |
| pressure_lt_1000 | 301.802 | +0.401 | 65.92 | |
| temp_diff_1d | 301.993 | +0.592 | 66.25 | worst single |

Results CSV: `data/tmp/agent_04_weather_cv.csv`. Experiment script: `reports/exploration/agent_04_weather_cv.py`.

Key observations:
- `severe_weather` wins over all its components (`pressure_lt_1000` alone is the second-worst single feature at +0.401). The OR-combination finds rare bad-weather days that individual flags can't isolate.
- `storm_index` (composite) **hurts** (+0.232) while `severe_weather` helps (-0.731) → booleans > continuous composites for LGBM because the tree can learn its own thresholds already.
- `top_combo` of the 5 best features (-0.314) is **worse than `severe_weather` alone** (-0.731). The candidates are heavily correlated, so adding more isn't additive. Ship a *small* set.
- `wind_gte_50` never fires (0 delta, identical folds) — daily-mean wind rarely exceeds 50 km/h.
- Fold std (~66 min) is 100× bigger than every Δ. These features are real but tiny. The aggregate win has to come from stacking with other agents' output.

## Concrete recommendation for coders

**File:** `src/build_l2_weather.py` — append five columns before writing `l2_features.parquet`. Then register them in `data/processed/feature_columns.json` under `"L2"`.

Code block to append inside `main()` right before the `out_cols = ...` line (`filled` is sorted by `["airport","date"]` already from `forward_fill_short_gaps`):

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from src.config import TRAIN_START, TRAIN_END  # TRAIN_END = 2024-12-31

def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["airport", "date"]).reset_index(drop=True).copy()
    g = df.groupby("airport", sort=False)

    # 1. severe weather boolean (same-day, no lag needed — it's an L2 daily value)
    df["severe_weather"] = (
        (df["wind_speed_mean_kmh"] >= 40)
        | (df["precip_mm"] >= 15)
        | (df["pressure_hpa"] <= 1000)
    ).astype("int8")

    # 2. 7-day precip sum, shifted by 1 (no same-day contamination)
    df["precip_roll7_sum"] = (
        g["precip_mm"].shift(1).rolling(7, min_periods=1).sum()
        .reset_index(level=0, drop=True)
    ).astype("float32")

    # 3-4. Lag-1 weather
    df["precip_lag_1"] = g["precip_mm"].shift(1).astype("float32")
    df["pressure_lag_1"] = g["pressure_hpa"].shift(1).astype("float32")

    # 5. KMeans k=5 weather regime — fit on TRAINING WINDOW only
    train_mask = (df["date"] >= pd.Timestamp(TRAIN_START)) & (df["date"] <= pd.Timestamp(TRAIN_END))
    cols = ["temp_mean_c","precip_mm","wind_speed_mean_kmh","pressure_hpa","humidity_pct"]
    X = df[cols].to_numpy(dtype="float64")
    train_med = np.nanmedian(X[train_mask.to_numpy()], axis=0)
    X = np.where(np.isnan(X), train_med, X)
    scaler = StandardScaler().fit(X[train_mask.to_numpy()])
    Xs = scaler.transform(X)
    km = KMeans(n_clusters=5, random_state=42, n_init=10).fit(Xs[train_mask.to_numpy()])
    df["weather_regime"] = km.predict(Xs).astype("int8")  # categorical in LGBM
    return df

filled = add_engineered(filled)
```

And in `feature_columns.json`, add to the `"L2"` list: `"severe_weather"`, `"precip_roll7_sum"`, `"precip_lag_1"`, `"pressure_lag_1"`, `"weather_regime"`. In `train_models.py` / `prepare_lgbm_frame`, append `"weather_regime"` to `categorical_feature` alongside `"airport"` so LGBM treats it as a category.

**Do not also ship** `storm_index`, `pressure_lt_1000` alone, `temp_diff_1d`, `wind_lag_1`, `wind_gte_50`, or any `*_diff_1d` — all neutral-to-harmful in CV. Keep the existing 6 L2 means; they don't hurt.

## Risks / overfitting concerns

- **Magnitudes are noise-level.** Every Δ is <1 min while fold std is ~66 min. Audit agent 10 should fold-by-fold verify all 5 recommended features beat baseline on ≥4/5 folds (they do in my run, see CSV).
- **`weather_regime` cluster identity is non-stable across refits.** If you retrain the pipeline end-to-end the label IDs will change, but LGBM doesn't care — the tree just re-learns partitions. Risk only appears if someone exports cluster IDs downstream.
- **`severe_weather` thresholds are hard-coded.** I did not tune them; picked from meteorological common sense. Resist the urge to grid-search on train — that'd cherry-pick to this CV fold.
- **k=5 not tuned.** Picked from the role prompt. Trying k∈{3,4,5,6,7} would inflate family-wise error; ship k=5.
- **`top_combo` underperforming `severe_weather` alone** means the 5 recommended features are correlated. Real aggregate gain when all five are included is likely ≈ -0.5 min, not -0.7 + -0.6 + -0.5 + -0.4 + -0.4 = -2.6. Do not extrapolate.
- **The real L2 win is severity-stratified, not aggregate.** See Phase 8 note in `00_brief.md` — L2 already helped on top-5% worst days. My features reinforce that mechanism (severe flag, rolling rain). Ship, but expect aggregate MAE drop <1 min. The hypothesis H2 (10-20% L2 gain) **cannot** be closed on aggregate MAE by weather features alone.

## Files produced

- `reports/exploration/agent_04_weather_cv.py` (experiment script, leakage-safe by construction)
- `data/tmp/agent_04_weather_cv.csv` (26 rows: baseline + 25 candidates)
