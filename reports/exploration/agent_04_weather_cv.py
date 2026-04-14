"""Agent 04 — Weather feature CV experiments.

Replicates the L1+L2 LGBM CV from src/train_models.py and tests each
candidate weather feature in isolation (L1+L2 + one new feature at a time),
reporting mean MAE / std across 5 TimeSeriesSplit folds on train.parquet.

Leakage discipline:
  * all rolling/lag/diff features are computed per airport then shifted >= 1.
  * k-means regime cluster is fit on TRAINING window rows only
    (all rows of train.parquet are by definition training-window), but
    I additionally fit only on fold-training slices for the CV candidate
    to avoid any peeking across folds. The recommended "ship" version
    in the report will fit on the full 2022-01-29..2024-12-31 window —
    still leakage-safe w.r.t. the held-out 2025 test set.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean, stdev

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path("/Users/etienne/Documents/Emerging Topics Final Presentation")
TRAIN = ROOT / "data/processed/train.parquet"
FC = ROOT / "data/processed/feature_columns.json"

SEED = 42
N_SPLITS = 5

LGBM_PARAMS = dict(
    objective="regression_l1",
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

WEATHER_RAW = ["temp_mean_c", "precip_mm", "wind_speed_mean_kmh", "pressure_hpa", "humidity_pct"]


def prepare_lgbm_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = df[["airport"] + features].copy()
    out["airport"] = pd.Categorical(
        out["airport"], categories=sorted(df["airport"].unique())
    )
    return out


def add_weather_candidates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Return a copy of df with all candidate weather columns added.

    All lag/diff/roll features are computed per airport then shifted by 1
    day so the value at date t only uses info up to t-1 (leakage-safe).
    """
    df = df.sort_values(["airport", "date"]).reset_index(drop=True).copy()
    g = df.groupby("airport", sort=False)

    # 1. Threshold flags (simultaneous day) ---------------------------------
    df["wind_gte_30"] = (df["wind_speed_mean_kmh"] > 30).astype("float32")
    df["wind_gte_50"] = (df["wind_speed_mean_kmh"] > 50).astype("float32")
    df["precip_gte_10"] = (df["precip_mm"] >= 10).astype("float32")
    df["precip_gte_20"] = (df["precip_mm"] >= 20).astype("float32")
    df["pressure_lt_1000"] = (df["pressure_hpa"] < 1000).astype("float32")
    df["humidity_gte_95"] = (df["humidity_pct"] >= 95).astype("float32")

    # 7. Severe weather flag
    df["severe_weather"] = (
        (df["wind_speed_mean_kmh"] >= 40)
        | (df["precip_mm"] >= 15)
        | (df["pressure_hpa"] <= 1000)
    ).astype("float32")

    # 8. Composite storm index
    df["storm_index"] = (
        df["wind_speed_mean_kmh"]
        + 2.0 * df["precip_mm"]
        - 0.1 * (df["pressure_hpa"] - 1013.0)
    ).astype("float32")

    # 2. Day-over-day change (shift 1 to avoid leakage)
    # "change from t-2 to t-1" — strictly backward-looking.
    for col, name in [
        ("pressure_hpa", "pressure_diff_1d"),
        ("temp_mean_c", "temp_diff_1d"),
        ("wind_speed_mean_kmh", "wind_diff_1d"),
    ]:
        df[name] = g[col].diff(1).shift(1)

    # 3. Lag-1 weather
    df["wind_lag_1"] = g["wind_speed_mean_kmh"].shift(1)
    df["precip_lag_1"] = g["precip_mm"].shift(1)
    df["pressure_lag_1"] = g["pressure_hpa"].shift(1)

    # 4. Rolling, shifted by 1 so no same-day contamination
    df["wind_roll3_max"] = (
        g["wind_speed_mean_kmh"].shift(1).rolling(3, min_periods=1).max()
        .reset_index(level=0, drop=True)
    )
    df["precip_roll7_sum"] = (
        g["precip_mm"].shift(1).rolling(7, min_periods=1).sum()
        .reset_index(level=0, drop=True)
    )
    df["wind_roll7_mean"] = (
        g["wind_speed_mean_kmh"].shift(1).rolling(7, min_periods=1).mean()
        .reset_index(level=0, drop=True)
    )

    # 6. Interactions with seasonality
    is_winter = df["month"].isin([12, 1, 2]).astype("float32")
    is_summer = df["month"].isin([6, 7, 8]).astype("float32")
    df["is_winter_x_precip"] = is_winter * df["precip_mm"].fillna(0)
    df["is_summer_x_temp"] = is_summer * df["temp_mean_c"].fillna(0)
    df["is_winter_x_wind"] = is_winter * df["wind_speed_mean_kmh"].fillna(0)

    candidates: dict[str, list[str]] = {
        "wind_gte_30": ["wind_gte_30"],
        "wind_gte_50": ["wind_gte_50"],
        "precip_gte_10": ["precip_gte_10"],
        "precip_gte_20": ["precip_gte_20"],
        "pressure_lt_1000": ["pressure_lt_1000"],
        "humidity_gte_95": ["humidity_gte_95"],
        "severe_weather": ["severe_weather"],
        "storm_index": ["storm_index"],
        "pressure_diff_1d": ["pressure_diff_1d"],
        "temp_diff_1d": ["temp_diff_1d"],
        "wind_diff_1d": ["wind_diff_1d"],
        "wind_lag_1": ["wind_lag_1"],
        "precip_lag_1": ["precip_lag_1"],
        "pressure_lag_1": ["pressure_lag_1"],
        "wind_roll3_max": ["wind_roll3_max"],
        "precip_roll7_sum": ["precip_roll7_sum"],
        "wind_roll7_mean": ["wind_roll7_mean"],
        "is_winter_x_precip": ["is_winter_x_precip"],
        "is_summer_x_temp": ["is_summer_x_temp"],
        "is_winter_x_wind": ["is_winter_x_wind"],
        "threshold_bundle": [
            "wind_gte_30", "wind_gte_50", "precip_gte_10", "precip_gte_20",
            "pressure_lt_1000", "humidity_gte_95",
        ],
        "diff_bundle": ["pressure_diff_1d", "temp_diff_1d", "wind_diff_1d"],
        "roll_bundle": ["wind_roll3_max", "precip_roll7_sum", "wind_roll7_mean"],
        "top_combo": [
            "storm_index", "wind_roll3_max", "precip_roll7_sum",
            "pressure_diff_1d", "severe_weather",
        ],
    }
    return df, candidates


def fit_regime_cluster_per_fold(
    df: pd.DataFrame, train_idx: np.ndarray
) -> pd.Series:
    """Fit KMeans(k=5) on training-slice rows only; apply to all rows.
    Returns an int categorical series aligned to df.index.
    """
    cols = WEATHER_RAW
    X_all = df[cols].to_numpy(dtype="float64")
    # Impute with training-slice medians (leakage-safe)
    train_med = np.nanmedian(X_all[train_idx], axis=0)
    X_imp = np.where(np.isnan(X_all), train_med, X_all)
    scaler = StandardScaler().fit(X_imp[train_idx])
    Xs = scaler.transform(X_imp)
    km = KMeans(n_clusters=5, random_state=SEED, n_init=10).fit(Xs[train_idx])
    labels = km.predict(Xs)
    return pd.Series(labels, index=df.index, name="weather_regime")


def cv_mae(df: pd.DataFrame, features: list[str], splits, regime_fit: bool = False) -> list[float]:
    y = df["y_target"].to_numpy()
    maes: list[float] = []
    for tr_idx, val_idx in splits:
        df_use = df
        feats = features
        if regime_fit:
            # Refit regime per fold on training slice only
            regime = fit_regime_cluster_per_fold(df, tr_idx)
            df_use = df.copy()
            df_use["weather_regime"] = regime.astype("int32")
            feats = features + ["weather_regime"]
        X = prepare_lgbm_frame(df_use, feats)
        cat_feats = ["airport"]
        if regime_fit:
            X["weather_regime"] = pd.Categorical(X["weather_regime"])
            cat_feats = ["airport", "weather_regime"]
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        m = lgb.LGBMRegressor(**LGBM_PARAMS)
        m.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric="l1",
            categorical_feature=cat_feats,
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        pred = m.predict(X_val, num_iteration=m.best_iteration_)
        maes.append(float(mean_absolute_error(y_val, pred)))
    return maes


def main() -> int:
    df = pd.read_parquet(TRAIN).sort_values(["date", "airport"]).reset_index(drop=True)
    fc = json.loads(FC.read_text())
    L1 = list(fc["L1"])
    L2 = list(fc["L2"])
    base_feats = L1 + L2

    # Need to add candidates on an airport-date-sorted copy, then merge back
    df_sorted = df.sort_values(["airport", "date"]).reset_index(drop=True)
    df_sorted, candidates = add_weather_candidates(df_sorted)
    # Re-sort to (date, airport) to match train_models.py ordering exactly
    df_sorted = df_sorted.sort_values(["date", "airport"]).reset_index(drop=True)

    splits = list(TimeSeriesSplit(n_splits=N_SPLITS).split(np.arange(len(df_sorted))))

    print("[baseline] L1+L2 (current L2)")
    base_maes = cv_mae(df_sorted, base_feats, splits, regime_fit=False)
    base_mean = mean(base_maes); base_std = stdev(base_maes)
    print(f"  folds={[round(x,3) for x in base_maes]}  mean={base_mean:.3f}  std={base_std:.3f}")

    results: list[dict] = [{
        "feature": "BASELINE_L1L2",
        "fold_maes": base_maes,
        "mean_mae": base_mean,
        "std_mae": base_std,
        "delta_vs_base": 0.0,
    }]

    for name, feats in candidates.items():
        print(f"[cand] {name}")
        maes = cv_mae(df_sorted, base_feats + feats, splits, regime_fit=False)
        m, s = mean(maes), stdev(maes)
        results.append({
            "feature": name,
            "fold_maes": maes,
            "mean_mae": m,
            "std_mae": s,
            "delta_vs_base": m - base_mean,
        })
        print(f"  mean={m:.3f}  std={s:.3f}  delta={m-base_mean:+.3f}")

    # Regime cluster (fit per fold)
    print("[cand] weather_regime (kmeans k=5, fit per fold)")
    maes = cv_mae(df_sorted, base_feats, splits, regime_fit=True)
    m, s = mean(maes), stdev(maes)
    results.append({
        "feature": "weather_regime",
        "fold_maes": maes,
        "mean_mae": m,
        "std_mae": s,
        "delta_vs_base": m - base_mean,
    })
    print(f"  mean={m:.3f}  std={s:.3f}  delta={m-base_mean:+.3f}")

    out = pd.DataFrame(results)
    out.to_csv(ROOT / "data/tmp/agent_04_weather_cv.csv", index=False)
    print("\n=== Summary (sorted by delta) ===")
    print(out.sort_values("delta_vs_base").to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
