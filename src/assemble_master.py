"""Phase 6 — Master dataset assembly.

Inputs
------
  data/interim/calendar.parquet        (40 × 1492 = 59 680 rows)
  data/processed/l1_features.parquet   (27 cols, inc. y_target)
  data/processed/l2_features.parquet   (8 cols)
  data/processed/l3_features.parquet   (8 cols)
  data/interim/l1_clean.parquet        (used only by the leakage spot-check)

Outputs
-------
  data/processed/train.parquet         (2022-01-29..2024-12-31)
  data/processed/test.parquet          (2025-01-01..2026-01-31, − 40 last-day rows)
  data/processed/feature_columns.json  (layer membership + targets + threshold)

Regression guards (fail-loud)
-----------------------------
  * Every input parquet has exactly EXPECTED_ROWS rows and 40 unique airports.
  * Left-join on (airport, date) never expands or leaves orphan rows.
  * Exactly EXPECTED_DROPS rows are removed
    (40 last-day-per-airport + 40 × 28 first-28-days-per-airport = 1 160).
  * y_target_high_threshold recomputed from the training window equals the
    constant in config.Y_TARGET_HIGH_THRESHOLD to 1e-9 on every rerun. First
    run writes the sentinel `None` back to config.py with the computed float.
  * Feature/metadata contract: target columns never appear in any feature list,
    and same-day fields (y, arrivals, departures, is_imputed) are metadata —
    see Phase 6 Q3 in Progress.md for the strict "t-1 or earlier" rationale.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import config as config_module
from config import (
    DATA_INTERIM,
    DATA_PROCESSED,
    N_AIRPORTS,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    Y_TARGET_HIGH_THRESHOLD,
)

# ---- regression-guard constants (verified in Phases 1-5) ----
EXPECTED_ROWS = 59_680            # 40 airports × 1492 days
EXPECTED_AIRPORTS = 40
ROLL_WINDOW = 28                  # Phase 3 longest rolling window
EXPECTED_DROPS = EXPECTED_AIRPORTS + EXPECTED_AIRPORTS * ROLL_WINDOW  # 1 160
EXPECTED_FINAL_ROWS = EXPECTED_ROWS - EXPECTED_DROPS                  # 58 520

# ---- feature-column contract (Phase 6 Q3, strict t-1 interpretation) ----
FEATURES_L1 = [
    "delay_lag_1", "delay_lag_2", "delay_lag_7",
    "delay_roll7_mean", "delay_roll7_std",
    "delay_roll28_mean", "delay_roll28_std",
    "arr_roll7_mean", "arr_roll7_std",
    "arr_roll28_mean", "arr_roll28_std",
    "dep_roll7_mean", "dep_roll7_std",
    "dep_roll28_mean", "dep_roll28_std",
    "dow", "month", "is_weekend", "is_holiday",
    # Phase 11 sprint (Agent 03, Agent 02).
    "delay_vol_ratio", "delay_roll_interaction",
]
FEATURES_L2 = [
    "temp_mean_c", "precip_mm", "wind_speed_mean_kmh",
    "pressure_hpa", "humidity_pct", "weather_imputed",
    # Phase 11 sprint (Agent 04, Agent 02).
    "severe_weather", "wind_hub_interaction",
]
FEATURES_L3 = [
    "weighted_in_degree", "weighted_out_degree", "pagerank",
    "louvain_community_size",
    "upstream_delay_exposure", "downstream_delay_exposure",
]
CATEGORICAL = ["airport"]
METADATA = [
    "date", "country", "y", "arrivals", "departures", "is_imputed",
    "y_target", "y_target_high",
]
TARGET_REG = "y_target"
TARGET_CLS = "y_target_high"

CONFIG_PATH = Path(__file__).resolve().parent / "config.py"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cal = pd.read_parquet(DATA_INTERIM / "calendar.parquet")
    l1 = pd.read_parquet(DATA_PROCESSED / "l1_features.parquet")
    l2 = pd.read_parquet(DATA_PROCESSED / "l2_features.parquet")
    l3 = pd.read_parquet(DATA_PROCESSED / "l3_features.parquet")
    for name, df in [("calendar", cal), ("l1", l1), ("l2", l2), ("l3", l3)]:
        if len(df) != EXPECTED_ROWS:
            raise ValueError(
                f"{name} has {len(df)} rows, expected {EXPECTED_ROWS}"
            )
        dupes = df[df.duplicated(["airport", "date"], keep=False)]
        if len(dupes) > 0:
            raise ValueError(
                f"{name} has {len(dupes)} duplicate (airport, date) keys; "
                f"head:\n{dupes.head().to_string()}"
            )
        n_air = df["airport"].nunique()
        if n_air != EXPECTED_AIRPORTS:
            raise ValueError(
                f"{name} has {n_air} unique airports, expected {EXPECTED_AIRPORTS}"
            )
    return cal, l1, l2, l3


def join_all(
    cal: pd.DataFrame, l1: pd.DataFrame, l2: pd.DataFrame, l3: pd.DataFrame
) -> pd.DataFrame:
    df = cal.merge(
        l1, on=["airport", "date"], how="left",
        validate="one_to_one", indicator="_l1_merge",
    )
    missing = df[df["_l1_merge"] == "left_only"][["airport", "date"]]
    if len(missing) > 0:
        raise ValueError(
            f"{len(missing)} calendar rows have no L1 match:\n"
            f"{missing.head(10).to_string()}"
        )
    df = df.drop(columns=["_l1_merge"])

    df = df.merge(
        l2, on=["airport", "date"], how="left",
        validate="one_to_one", indicator="_l2_merge",
    )
    missing = df[df["_l2_merge"] == "left_only"][["airport", "date"]]
    if len(missing) > 0:
        raise ValueError(
            f"{len(missing)} rows have no L2 match:\n"
            f"{missing.head(10).to_string()}"
        )
    df = df.drop(columns=["_l2_merge"])

    df = df.merge(
        l3, on=["airport", "date"], how="left",
        validate="one_to_one", indicator="_l3_merge",
    )
    missing = df[df["_l3_merge"] == "left_only"][["airport", "date"]]
    if len(missing) > 0:
        raise ValueError(
            f"{len(missing)} rows have no L3 match:\n"
            f"{missing.head(10).to_string()}"
        )
    df = df.drop(columns=["_l3_merge"])

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"post-join row count {len(df)} != expected {EXPECTED_ROWS}"
        )
    return df


def drop_unusable(df: pd.DataFrame) -> pd.DataFrame:
    mask_target_nan = df["y_target"].isna()
    mask_roll_nan = df["delay_roll28_mean"].isna()
    drop_mask = mask_target_nan | mask_roll_nan
    n_target = int(mask_target_nan.sum())
    n_roll = int(mask_roll_nan.sum())
    n_overlap = int((mask_target_nan & mask_roll_nan).sum())
    n_drop = int(drop_mask.sum())
    out = df.loc[~drop_mask].copy()
    print(
        f"[drop] target-NaN={n_target}  roll28-NaN={n_roll}  "
        f"overlap={n_overlap}  total_drop={n_drop}  remaining={len(out)}"
    )
    if n_drop != EXPECTED_DROPS:
        raise AssertionError(
            f"dropped {n_drop} rows, expected exactly {EXPECTED_DROPS} "
            f"(target-NaN={n_target}, roll28-NaN={n_roll}, overlap={n_overlap}). "
            "Phase 1 calendar length or Phase 3 rolling-window size may have drifted."
        )
    if len(out) != EXPECTED_FINAL_ROWS:
        raise AssertionError(
            f"post-drop rows {len(out)} != expected {EXPECTED_FINAL_ROWS}"
        )
    # Every airport must still be present after the drop.
    if out["airport"].nunique() != EXPECTED_AIRPORTS:
        missing_air = set(df["airport"].unique()) - set(out["airport"].unique())
        raise AssertionError(
            f"drop emptied airports: {sorted(missing_air)}"
        )
    return out


def compute_threshold(df: pd.DataFrame) -> tuple[float, int]:
    train_mask = (df["date"] >= pd.Timestamp(TRAIN_START)) & (
        df["date"] <= pd.Timestamp(TRAIN_END)
    )
    train_y = df.loc[train_mask, "y_target"]
    nan_count = int(train_y.isna().sum())
    if nan_count > 0:
        raise ValueError(
            f"{nan_count} NaN in train y_target after drops — contract violated"
        )
    threshold = float(train_y.quantile(0.75))
    return threshold, int(train_mask.sum())


def sync_config_threshold(threshold: float) -> None:
    """First run: replace the `None` sentinel in config.py with the float.
    Subsequent runs: recomputed value must match the constant to 1e-9."""
    if Y_TARGET_HIGH_THRESHOLD is None:
        text = CONFIG_PATH.read_text()
        new_text, n = re.subn(
            r"^Y_TARGET_HIGH_THRESHOLD = None\b",
            f"Y_TARGET_HIGH_THRESHOLD = {threshold!r}",
            text,
            count=1,
            flags=re.MULTILINE,
        )
        if n != 1:
            raise RuntimeError(
                "Could not find `Y_TARGET_HIGH_THRESHOLD = None` sentinel in "
                f"{CONFIG_PATH}. Restore the sentinel before rerunning."
            )
        CONFIG_PATH.write_text(new_text)
        print(f"[config] wrote Y_TARGET_HIGH_THRESHOLD = {threshold!r}")
    else:
        delta = abs(threshold - Y_TARGET_HIGH_THRESHOLD)
        if delta > 1e-9:
            raise AssertionError(
                f"y_target_high_threshold regression: recomputed {threshold!r}, "
                f"config has {Y_TARGET_HIGH_THRESHOLD!r} "
                f"(|delta|={delta:.3e})"
            )
        print(
            f"[config] regression guard OK: "
            f"Y_TARGET_HIGH_THRESHOLD = {Y_TARGET_HIGH_THRESHOLD!r}"
        )


def add_classification_target(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    df["y_target_high"] = (df["y_target"] > threshold).astype("int8")
    return df


def split_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_mask = (df["date"] >= pd.Timestamp(TRAIN_START)) & (
        df["date"] <= pd.Timestamp(TRAIN_END)
    )
    test_mask = (df["date"] >= pd.Timestamp(TEST_START)) & (
        df["date"] <= pd.Timestamp(TEST_END)
    )
    if (train_mask & test_mask).any():
        raise AssertionError("train/test masks overlap")
    uncovered = int((~(train_mask | test_mask)).sum())
    if uncovered > 0:
        raise AssertionError(
            f"{uncovered} rows covered by neither train nor test mask"
        )
    train_df = (
        df.loc[train_mask].sort_values(["date", "airport"]).reset_index(drop=True)
    )
    test_df = (
        df.loc[test_mask].sort_values(["date", "airport"]).reset_index(drop=True)
    )
    if train_df["date"].max() >= test_df["date"].min():
        raise AssertionError(
            f"not strictly temporal: train.max={train_df['date'].max()}, "
            f"test.min={test_df['date'].min()}"
        )
    return train_df, test_df


def verify_feature_contract(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    all_features = FEATURES_L1 + FEATURES_L2 + FEATURES_L3 + CATEGORICAL
    # Feature/metadata disjointness
    overlap = set(all_features) & set(METADATA)
    if overlap:
        raise AssertionError(
            f"feature/metadata contract overlap: {sorted(overlap)}"
        )
    # Targets never appear in any feature list
    if TARGET_REG in all_features or TARGET_CLS in all_features:
        raise AssertionError("target column leaked into feature list")
    # Every declared feature exists in both splits
    for name, df in [("train", train_df), ("test", test_df)]:
        missing = [c for c in all_features if c not in df.columns]
        if missing:
            raise AssertionError(f"{name} missing feature columns: {missing}")
    # No declared feature is bit-for-bit equal to the regression target
    for col in FEATURES_L1 + FEATURES_L2 + FEATURES_L3:
        if train_df[col].equals(train_df[TARGET_REG]):
            raise AssertionError(f"{col} exactly equals y_target (leakage)")

    # Leakage spot-check — 3 random training rows.
    # Verify delay_lag_1[t] == y[t-1] using l1_clean as ground-truth source
    # (covers the case where t-1 was dropped during Phase 6 filtering).
    l1_clean = pd.read_parquet(DATA_INTERIM / "l1_clean.parquet")
    y_by_key = l1_clean.set_index(["airport", "date"])["y"]
    sample = train_df.sample(n=3, random_state=42)
    checked = 0
    for _, row in sample.iterrows():
        key = (row["airport"], row["date"] - pd.Timedelta(days=1))
        if key not in y_by_key.index:
            continue
        expected = float(y_by_key.loc[key])
        got = float(row["delay_lag_1"])
        if not np.isclose(expected, got):
            raise AssertionError(
                f"leakage spot-check failed at {row['airport']} "
                f"{row['date'].date()}: delay_lag_1={got}, y[t-1]={expected}"
            )
        checked += 1
    if checked == 0:
        raise AssertionError("leakage spot-check: 0 samples verified")
    print(f"[verify] feature contract OK ({checked}/3 leakage samples verified)")


def verify_phase6(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    train_days = (pd.Timestamp(TRAIN_END) - pd.Timestamp(TRAIN_START)).days + 1
    expected_train_rows = train_days * EXPECTED_AIRPORTS - ROLL_WINDOW * EXPECTED_AIRPORTS
    if len(train_df) != expected_train_rows:
        raise AssertionError(
            f"train rows {len(train_df)} != expected {expected_train_rows}"
        )
    test_days = (pd.Timestamp(TEST_END) - pd.Timestamp(TEST_START)).days + 1
    expected_test_rows = test_days * EXPECTED_AIRPORTS - EXPECTED_AIRPORTS
    if len(test_df) != expected_test_rows:
        raise AssertionError(
            f"test rows {len(test_df)} != expected {expected_test_rows}"
        )
    if train_df["date"].max() >= test_df["date"].min():
        raise AssertionError("train/test not strictly temporal")
    if train_df["airport"].nunique() != EXPECTED_AIRPORTS:
        raise AssertionError(
            f"train has {train_df['airport'].nunique()} airports, expected {EXPECTED_AIRPORTS}"
        )
    if test_df["airport"].nunique() != EXPECTED_AIRPORTS:
        raise AssertionError(
            f"test has {test_df['airport'].nunique()} airports, expected {EXPECTED_AIRPORTS}"
        )
    if test_df["y_target"].isna().any():
        bad = test_df[test_df["y_target"].isna()][["airport", "date"]]
        raise AssertionError(
            f"{len(bad)} test rows have NaN y_target:\n{bad.head().to_string()}"
        )
    print(
        f"[verify] train rows={len(train_df)}  test rows={len(test_df)}  "
        f"train=[{train_df['date'].min().date()}..{train_df['date'].max().date()}]  "
        f"test=[{test_df['date'].min().date()}..{test_df['date'].max().date()}]"
    )


def write_artefacts(
    train_df: pd.DataFrame, test_df: pd.DataFrame, threshold: float
) -> None:
    out_train = DATA_PROCESSED / "train.parquet"
    out_test = DATA_PROCESSED / "test.parquet"
    train_df.to_parquet(out_train, index=False)
    test_df.to_parquet(out_test, index=False)
    fc = {
        "L1": FEATURES_L1,
        "L2": FEATURES_L2,
        "L3": FEATURES_L3,
        "categorical": CATEGORICAL,
        "metadata": METADATA,
        "target_regression": TARGET_REG,
        "target_classification": TARGET_CLS,
        "y_target_high_threshold": threshold,
    }
    fc_path = DATA_PROCESSED / "feature_columns.json"
    fc_path.write_text(json.dumps(fc, indent=2))
    print(f"[write] {out_train.name}  rows={len(train_df)}  cols={train_df.shape[1]}")
    print(f"[write] {out_test.name}   rows={len(test_df)}  cols={test_df.shape[1]}")
    print(f"[write] {fc_path.name}")


def main() -> None:
    cal, l1, l2, l3 = load_inputs()
    df = join_all(cal, l1, l2, l3)
    df = drop_unusable(df)
    threshold, n_train = compute_threshold(df)
    print(
        f"[threshold] y_target_high_threshold = {threshold!r}  "
        f"(75th pct of y_target on {n_train} training rows)"
    )
    sync_config_threshold(threshold)
    df = add_classification_target(df, threshold)
    train_df, test_df = split_train_test(df)
    verify_feature_contract(train_df, test_df)
    verify_phase6(train_df, test_df)
    write_artefacts(train_df, test_df, threshold)
    print("[done] Phase 6 assembly complete.")


if __name__ == "__main__":
    main()
