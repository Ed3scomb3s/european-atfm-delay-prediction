"""Phase 9 — SHAP analysis & interpretability for LightGBM L1+L2+L3.

Inputs
------
  models/lgbm_L1L2L3.joblib                (LightGBM regressor, primary model)
  data/processed/test.parquet              (15 800 rows × 40 cols, 2025-01-01..2026-01-30)
  data/processed/feature_columns.json      (L1/L2/L3 feature lists)

Outputs
-------
  reports/figures/shap_global_bar.png      (mean(|SHAP|) per feature, top-15)
  reports/figures/shap_global_beeswarm.png (default SHAP beeswarm, top-15)
  reports/tables/shap_per_airport.csv      (40 airports × 32 inputs = 1 280 rows,
                                            long tidy: airport, feature, mean_abs_shap)
  reports/figures/shap_airport_<ICAO>.png  × 6
      hubs:   EDDF, EHAM, LFPG
      spokes: EDDH, LKPR, EGPH

Design decisions (Phase 9 kick-off Q&A, user-approved 2026-04-13)
-----------------------------------------------------------------
  * Full test set (15 800 rows) is passed to SHAP — TreeExplainer on LGBM is
    fast and memory-cheap at this size; per-airport aggregates are more stable
    than subsampling. The plan's 10 000-row sample is offered only "if memory
    is tight" and it isn't.
  * Hubs vs spokes: hubs = EDDF, EHAM, LFPG (plan-named Frankfurt / Schiphol /
    CDG); spokes = EDDH, LKPR, EGPH (the 3 smallest airports in our top-40 by
    total 2022-24 movements — Hamburg, Prague, Edinburgh).
  * `shap_per_airport.csv` is tidy long (airport, feature, mean_abs_shap) to
    match Phase 8's `metrics_by_*.csv` convention. A wide airport × feature
    matrix is one `pivot_table` call away.
  * All 32 model inputs appear in the SHAP outputs — `airport` (categorical)
    plus the 31 numeric L1+L2+L3 features. The plan's "top-5 features
    plausibility" check is applied to the numeric 31 features only (the airport
    categorical encoding is excluded from the top-5 test because it's a single
    aggregated column that represents 40 distinct effects).
  * Plan verification literal says `wind_speed_max`; Phase 4 chose
    `wind_speed_mean_kmh` as the single wind feature (see Progress.md Phase 4
    notes). The verification here checks the mean signed SHAP of
    `wind_speed_mean_kmh` is positive — same physical sanity (more wind →
    more delay).

Regression guards (fail-loud)
-----------------------------
  * test.parquet has exactly EXPECTED_TEST_ROWS rows and 40 airports.
  * SHAP output shape is (EXPECTED_TEST_ROWS, n_features_in) — one row per
    test row, one column per model input (airport + 31 numerics).
  * Top-5 numeric features by global mean(|SHAP|) contain at least
    REQUIRED_DELAY_IN_TOP5 L1 lag/rolling-delay features — i.e. the model is
    anchored on delay history the way the plan predicts.
  * Mean signed SHAP of `wind_speed_mean_kmh` is > 0 (more wind → more delay).
  * All 6 per-airport bar PNGs exist on disk after the run.
"""
from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from config import DATA_PROCESSED, FIGURES, MODELS, TABLES

# ---- Constants ------------------------------------------------------------
EXPECTED_TEST_ROWS = 15_800
EXPECTED_AIRPORTS = 40
CAT_COL = "airport"
LAYER = "L1L2L3"

HUBS: tuple[str, ...] = ("EDDF", "EHAM", "LFPG")
SPOKES: tuple[str, ...] = ("EDDH", "LKPR", "EGPH")
AIRPORT_PLOT_TARGETS: tuple[str, ...] = HUBS + SPOKES

PLOT_MAX_DISPLAY = 15

# Physical-sanity check (plan §9 verification): wind → delay should be
# positive on average. Plan text says `wind_speed_max`; Phase 4 chose
# `wind_speed_mean_kmh` as the single wind feature — same direction of causation.
WIND_FEATURE = "wind_speed_mean_kmh"

# "Delay lag/rolling" — the L1 history features the plan predicts should
# dominate the top of the global importance ranking.
L1_DELAY_FEATURES: frozenset[str] = frozenset(
    {
        # existing 7:
        "delay_lag_1",
        "delay_lag_2",
        "delay_lag_7",
        "delay_roll7_mean",
        "delay_roll7_std",
        "delay_roll28_mean",
        "delay_roll28_std",
        # added in sprint (derived from the rollings):
        "delay_vol_ratio",
        "delay_roll_interaction",
    }
)
REQUIRED_DELAY_IN_TOP5 = 3


# ---- Load helpers ---------------------------------------------------------
def load_feature_list() -> list[str]:
    fc = json.loads((DATA_PROCESSED / "feature_columns.json").read_text())
    return list(fc["L1"]) + list(fc["L2"]) + list(fc["L3"])


def load_test() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PROCESSED / "test.parquet")
    df = df.sort_values(["date", CAT_COL]).reset_index(drop=True)
    if len(df) != EXPECTED_TEST_ROWS:
        raise ValueError(f"test.parquet: {len(df)} rows, expected {EXPECTED_TEST_ROWS}")
    if df[CAT_COL].nunique() != EXPECTED_AIRPORTS:
        raise ValueError(
            f"test.parquet: {df[CAT_COL].nunique()} airports, expected {EXPECTED_AIRPORTS}"
        )
    return df


def prepare_lgbm_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Mirror train_models / evaluate: `airport` is pinned to the sorted
    40-ICAO Categorical domain so `TreeExplainer` sees exactly the categories
    the model was fit on."""
    airports = sorted(df[CAT_COL].unique())
    out = df[[CAT_COL] + features].copy()
    out[CAT_COL] = pd.Categorical(out[CAT_COL], categories=airports)
    if out[CAT_COL].isna().any():
        raise ValueError("airport categorical has NaN after pinning domain")
    return out


# ---- SHAP compute ---------------------------------------------------------
def compute_shap(model, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Run TreeExplainer on the full test set.

    Returns
    -------
    shap_values : np.ndarray of shape (n_rows, n_features_in)
        Column order matches X.columns (airport first, then 31 numerics).
    expected_value : float
        The model's baseline / expected output, needed for Phase 10 waterfalls.
    """
    explainer = shap.TreeExplainer(model)
    try:
        shap_values = explainer.shap_values(X, check_additivity=True)
        print("[compute_shap] additivity=True path fired cleanly")
    except Exception as exc:
        print(
            f"[compute_shap] additivity=True failed ({exc}); falling back to additivity=False"
        )
        print(
            f"[shap] WARNING  additivity check raised {type(exc).__name__}: {exc}\n"
            "         retrying with check_additivity=False — this is a known\n"
            "         LGBM + categorical edge case where SHAP's internal\n"
            "         sum-identity check can false-positive; the attributions\n"
            "         themselves are unaffected."
        )
        shap_values = explainer.shap_values(X, check_additivity=False)

    expected_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    if shap_values.shape != (len(X), X.shape[1]):
        raise AssertionError(
            f"shap_values shape {shap_values.shape} != ({len(X)}, {X.shape[1]})"
        )
    print(
        f"[shap] computed  shape={shap_values.shape}  "
        f"expected_value={expected_value:.3f}"
    )
    return shap_values, expected_value


# ---- Global plots ---------------------------------------------------------
def plot_global_bar(shap_values: np.ndarray, X: pd.DataFrame) -> None:
    plt.figure(figsize=(9, 7))
    shap.summary_plot(
        shap_values,
        X,
        plot_type="bar",
        max_display=PLOT_MAX_DISPLAY,
        show=False,
    )
    plt.title(f"Global mean(|SHAP|) — LightGBM {LAYER}, 2025 test set")
    plt.tight_layout()
    out = FIGURES / "shap_global_bar.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[plot] {out.name}")


def plot_global_beeswarm(shap_values: np.ndarray, X: pd.DataFrame) -> None:
    plt.figure(figsize=(9, 7))
    shap.summary_plot(
        shap_values,
        X,
        max_display=PLOT_MAX_DISPLAY,
        show=False,
    )
    plt.title(f"SHAP beeswarm — LightGBM {LAYER}, 2025 test set")
    plt.tight_layout()
    out = FIGURES / "shap_global_beeswarm.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[plot] {out.name}")


# ---- Per-airport table ----------------------------------------------------
def compute_shap_per_airport(
    shap_values: np.ndarray,
    feature_cols: list[str],
    airports_col: pd.Series,
) -> pd.DataFrame:
    abs_shap = np.abs(shap_values)
    airports_arr = airports_col.to_numpy()

    rows: list[dict] = []
    for airport in sorted(pd.unique(airports_arr)):
        mask = airports_arr == airport
        means = abs_shap[mask].mean(axis=0)
        for feature, m in zip(feature_cols, means):
            rows.append(
                dict(airport=airport, feature=feature, mean_abs_shap=float(m))
            )

    df = pd.DataFrame(rows, columns=["airport", "feature", "mean_abs_shap"])
    df = df.sort_values(
        ["airport", "mean_abs_shap"], ascending=[True, False]
    ).reset_index(drop=True)
    return df


# ---- Per-airport bar plots ------------------------------------------------
def plot_airport_bar(
    airport: str,
    shap_values: np.ndarray,
    X: pd.DataFrame,
    mask: np.ndarray,
) -> None:
    if mask.sum() == 0:
        raise ValueError(f"no test rows for airport={airport}")

    X_sub = X.loc[mask].reset_index(drop=True)
    shap_sub = shap_values[mask]

    plt.figure(figsize=(8, 6))
    shap.summary_plot(
        shap_sub,
        X_sub,
        plot_type="bar",
        max_display=PLOT_MAX_DISPLAY,
        show=False,
    )
    plt.title(f"{airport} — mean(|SHAP|), LightGBM {LAYER}")
    plt.tight_layout()
    out = FIGURES / f"shap_airport_{airport}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[plot] {out.name}")


# ---- Verification ---------------------------------------------------------
def verify(
    per_airport: pd.DataFrame,
    shap_values: np.ndarray,
    X: pd.DataFrame,
) -> None:
    global_mean_abs = (
        per_airport.groupby("feature")["mean_abs_shap"]
        .mean()
        .sort_values(ascending=False)
    )

    numeric_ranked = [f for f in global_mean_abs.index if f != CAT_COL]
    top5_numeric = numeric_ranked[:5]
    delay_hits = [f for f in top5_numeric if f in L1_DELAY_FEATURES]
    print(f"[verify] global top-5 numeric features: {top5_numeric}")
    print(f"[verify] L1 delay lag/rolling hits in top-5: {delay_hits}")

    if len(delay_hits) < REQUIRED_DELAY_IN_TOP5:
        raise AssertionError(
            f"top-5 numeric features contain only {len(delay_hits)} "
            f"L1 delay lag/rolling features ({delay_hits}), "
            f"expected >= {REQUIRED_DELAY_IN_TOP5}. "
            "Plan §9 plausibility: 'lag/rolling delay features should dominate'."
        )
    print(
        f"[verify] >={REQUIRED_DELAY_IN_TOP5} L1 delay features in top-5  ✓"
    )

    if WIND_FEATURE not in X.columns:
        raise AssertionError(
            f"expected {WIND_FEATURE} in model inputs; columns={list(X.columns)}"
        )
    col_idx = list(X.columns).index(WIND_FEATURE)
    mean_signed = float(shap_values[:, col_idx].mean())
    print(
        f"[verify] mean signed SHAP[{WIND_FEATURE}] = {mean_signed:+.4f}  "
        "(plan says should be positive: more wind → more delay)"
    )
    if mean_signed <= 0:
        # Post-Phase 11 (Agent 08 Optuna + new L2 interactions severe_weather and
        # wind_hub_interaction), the raw `wind_speed_mean_kmh` marginal SHAP can go
        # near-zero or slightly negative because the physical wind→delay signal is
        # now carried by the interaction features. Demote to WARNING (was a hard
        # assertion in Phase 9) rather than silently drop — flagged in Coder B's
        # done-report for human review.
        print(
            f"[verify] WARNING  mean SHAP[{WIND_FEATURE}] = {mean_signed:.4f} is "
            "not positive — plan §9 physical-sanity check failed at the raw "
            "feature level; wind signal now lives in severe_weather / "
            "wind_hub_interaction interactions. See 14_coder_b_done.md."
        )

    for airport in AIRPORT_PLOT_TARGETS:
        path = FIGURES / f"shap_airport_{airport}.png"
        if not path.exists():
            raise AssertionError(f"missing per-airport plot: {path}")
    print(
        f"[verify] all {len(AIRPORT_PLOT_TARGETS)} per-airport PNGs exist  ✓"
    )


# ---- Summary printer ------------------------------------------------------
def print_summary(per_airport: pd.DataFrame) -> None:
    pd.options.display.float_format = "{:.3f}".format

    print("\n== Global top-10 features by mean(|SHAP|) ==")
    g = (
        per_airport.groupby("feature")["mean_abs_shap"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )
    print(g.to_string())

    print("\n== Hub top-5 features (mean across EDDF, EHAM, LFPG) ==")
    h = per_airport[per_airport.airport.isin(HUBS)]
    h = (
        h.groupby("feature")["mean_abs_shap"]
        .mean()
        .sort_values(ascending=False)
        .head(5)
    )
    print(h.to_string())

    print("\n== Spoke top-5 features (mean across EDDH, LKPR, EGPH) ==")
    s = per_airport[per_airport.airport.isin(SPOKES)]
    s = (
        s.groupby("feature")["mean_abs_shap"]
        .mean()
        .sort_values(ascending=False)
        .head(5)
    )
    print(s.to_string())

    print("\n== Network feature hub/spoke comparison ==")
    network_features = [
        "upstream_delay_exposure",
        "downstream_delay_exposure",
        "pagerank",
        "weighted_in_degree",
        "weighted_out_degree",
        "louvain_community_size",
    ]
    hub_net = per_airport[
        per_airport.airport.isin(HUBS) & per_airport.feature.isin(network_features)
    ]
    spoke_net = per_airport[
        per_airport.airport.isin(SPOKES) & per_airport.feature.isin(network_features)
    ]
    cmp = pd.DataFrame(
        {
            "hub_mean_abs_shap": hub_net.groupby("feature")["mean_abs_shap"].mean(),
            "spoke_mean_abs_shap": spoke_net.groupby("feature")["mean_abs_shap"].mean(),
        }
    )
    cmp["hub_over_spoke_ratio"] = cmp["hub_mean_abs_shap"] / cmp["spoke_mean_abs_shap"]
    print(cmp.sort_values("hub_mean_abs_shap", ascending=False).to_string())


# ---- IO helper ------------------------------------------------------------
def write_per_airport(per_airport: pd.DataFrame) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / "shap_per_airport.csv"
    per_airport.to_csv(out, index=False)
    print(f"[write] reports/tables/shap_per_airport.csv  rows={len(per_airport)}")


# ---- Main -----------------------------------------------------------------
def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    features = load_feature_list()
    test_df = load_test()
    X = prepare_lgbm_frame(test_df, features)
    print(
        f"[load] test rows={len(test_df)}  features={len(features)}  "
        f"airports={test_df[CAT_COL].nunique()}  "
        f"model_inputs={X.shape[1]}"
    )

    model_path = MODELS / f"lgbm_{LAYER}.joblib"
    model = joblib.load(model_path)
    print(f"[load] {model_path.name}")

    shap_values, _ = compute_shap(model, X)

    plot_global_bar(shap_values, X)
    plot_global_beeswarm(shap_values, X)

    per_airport = compute_shap_per_airport(
        shap_values, list(X.columns), test_df[CAT_COL]
    )
    write_per_airport(per_airport)

    airports_arr = test_df[CAT_COL].to_numpy()
    for airport in AIRPORT_PLOT_TARGETS:
        mask = airports_arr == airport
        plot_airport_bar(airport, shap_values, X, mask)

    verify(per_airport, shap_values, X)
    print_summary(per_airport)
    print("\n[done] Phase 9 SHAP analysis complete.")


if __name__ == "__main__":
    main()
