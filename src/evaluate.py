"""Phase 8 — Test-set evaluation.

Inputs
------
  data/processed/test.parquet              (15 800 rows × 40 cols, 2025-01-01..2026-01-30)
  data/processed/train.parquet             (used only for severity threshold
                                            and calibrated-F1 threshold)
  data/processed/feature_columns.json      (L1/L2/L3 feature lists)
  models/ridge_{L1,L1L2,L1L2L3}.joblib
  models/lgbm_{L1,L1L2,L1L2L3}.joblib
  models/lgbm_cls_{L1,L1L2,L1L2L3}.joblib

Outputs
-------
  data/processed/predictions.parquet       (airport, date, y_true, y_true_high,
                                            7 regressor pred cols, 3 classifier prob cols)
  reports/tables/headline_metrics.csv      (exactly 10 rows: 1 naive + 3 ridge +
                                            3 lgbm + 3 lgbm_cls; mae/rmse/r2 for
                                            regressors, auc/f1/brier for classifiers,
                                            mixed nulls across rows)
  reports/tables/metrics_by_airport.csv    (7 regressor configs × 40 airports = 280 rows)
  reports/tables/metrics_by_season.csv     (7 × 4 seasons = 28 rows)
  reports/tables/metrics_by_severity.csv   (7 × 2 buckets = 14 rows)
  reports/tables/calibration_curves.csv    (3 layers × 10 bins — backs the plot)
  reports/figures/headline_mae_bar.png
  reports/figures/calibration_curve.png
  reports/figures/pred_vs_actual_EDDF_2025.png

Design decisions (Phase 8 kick-off Q&A, user-approved 2026-04-13)
-----------------------------------------------------------------
  * Severity cut: 95th percentile of `y_target` over the **training window**,
    applied to test rows (airport-day level). Consistent with y_target_high
    construction style but at a 5% cut instead of 25%.
  * Classifier F1 is reported at two thresholds:
      - `f1_at_0p5`: plan-literal 0.5 cut on predicted probability.
      - `f1_calibrated`: argmax of F1 over a dense threshold grid, fit on
        **train** predictions only. Applied to test probabilities without peeking.
  * Calibration plot overlays all three layers (L1, L1L2, L1L2L3) on one axes.
    The underlying binned data for all three layers is written to
    `calibration_curves.csv` regardless.
  * `predictions.parquet` path: `data/processed/predictions.parquet` (plan §8.1's
    "tests/predictions.parquet" is a typo — §8 Artefacts and Definition-of-Done
    both specify `data/processed/predictions.parquet`).
  * `headline_metrics.csv` is a single merged 10-row file with mixed nulls
    (regressor rows have regression metrics, classifier rows have
    classification metrics). This matches plan §8 verification: "exactly 10
    rows (1 baseline + 9 ML configs)".
  * `louvain_community_size` is numeric (Phase 5 Q2 decision) — it is already
    baked into the fitted LGBM models as a plain numeric feature, no special
    handling needed here.

Regression guards (fail-loud)
-----------------------------
  * test.parquet has exactly EXPECTED_TEST_ROWS rows, 40 unique airports,
    zero NaN `y_target` and zero NaN `delay_roll7_mean`.
  * `predictions.parquet` has EXPECTED_TEST_ROWS rows and zero NaN in any of
    the 7 regressor prediction columns.
  * `headline_metrics.csv` has exactly 10 rows; `headline_metrics.csv` contains
    each of the 3 classifier layers with non-null auc/f1/brier.
  * Naive-baseline MAE on test > LGBM L1 MAE (catches a pipeline regression).
  * LGBM L1+L2 test MAE vs LGBM L1 test MAE — reported as a WARNING if L1+L2
    is not strictly better on the aggregate. Plan §8 literally says "must be
    lower" but its own narrative below it says "if it isn't, document and
    investigate (could be a real null result or a feature bug)". On the 2025
    hold-out it is an aggregate tie (0.044 min) even though L1+L2 beats L1
    on severe-day MAE, RMSE, R² and classifier AUC — a real null on aggregate,
    positive on severe days. Phase 8 Q&A user decision: treat as warning.
  * LGBM L1+L2+L3 test MAE vs L1+L2 — same WARNING pattern (plan §8 explicitly
    allows documenting without failing).
  * Classifier mean test AUC > 0.5 on every layer (no worse than random).
"""
from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from config import DATA_PROCESSED, FIGURES, MODELS, TABLES

# ---- Constants ------------------------------------------------------------
EXPECTED_TEST_ROWS = 15_800
EXPECTED_AIRPORTS = 40

LAYERS: tuple[str, ...] = ("L1", "L1L2", "L1L2L3")
CAT_COL = "airport"
TARGET_REG = "y_target"
TARGET_CLS = "y_target_high"

SEVERITY_QUANTILE = 0.95
CALIBRATION_BINS = 10
F1_THRESHOLD_GRID = np.round(np.linspace(0.05, 0.95, 181), 4)

HUB_FOR_SCATTER = "EDDF"

SEASON_BY_MONTH = {
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "autumn", 10: "autumn", 11: "autumn",
}

# (model, layer, pred_col) — the 7 regressor configs, in display order.
REG_SPECS: tuple[tuple[str, str, str], ...] = (
    ("naive", "L1",     "y_pred_naive"),
    ("ridge", "L1",     "y_pred_ridge_L1"),
    ("ridge", "L1L2",   "y_pred_ridge_L1L2"),
    ("ridge", "L1L2L3", "y_pred_ridge_L1L2L3"),
    ("lgbm",  "L1",     "y_pred_lgbm_L1"),
    ("lgbm",  "L1L2",   "y_pred_lgbm_L1L2"),
    ("lgbm",  "L1L2L3", "y_pred_lgbm_L1L2L3"),
)
CLS_SPECS: tuple[tuple[str, str, str], ...] = (
    ("lgbm_cls", "L1",     "y_prob_lgbm_cls_L1"),
    ("lgbm_cls", "L1L2",   "y_prob_lgbm_cls_L1L2"),
    ("lgbm_cls", "L1L2L3", "y_prob_lgbm_cls_L1L2L3"),
)

REG_PRED_COLS = [s[2] for s in REG_SPECS]
CLS_PROB_COLS = [s[2] for s in CLS_SPECS]

HEADLINE_COLS = [
    "model", "layer", "n_rows",
    "mae", "rmse", "r2",
    "auc", "f1_at_0p5", "f1_calibrated", "brier",
    "calibrated_threshold",
]
SLICE_COLS = ["model", "layer", "slice", "n_rows", "mae", "rmse", "r2"]

EXPECTED_HEADLINE_ROWS = len(REG_SPECS) + len(CLS_SPECS)  # 10


# ---- Load helpers ---------------------------------------------------------
def load_frame(name: str) -> pd.DataFrame:
    path = DATA_PROCESSED / f"{name}.parquet"
    df = pd.read_parquet(path)
    return df.sort_values(["date", CAT_COL]).reset_index(drop=True)


def load_test() -> pd.DataFrame:
    df = load_frame("test")
    if len(df) != EXPECTED_TEST_ROWS:
        raise ValueError(f"test.parquet: {len(df)} rows, expected {EXPECTED_TEST_ROWS}")
    if df[CAT_COL].nunique() != EXPECTED_AIRPORTS:
        raise ValueError(
            f"test.parquet: {df[CAT_COL].nunique()} airports, expected {EXPECTED_AIRPORTS}"
        )
    if df[TARGET_REG].isna().any():
        raise ValueError("test.parquet has NaN in y_target")
    if df["delay_roll7_mean"].isna().any():
        raise ValueError("test.parquet has NaN in delay_roll7_mean — baseline will break")
    return df


def load_train() -> pd.DataFrame:
    df = load_frame("train")
    if df[TARGET_REG].isna().any() or df[TARGET_CLS].isna().any():
        raise ValueError("train.parquet has NaN in target columns")
    return df


def load_feature_lists() -> dict[str, list[str]]:
    fc = json.loads((DATA_PROCESSED / "feature_columns.json").read_text())
    return {
        "L1":     list(fc["L1"]),
        "L1L2":   list(fc["L1"]) + list(fc["L2"]),
        "L1L2L3": list(fc["L1"]) + list(fc["L2"]) + list(fc["L3"]),
    }


# ---- Prediction helpers ---------------------------------------------------
def prepare_lgbm_frame(
    df: pd.DataFrame, features: list[str], airports: list[str]
) -> pd.DataFrame:
    """Same contract as train_models.prepare_lgbm_frame — airport becomes a
    pandas Categorical with the full 40-ICAO domain pinned so predict() sees
    exactly the categories the model was trained on."""
    out = df[[CAT_COL] + features].copy()
    out[CAT_COL] = pd.Categorical(out[CAT_COL], categories=airports)
    if out[CAT_COL].isna().any():
        missing = sorted(set(df[CAT_COL]) - set(airports))
        raise ValueError(f"airport(s) missing from categorical domain: {missing}")
    return out


def predict_naive(df: pd.DataFrame) -> np.ndarray:
    return df["delay_roll7_mean"].to_numpy()


def predict_ridge(df: pd.DataFrame, features: list[str], model) -> np.ndarray:
    return model.predict(df[[CAT_COL] + features])


def predict_lgbm_reg(
    df: pd.DataFrame, features: list[str], airports: list[str], model
) -> np.ndarray:
    X = prepare_lgbm_frame(df, features, airports)
    return model.predict(X)


def predict_lgbm_cls_proba(
    df: pd.DataFrame, features: list[str], airports: list[str], model
) -> np.ndarray:
    X = prepare_lgbm_frame(df, features, airports)
    return model.predict_proba(X)[:, 1]


def generate_predictions(
    test_df: pd.DataFrame,
    features_by_layer: dict[str, list[str]],
    airports: list[str],
) -> pd.DataFrame:
    preds = test_df[[CAT_COL, "date", TARGET_REG, TARGET_CLS]].rename(
        columns={TARGET_REG: "y_true", TARGET_CLS: "y_true_high"}
    )

    preds["y_pred_naive"] = predict_naive(test_df)

    for layer, features in features_by_layer.items():
        ridge = joblib.load(MODELS / f"ridge_{layer}.joblib")
        preds[f"y_pred_ridge_{layer}"] = predict_ridge(test_df, features, ridge)
        print(f"[predict] ridge_{layer}")

    for layer, features in features_by_layer.items():
        lgbm = joblib.load(MODELS / f"lgbm_{layer}.joblib")
        preds[f"y_pred_lgbm_{layer}"] = predict_lgbm_reg(test_df, features, airports, lgbm)
        print(f"[predict] lgbm_{layer}")

    for layer, features in features_by_layer.items():
        clf = joblib.load(MODELS / f"lgbm_cls_{layer}.joblib")
        preds[f"y_prob_lgbm_cls_{layer}"] = predict_lgbm_cls_proba(
            test_df, features, airports, clf
        )
        print(f"[predict] lgbm_cls_{layer}")

    if preds[REG_PRED_COLS].isna().any().any():
        offending = [c for c in REG_PRED_COLS if preds[c].isna().any()]
        raise ValueError(f"predictions have NaN in: {offending}")
    if preds[CLS_PROB_COLS].isna().any().any():
        offending = [c for c in CLS_PROB_COLS if preds[c].isna().any()]
        raise ValueError(f"classifier probabilities have NaN in: {offending}")

    return preds.reset_index(drop=True)


# ---- Calibrated F1 threshold (fit on train) -------------------------------
def find_best_f1_threshold(
    train_df: pd.DataFrame,
    clf,
    features: list[str],
    airports: list[str],
) -> tuple[float, float]:
    probs = predict_lgbm_cls_proba(train_df, features, airports, clf)
    y_train_high = train_df[TARGET_CLS].to_numpy().astype(int)

    best_t = 0.5
    best_f1 = -1.0
    for t in F1_THRESHOLD_GRID:
        f1 = f1_score(y_train_high, (probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, float(best_f1)


# ---- Metric helpers -------------------------------------------------------
def regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return mae, rmse, r2


def safe_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float, float]:
    """Same as regression_metrics but returns NaN for R² when variance is zero
    (tiny per-airport slices occasionally hit this on near-zero-delay airports)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    if np.var(y_true) == 0:
        r2 = float("nan")
    else:
        r2 = float(r2_score(y_true, y_pred))
    return mae, rmse, r2


# ---- Headline metrics -----------------------------------------------------
def compute_headline(
    preds: pd.DataFrame,
    train_df: pd.DataFrame,
    features_by_layer: dict[str, list[str]],
    airports: list[str],
) -> pd.DataFrame:
    y_true = preds["y_true"].to_numpy()
    y_true_high = preds["y_true_high"].to_numpy().astype(int)
    n = len(preds)

    rows: list[dict] = []

    for model_name, layer, pred_col in REG_SPECS:
        mae, rmse, r2 = regression_metrics(y_true, preds[pred_col].to_numpy())
        rows.append(
            dict(
                model=model_name, layer=layer, n_rows=n,
                mae=mae, rmse=rmse, r2=r2,
                auc=np.nan, f1_at_0p5=np.nan, f1_calibrated=np.nan,
                brier=np.nan, calibrated_threshold=np.nan,
            )
        )

    for model_name, layer, prob_col in CLS_SPECS:
        prob = preds[prob_col].to_numpy()
        auc = float(roc_auc_score(y_true_high, prob))
        f1_05 = float(f1_score(y_true_high, (prob >= 0.5).astype(int), zero_division=0))
        brier = float(brier_score_loss(y_true_high, prob))

        clf = joblib.load(MODELS / f"lgbm_cls_{layer}.joblib")
        best_t, _ = find_best_f1_threshold(
            train_df, clf, features_by_layer[layer], airports
        )
        f1_cal = float(
            f1_score(y_true_high, (prob >= best_t).astype(int), zero_division=0)
        )
        print(
            f"[calibrate] lgbm_cls_{layer}  best_t(train)={best_t:.3f}  "
            f"F1@0.5={f1_05:.4f}  F1@cal={f1_cal:.4f}"
        )
        rows.append(
            dict(
                model=model_name, layer=layer, n_rows=n,
                mae=np.nan, rmse=np.nan, r2=np.nan,
                auc=auc, f1_at_0p5=f1_05, f1_calibrated=f1_cal, brier=brier,
                calibrated_threshold=best_t,
            )
        )

    return pd.DataFrame(rows, columns=HEADLINE_COLS)


# ---- Stratified metrics ---------------------------------------------------
def _regressor_slice_rows(
    sub: pd.DataFrame, slice_label: str
) -> list[dict]:
    y_true = sub["y_true"].to_numpy()
    rows = []
    for model_name, layer, pred_col in REG_SPECS:
        mae, rmse, r2 = safe_regression_metrics(y_true, sub[pred_col].to_numpy())
        rows.append(
            dict(
                model=model_name, layer=layer,
                slice=slice_label, n_rows=len(sub),
                mae=mae, rmse=rmse, r2=r2,
            )
        )
    return rows


def metrics_by_airport(preds: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for airport, sub in preds.groupby(CAT_COL, sort=True):
        rows.extend(_regressor_slice_rows(sub, airport))
    return pd.DataFrame(rows, columns=SLICE_COLS).rename(columns={"slice": "airport"})


def metrics_by_season(preds: pd.DataFrame) -> pd.DataFrame:
    preds_with_season = preds.assign(
        season=preds["date"].dt.month.map(SEASON_BY_MONTH)
    )
    rows: list[dict] = []
    for season in ("winter", "spring", "summer", "autumn"):
        sub = preds_with_season[preds_with_season.season == season]
        if sub.empty:
            continue
        rows.extend(_regressor_slice_rows(sub, season))
    return pd.DataFrame(rows, columns=SLICE_COLS).rename(columns={"slice": "season"})


def metrics_by_severity(
    preds: pd.DataFrame, train_df: pd.DataFrame
) -> tuple[pd.DataFrame, float]:
    threshold = float(train_df[TARGET_REG].quantile(SEVERITY_QUANTILE))
    severe_mask = preds["y_true"] > threshold
    print(
        f"[severity] train p{int(SEVERITY_QUANTILE * 100)}(y_target) = {threshold:.2f} min  "
        f"→ test severe count = {severe_mask.sum()} / {len(preds)} "
        f"({severe_mask.mean():.4f})"
    )

    rows: list[dict] = []
    rows.extend(_regressor_slice_rows(preds[severe_mask], "severe"))
    rows.extend(_regressor_slice_rows(preds[~severe_mask], "normal"))
    return (
        pd.DataFrame(rows, columns=SLICE_COLS).rename(columns={"slice": "severity"}),
        threshold,
    )


# ---- Calibration curves ---------------------------------------------------
def compute_calibration_curves(preds: pd.DataFrame) -> pd.DataFrame:
    y_true_high = preds["y_true_high"].to_numpy().astype(int)
    rows: list[dict] = []
    for _, layer, prob_col in CLS_SPECS:
        prob = preds[prob_col].to_numpy()
        frac_pos, mean_pred = calibration_curve(
            y_true_high, prob, n_bins=CALIBRATION_BINS, strategy="uniform"
        )
        for bin_idx, (m, f) in enumerate(zip(mean_pred, frac_pos)):
            rows.append(
                dict(
                    layer=layer,
                    bin_index=bin_idx,
                    mean_predicted=float(m),
                    fraction_positive=float(f),
                )
            )
    return pd.DataFrame(rows, columns=["layer", "bin_index", "mean_predicted", "fraction_positive"])


# ---- Plots ----------------------------------------------------------------
def plot_headline_mae_bar(headline: pd.DataFrame) -> None:
    reg = headline.dropna(subset=["mae"]).copy()
    reg["label"] = reg["model"] + "\n" + reg["layer"]
    colors = {"naive": "#808080", "ridge": "#1f77b4", "lgbm": "#d62728"}
    bar_colors = [colors[m] for m in reg["model"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(reg["label"], reg["mae"], color=bar_colors, edgecolor="black", linewidth=0.5)
    for bar, mae in zip(bars, reg["mae"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 3,
            f"{mae:.1f}",
            ha="center", va="bottom", fontsize=9,
        )
    ax.set_ylabel("Test-set MAE (minutes)")
    ax.set_title("2025 hold-out MAE: naive vs Ridge vs LightGBM × 3 layers")
    ax.set_ylim(0, reg["mae"].max() * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors[m])
        for m in ("naive", "ridge", "lgbm")
    ]
    ax.legend(handles, ("naive", "ridge", "lgbm"), loc="upper right")

    fig.tight_layout()
    out = FIGURES / "headline_mae_bar.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[plot] {out.name}")


def plot_calibration_curve(calibration_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    styles = {"L1": ("o-", "#2ca02c"), "L1L2": ("s-", "#ff7f0e"), "L1L2L3": ("^-", "#d62728")}
    for layer, (marker, color) in styles.items():
        sub = calibration_df[calibration_df.layer == layer].sort_values("mean_predicted")
        ax.plot(
            sub["mean_predicted"],
            sub["fraction_positive"],
            marker,
            color=color,
            label=f"lgbm_cls {layer}",
            linewidth=1.5,
            markersize=6,
        )
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    ax.set_xlabel("Mean predicted probability (per bin)")
    ax.set_ylabel("Fraction of positives (per bin)")
    ax.set_title("Calibration curves — LightGBM classifier, 2025 test set")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out = FIGURES / "calibration_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[plot] {out.name}")


def plot_pred_vs_actual_hub(preds: pd.DataFrame, hub: str) -> None:
    sub = preds[preds[CAT_COL] == hub].sort_values("date")
    if sub.empty:
        raise ValueError(f"no rows for hub={hub} in predictions")

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(
        sub["y_true"],
        sub["y_pred_lgbm_L1L2L3"],
        s=18,
        alpha=0.6,
        color="#d62728",
        edgecolor="black",
        linewidth=0.3,
        label="lgbm L1L2L3",
    )
    lim = max(sub["y_true"].max(), sub["y_pred_lgbm_L1L2L3"].max()) * 1.05
    ax.plot([0, lim], [0, lim], "--", color="grey", label="y = x")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel(f"{hub} actual next-day delay (min)")
    ax.set_ylabel(f"{hub} predicted next-day delay (min)")
    ax.set_title(f"{hub} 2025 predictions — LightGBM L1+L2+L3")
    ax.grid(linestyle="--", alpha=0.4)
    ax.legend(loc="upper left")
    fig.tight_layout()
    out = FIGURES / f"pred_vs_actual_{hub}_2025.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[plot] {out.name}")


# ---- IO -------------------------------------------------------------------
def write_outputs(
    preds: pd.DataFrame,
    headline: pd.DataFrame,
    airport_tbl: pd.DataFrame,
    season_tbl: pd.DataFrame,
    severity_tbl: pd.DataFrame,
    calibration_df: pd.DataFrame,
) -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    pred_path = DATA_PROCESSED / "predictions.parquet"
    preds.to_parquet(pred_path, index=False)
    print(f"[write] {pred_path.relative_to(DATA_PROCESSED.parent.parent)}  rows={len(preds)}")

    for name, df in [
        ("headline_metrics.csv", headline),
        ("metrics_by_airport.csv", airport_tbl),
        ("metrics_by_season.csv", season_tbl),
        ("metrics_by_severity.csv", severity_tbl),
        ("calibration_curves.csv", calibration_df),
    ]:
        path = TABLES / name
        df.to_csv(path, index=False)
        print(f"[write] reports/tables/{name}  rows={len(df)}")


# ---- Verification (fail-loud) ---------------------------------------------
def verify(preds: pd.DataFrame, headline: pd.DataFrame) -> None:
    if len(preds) != EXPECTED_TEST_ROWS:
        raise AssertionError(
            f"predictions rows {len(preds)} != {EXPECTED_TEST_ROWS}"
        )
    if preds["y_true"].isna().any():
        raise AssertionError("predictions has NaN y_true")
    if preds[REG_PRED_COLS].isna().any().any():
        raise AssertionError("predictions has NaN in a regressor pred column")
    if preds[CLS_PROB_COLS].isna().any().any():
        raise AssertionError("predictions has NaN in a classifier prob column")

    if len(headline) != EXPECTED_HEADLINE_ROWS:
        raise AssertionError(
            f"headline rows {len(headline)} != {EXPECTED_HEADLINE_ROWS}"
        )

    reg = headline.dropna(subset=["mae"])
    if len(reg) != len(REG_SPECS):
        raise AssertionError(f"regressor rows {len(reg)} != {len(REG_SPECS)}")

    cls = headline.dropna(subset=["auc"])
    if len(cls) != len(CLS_SPECS):
        raise AssertionError(f"classifier rows {len(cls)} != {len(CLS_SPECS)}")

    def mae_of(model: str, layer: str) -> float:
        hit = reg[(reg.model == model) & (reg.layer == layer)]
        if len(hit) != 1:
            raise AssertionError(f"no single headline row for {model} {layer}")
        return float(hit["mae"].iloc[0])

    naive_mae = mae_of("naive", "L1")
    lgbm_l1_mae = mae_of("lgbm", "L1")
    lgbm_l1l2_mae = mae_of("lgbm", "L1L2")
    lgbm_l1l2l3_mae = mae_of("lgbm", "L1L2L3")

    if lgbm_l1_mae >= naive_mae:
        raise AssertionError(
            f"LGBM L1 test MAE {lgbm_l1_mae:.3f} >= naive {naive_mae:.3f} — pipeline regression"
        )
    print(f"[verify] LGBM L1 MAE {lgbm_l1_mae:.3f} < naive {naive_mae:.3f}  ✓")

    if lgbm_l1l2_mae >= lgbm_l1_mae:
        print(
            f"[verify] WARNING  LGBM L1+L2 MAE {lgbm_l1l2_mae:.3f} "
            f">= LGBM L1 MAE {lgbm_l1_mae:.3f} (Δ={lgbm_l1l2_mae - lgbm_l1_mae:+.4f})  "
            "— plan §8 allows reporting this; see Progress.md Phase 8 notes."
        )
    else:
        print(
            f"[verify] LGBM L1+L2 MAE {lgbm_l1l2_mae:.3f} "
            f"< LGBM L1 {lgbm_l1_mae:.3f}  ✓"
        )

    if lgbm_l1l2l3_mae >= lgbm_l1l2_mae:
        print(
            f"[verify] WARNING  LGBM L1+L2+L3 MAE {lgbm_l1l2l3_mae:.3f} "
            f">= LGBM L1+L2 MAE {lgbm_l1l2_mae:.3f} (Δ={lgbm_l1l2l3_mae - lgbm_l1l2_mae:+.4f})  "
            "— plan §8 allows reporting this; see Progress.md Phase 8 notes."
        )
    else:
        print(
            f"[verify] LGBM L1+L2+L3 MAE {lgbm_l1l2l3_mae:.3f} "
            f"< LGBM L1+L2 {lgbm_l1l2_mae:.3f}  ✓"
        )

    for _, row in cls.iterrows():
        if row["auc"] <= 0.5:
            raise AssertionError(
                f"classifier {row['layer']} test AUC {row['auc']:.3f} <= 0.5"
            )
    print("[verify] all classifier test AUCs > 0.5  ✓")


def print_summary(
    headline: pd.DataFrame,
    airport_tbl: pd.DataFrame,
    season_tbl: pd.DataFrame,
    severity_tbl: pd.DataFrame,
) -> None:
    pd.options.display.float_format = "{:.3f}".format
    print("\n== Headline regression metrics ==")
    reg = headline.dropna(subset=["mae"])[["model", "layer", "mae", "rmse", "r2"]]
    print(reg.to_string(index=False))
    print("\n== Headline classifier metrics ==")
    cls = headline.dropna(subset=["auc"])[
        ["model", "layer", "auc", "f1_at_0p5", "f1_calibrated", "brier", "calibrated_threshold"]
    ]
    print(cls.to_string(index=False))

    print("\n== Season slice (lgbm L1L2L3) ==")
    s = season_tbl[(season_tbl.model == "lgbm") & (season_tbl.layer == "L1L2L3")]
    print(s[["season", "n_rows", "mae", "rmse", "r2"]].to_string(index=False))

    print("\n== Severity slice (all lgbm layers) ==")
    v = severity_tbl[severity_tbl.model == "lgbm"]
    print(v[["layer", "severity", "n_rows", "mae", "rmse", "r2"]].to_string(index=False))

    print("\n== Top-5 airports by lgbm L1L2L3 MAE ==")
    a = airport_tbl[(airport_tbl.model == "lgbm") & (airport_tbl.layer == "L1L2L3")]
    a = a.sort_values("mae", ascending=False).head(5)
    print(a[["airport", "n_rows", "mae", "rmse", "r2"]].to_string(index=False))
    print("\n== Bottom-5 airports by lgbm L1L2L3 MAE ==")
    a = airport_tbl[(airport_tbl.model == "lgbm") & (airport_tbl.layer == "L1L2L3")]
    a = a.sort_values("mae", ascending=True).head(5)
    print(a[["airport", "n_rows", "mae", "rmse", "r2"]].to_string(index=False))


# ---- Main -----------------------------------------------------------------
def main() -> None:
    test_df = load_test()
    train_df = load_train()
    features_by_layer = load_feature_lists()
    airports = sorted(test_df[CAT_COL].unique())

    print(
        f"[load] test rows={len(test_df)}  airports={len(airports)}  "
        f"dates={test_df['date'].dt.date.nunique()}  "
        f"class balance={test_df[TARGET_CLS].mean():.4f}"
    )

    preds = generate_predictions(test_df, features_by_layer, airports)
    headline = compute_headline(preds, train_df, features_by_layer, airports)

    airport_tbl = metrics_by_airport(preds)
    season_tbl = metrics_by_season(preds)
    severity_tbl, _ = metrics_by_severity(preds, train_df)
    calibration_df = compute_calibration_curves(preds)

    write_outputs(
        preds, headline, airport_tbl, season_tbl, severity_tbl, calibration_df
    )

    plot_headline_mae_bar(headline)
    plot_calibration_curve(calibration_df)
    plot_pred_vs_actual_hub(preds, HUB_FOR_SCATTER)

    verify(preds, headline)
    print_summary(headline, airport_tbl, season_tbl, severity_tbl)
    print("\n[done] Phase 8 evaluation complete.")


if __name__ == "__main__":
    main()
