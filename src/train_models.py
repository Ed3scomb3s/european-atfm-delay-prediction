"""Phase 7 — Model training and cross-validated reporting.

Inputs
------
  data/processed/train.parquet           (42 720 rows × 40 cols)
  data/processed/feature_columns.json    (L1/L2/L3 feature lists, threshold)

Outputs
-------
  models/ridge_{L1,L1L2,L1L2L3}.joblib        (sklearn Pipeline: OHE + Imputer + Scaler + Ridge)
  models/lgbm_{L1,L1L2,L1L2L3}.joblib         (LGBMRegressor, objective='regression_l1')
  models/lgbm_cls_{L1,L1L2,L1L2L3}.joblib     (LGBMClassifier, objective='binary')
  models/cv_scores.csv                        ((1 naive + 3 ridge + 3 lgbm) × 5 folds = 35 rows)
  models/cv_scores_cls.csv                    (3 lgbm_cls × 5 folds = 15 rows)
  models/baseline_train_predictions.parquet   (airport, date, y_target, y_pred_naive)

Design decisions (user-approved 2026-04-13, Phase 7 kick-off Q&A)
----------------------------------------------------------------
  * CV: row-level `TimeSeriesSplit(n_splits=5)` over the (date, airport)-sorted
    training frame. 42 720 / 6 = 7 120 rows per fold = 178 days × 40 airports —
    fold boundaries fall exactly on day boundaries (verified before coding).
  * `airport` encoding:
      - Ridge: OneHotEncoder inside a ColumnTransformer (fit per fold inside the
        Pipeline so no peeking at the validation slice).
      - LGBM:  pandas `Categorical` with `categorical_feature=['airport']`.
  * Residual L2 NaN:
      - Ridge: `SimpleImputer(median)` as the first step of the numeric branch of
        the ColumnTransformer (fit per fold on training-slice only).
      - LGBM:  passed through natively (LightGBM learns 'send NaN left/right'
        per split) — matches the Phase 6 Q4 "do not pre-impute" agreement.
  * LGBM regressor: `objective='regression_l1'` + `eval_metric='l1'`  → MAE-optimal
    (y_target is 68% zeros with a long tail to 30 508 min, L2 would over-fit spikes).
  * LGBM classifier: `objective='binary'` + `eval_metric='auc'`.
  * Ridge alpha: single-loop CV over {1, 10, 100, 300, 1000, 3000, 10000}. Alpha with the lowest
    mean-fold MAE becomes best_alpha; the reported fold scores in cv_scores.csv
    are from that alpha's fits (mildly optimistic but the grid is tiny).
  * Phase 7 writes models + CV scores only. Test-set predictions are Phase 8's
    job (plan §8.1 "one script = one responsibility").
  * `louvain_community_size` is numeric — it is monotonic in community clustering
    (see Phase 5 Q2 note) and has no natural membership semantics as a label.

Regression guards (fail-loud)
-----------------------------
  * train.parquet has exactly EXPECTED_TRAIN_ROWS rows with 40 unique airports
    and zero NaN in either target column.
  * cv_scores.csv has exactly 35 rows, cv_scores_cls.csv exactly 15 rows.
  * Every LGBM CV fold's `best_iteration_` is < N_ESTIMATORS_CAP (early stopping
    must have fired — otherwise bump the cap and rerun).
  * LGBM L1+L2+L3 mean-fold CV MAE  <  naive-baseline mean-fold CV MAE
    (plan §7 verification — a bug, not a research finding, if it fails).
  * LGBM classifier mean CV AUC > 0.5 on every layer (no worse than random).
  * All 9 saved models round-trip through joblib.load and produce predictions
    with the expected shape on a 10-row training sample.

Recorded for Phase 8 (not a guard, a finding)
--------------------------------------------
  * Train class balance = 0.2500 exactly (by construction from the train-window
    75th-percentile threshold). Test class balance = 0.2878 — ~15 % more
    high-delay days in 2025 than in 2022-2024 at the train-fitted threshold.
    Phase 8 stratified metrics should call this shift out; the classifier's
    default 0.5 probability threshold may be overly conservative on 2025.
"""
from __future__ import annotations

import json
from statistics import median

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import DATA_PROCESSED, MODELS, SEED

# ---- Constants ------------------------------------------------------------
EXPECTED_TRAIN_ROWS = 42_720
EXPECTED_AIRPORTS = 40
N_SPLITS = 5

LAYERS: tuple[str, ...] = ("L1", "L1L2", "L1L2L3")

RIDGE_ALPHAS: tuple[float, ...] = (1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)

# Agent 08 Optuna best (shared structural hyperparameters for regressor + classifier).
# Agent 08 specified n_estimators=2000 as the Optuna search bound, but with the
# lower learning rate (0.01110) one L1+L2 fold hit the cap exactly on its first
# run — the existing early-stopping guard in verify_cv_results requires
# best_iter < cap, so we raise the cap to 3000 to let early stopping fire on
# every fold while keeping all other Optuna parameters unchanged.
LGBM_N_ESTIMATORS_CAP = 3000
LGBM_PARAMS = dict(
    objective="regression_l1",
    n_estimators=LGBM_N_ESTIMATORS_CAP,
    num_leaves=78,
    learning_rate=0.01110,
    max_depth=13,
    min_child_samples=59,
    feature_fraction=0.5547,
    bagging_fraction=0.9865,
    bagging_freq=2,
    lambda_l1=7.68e-4,
    lambda_l2=0.0193,
    random_state=SEED,
    verbose=-1,
)
LGBM_CLS_PARAMS = dict(
    objective="binary",
    n_estimators=LGBM_N_ESTIMATORS_CAP,
    num_leaves=78,
    learning_rate=0.01110,
    max_depth=13,
    min_child_samples=59,
    feature_fraction=0.5547,
    bagging_fraction=0.9865,
    bagging_freq=2,
    lambda_l1=7.68e-4,
    lambda_l2=0.0193,
    random_state=SEED,
    verbose=-1,
)
EARLY_STOPPING_ROUNDS = 100
N_ESTIMATORS_CAP = LGBM_PARAMS["n_estimators"]

EXPECTED_CV_ROWS = (1 + len(LAYERS) + len(LAYERS)) * N_SPLITS  # 35
EXPECTED_CV_CLS_ROWS = len(LAYERS) * N_SPLITS                   # 15

TARGET_REG = "y_target"
TARGET_CLS = "y_target_high"
CAT_COL = "airport"

CV_REG_COLS = ["model", "layer", "fold", "mae", "rmse", "r2", "best_iter", "alpha"]
CV_CLS_COLS = ["model", "layer", "fold", "auc", "f1", "brier", "best_iter"]


# ---- Load helpers ---------------------------------------------------------
def load_train() -> pd.DataFrame:
    path = DATA_PROCESSED / "train.parquet"
    df = pd.read_parquet(path)
    if len(df) != EXPECTED_TRAIN_ROWS:
        raise ValueError(
            f"{path.name}: {len(df)} rows, expected {EXPECTED_TRAIN_ROWS}"
        )
    if df[CAT_COL].nunique() != EXPECTED_AIRPORTS:
        raise ValueError(
            f"{path.name}: {df[CAT_COL].nunique()} airports, expected {EXPECTED_AIRPORTS}"
        )
    if df[TARGET_REG].isna().any() or df[TARGET_CLS].isna().any():
        raise ValueError("train.parquet has NaN in target columns")
    if df["delay_roll7_mean"].isna().any():
        raise ValueError(
            "train.parquet has NaN in delay_roll7_mean — Phase 6 drop contract violated"
        )
    return df.sort_values(["date", CAT_COL]).reset_index(drop=True)


def load_feature_lists() -> dict[str, list[str]]:
    fc = json.loads((DATA_PROCESSED / "feature_columns.json").read_text())
    return {
        "L1":     list(fc["L1"]),
        "L1L2":   list(fc["L1"]) + list(fc["L2"]),
        "L1L2L3": list(fc["L1"]) + list(fc["L2"]) + list(fc["L3"]),
    }


def build_cv_splits(n_rows: int) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(TimeSeriesSplit(n_splits=N_SPLITS).split(np.arange(n_rows)))


# ---- Metric helpers -------------------------------------------------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return mae, rmse, r2


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float, float]:
    auc = float(roc_auc_score(y_true, y_prob))
    f1 = float(f1_score(y_true, (y_prob >= 0.5).astype(int)))
    brier = float(brier_score_loss(y_true, y_prob))
    return auc, f1, brier


# ---- 7.1 Naive baseline ---------------------------------------------------
def cv_naive(df: pd.DataFrame, splits) -> list[dict]:
    y_pred = df["delay_roll7_mean"].to_numpy()
    y_true = df[TARGET_REG].to_numpy()
    rows = []
    for fold, (_, val_idx) in enumerate(splits):
        mae, rmse, r2 = regression_metrics(y_true[val_idx], y_pred[val_idx])
        rows.append(
            dict(
                model="naive",
                layer="L1",
                fold=fold,
                mae=mae,
                rmse=rmse,
                r2=r2,
                best_iter=np.nan,
                alpha=np.nan,
            )
        )
    return rows


def write_baseline_predictions(df: pd.DataFrame) -> None:
    out = df[[CAT_COL, "date", TARGET_REG, "delay_roll7_mean"]].rename(
        columns={"delay_roll7_mean": "y_pred_naive"}
    )
    path = MODELS / "baseline_train_predictions.parquet"
    out.to_parquet(path, index=False)
    print(f"[write] {path.name}  rows={len(out)}")


# ---- 7.3 Ridge ------------------------------------------------------------
def make_ridge_pipeline(numeric_features: list[str], alpha: float) -> Pipeline:
    numeric_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    features = ColumnTransformer(
        [
            (
                "airport",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                [CAT_COL],
            ),
            ("num", numeric_pipe, numeric_features),
        ]
    )
    return Pipeline([("features", features), ("ridge", Ridge(alpha=alpha))])


def cv_ridge(
    df: pd.DataFrame, splits, features: list[str], layer: str
) -> tuple[list[dict], float]:
    X = df[[CAT_COL] + features]
    y = df[TARGET_REG].to_numpy()

    scores: dict[float, list[tuple[float, float, float]]] = {a: [] for a in RIDGE_ALPHAS}
    for tr_idx, val_idx in splits:
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        for alpha in RIDGE_ALPHAS:
            model = make_ridge_pipeline(features, alpha)
            model.fit(X_tr, y_tr)
            pred = model.predict(X_val)
            scores[alpha].append(regression_metrics(y_val, pred))

    mean_mae = {a: float(np.mean([s[0] for s in scores[a]])) for a in RIDGE_ALPHAS}
    best_alpha = min(RIDGE_ALPHAS, key=lambda a: mean_mae[a])
    print(f"[ridge {layer}] alpha mean-MAE: {mean_mae}  → best={best_alpha}")

    rows = [
        dict(
            model="ridge",
            layer=layer,
            fold=fold,
            mae=scores[best_alpha][fold][0],
            rmse=scores[best_alpha][fold][1],
            r2=scores[best_alpha][fold][2],
            best_iter=np.nan,
            alpha=best_alpha,
        )
        for fold in range(N_SPLITS)
    ]
    return rows, best_alpha


def fit_ridge_final(df: pd.DataFrame, features: list[str], alpha: float) -> Pipeline:
    model = make_ridge_pipeline(features, alpha)
    model.fit(df[[CAT_COL] + features], df[TARGET_REG].to_numpy())
    return model


# ---- 7.4 LightGBM regressor ----------------------------------------------
def prepare_lgbm_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """`airport` becomes a pandas Categorical with the full 40-ICAO domain pinned,
    so a CV fold missing a rare airport cannot collapse the categorical set."""
    out = df[[CAT_COL] + features].copy()
    out[CAT_COL] = pd.Categorical(out[CAT_COL], categories=sorted(df[CAT_COL].unique()))
    return out


def cv_lgbm_reg(
    df: pd.DataFrame, splits, features: list[str], layer: str
) -> tuple[list[dict], int]:
    X = prepare_lgbm_frame(df, features)
    y = df[TARGET_REG].to_numpy()

    rows = []
    best_iters: list[int] = []
    for fold, (tr_idx, val_idx) in enumerate(splits):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        model = lgb.LGBMRegressor(**LGBM_PARAMS)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric="l1",
            categorical_feature=[CAT_COL],
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        best_it = int(model.best_iteration_)
        pred = model.predict(X_val, num_iteration=best_it)
        mae, rmse, r2 = regression_metrics(y_val, pred)
        rows.append(
            dict(
                model="lgbm",
                layer=layer,
                fold=fold,
                mae=mae,
                rmse=rmse,
                r2=r2,
                best_iter=best_it,
                alpha=np.nan,
            )
        )
        best_iters.append(best_it)
    final_n = int(median(best_iters))
    print(
        f"[lgbm  {layer}] fold best_iters={best_iters}  median={final_n}"
    )
    return rows, final_n


def fit_lgbm_reg_final(
    df: pd.DataFrame, features: list[str], n_estimators: int
) -> lgb.LGBMRegressor:
    params = dict(LGBM_PARAMS, n_estimators=n_estimators)
    model = lgb.LGBMRegressor(**params)
    X = prepare_lgbm_frame(df, features)
    y = df[TARGET_REG].to_numpy()
    model.fit(X, y, categorical_feature=[CAT_COL])
    return model


# ---- 7.5 LightGBM classifier ----------------------------------------------
def cv_lgbm_cls(
    df: pd.DataFrame, splits, features: list[str], layer: str
) -> tuple[list[dict], int]:
    X = prepare_lgbm_frame(df, features)
    y = df[TARGET_CLS].to_numpy().astype(int)

    rows = []
    best_iters: list[int] = []
    for fold, (tr_idx, val_idx) in enumerate(splits):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        model = lgb.LGBMClassifier(**LGBM_CLS_PARAMS)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            categorical_feature=[CAT_COL],
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        best_it = int(model.best_iteration_)
        prob = model.predict_proba(X_val, num_iteration=best_it)[:, 1]
        auc, f1, brier = classification_metrics(y_val, prob)
        rows.append(
            dict(
                model="lgbm_cls",
                layer=layer,
                fold=fold,
                auc=auc,
                f1=f1,
                brier=brier,
                best_iter=best_it,
            )
        )
        best_iters.append(best_it)
    final_n = int(median(best_iters))
    print(f"[lgbm_cls {layer}] fold best_iters={best_iters}  median={final_n}")
    return rows, final_n


def fit_lgbm_cls_final(
    df: pd.DataFrame, features: list[str], n_estimators: int
) -> lgb.LGBMClassifier:
    params = dict(LGBM_CLS_PARAMS, n_estimators=n_estimators)
    model = lgb.LGBMClassifier(**params)
    X = prepare_lgbm_frame(df, features)
    y = df[TARGET_CLS].to_numpy().astype(int)
    model.fit(X, y, categorical_feature=[CAT_COL])
    return model


# ---- Verification + IO ----------------------------------------------------
def save_model(model, name: str) -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / f"{name}.joblib"
    joblib.dump(model, path)
    print(f"[write] {path.name}")


def write_cv_scores(reg_rows: list[dict], cls_rows: list[dict]) -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    reg_df = pd.DataFrame(reg_rows, columns=CV_REG_COLS)
    cls_df = pd.DataFrame(cls_rows, columns=CV_CLS_COLS)
    reg_df.to_csv(MODELS / "cv_scores.csv", index=False)
    cls_df.to_csv(MODELS / "cv_scores_cls.csv", index=False)
    print(f"[write] cv_scores.csv      rows={len(reg_df)}")
    print(f"[write] cv_scores_cls.csv  rows={len(cls_df)}")


def verify_cv_results(reg_rows: list[dict], cls_rows: list[dict]) -> None:
    if len(reg_rows) != EXPECTED_CV_ROWS:
        raise AssertionError(
            f"cv_scores rows {len(reg_rows)} != {EXPECTED_CV_ROWS}"
        )
    if len(cls_rows) != EXPECTED_CV_CLS_ROWS:
        raise AssertionError(
            f"cv_scores_cls rows {len(cls_rows)} != {EXPECTED_CV_CLS_ROWS}"
        )

    for row in reg_rows:
        if row["model"] == "lgbm" and row["best_iter"] >= N_ESTIMATORS_CAP:
            raise AssertionError(
                f"LGBM fold {row['layer']} #{row['fold']} best_iter={row['best_iter']} "
                f"hit cap {N_ESTIMATORS_CAP} — raise n_estimators and rerun"
            )
    for row in cls_rows:
        if row["best_iter"] >= N_ESTIMATORS_CAP:
            raise AssertionError(
                f"LGBM_cls fold {row['layer']} #{row['fold']} best_iter={row['best_iter']} "
                f"hit cap {N_ESTIMATORS_CAP} — raise n_estimators and rerun"
            )

    df_reg = pd.DataFrame(reg_rows)
    naive_mean_mae = float(df_reg[df_reg.model == "naive"]["mae"].mean())
    lgbm_best_mean_mae = float(
        df_reg[(df_reg.model == "lgbm") & (df_reg.layer == "L1L2L3")]["mae"].mean()
    )
    if lgbm_best_mean_mae >= naive_mean_mae:
        raise AssertionError(
            f"LGBM L1+L2+L3 mean CV MAE {lgbm_best_mean_mae:.3f} "
            f">= naive baseline mean CV MAE {naive_mean_mae:.3f} — plan §7 check failed"
        )
    print(
        f"[verify] LGBM L1L2L3 CV MAE {lgbm_best_mean_mae:.3f} "
        f"< naive baseline {naive_mean_mae:.3f}  ✓"
    )

    df_cls = pd.DataFrame(cls_rows)
    for layer in LAYERS:
        auc_mean = float(df_cls[df_cls.layer == layer]["auc"].mean())
        if auc_mean <= 0.5:
            raise AssertionError(
                f"LGBM_cls {layer} mean CV AUC {auc_mean:.3f} <= 0.5 — no better than random"
            )


def verify_round_trip(df: pd.DataFrame, features_by_layer: dict[str, list[str]]) -> None:
    sample = df.sample(n=10, random_state=SEED)
    for layer, features in features_by_layer.items():
        ridge = joblib.load(MODELS / f"ridge_{layer}.joblib")
        ridge_pred = ridge.predict(sample[[CAT_COL] + features])
        if ridge_pred.shape != (10,):
            raise AssertionError(
                f"ridge_{layer} predict shape {ridge_pred.shape} != (10,)"
            )

        lgbm_X = prepare_lgbm_frame(sample, features)

        lgbm = joblib.load(MODELS / f"lgbm_{layer}.joblib")
        lgbm_pred = lgbm.predict(lgbm_X)
        if lgbm_pred.shape != (10,):
            raise AssertionError(
                f"lgbm_{layer} predict shape {lgbm_pred.shape} != (10,)"
            )

        lgbm_cls = joblib.load(MODELS / f"lgbm_cls_{layer}.joblib")
        cls_prob = lgbm_cls.predict_proba(lgbm_X)[:, 1]
        if cls_prob.shape != (10,):
            raise AssertionError(
                f"lgbm_cls_{layer} predict_proba shape {cls_prob.shape} != (10,)"
            )
        if ((cls_prob < 0) | (cls_prob > 1)).any():
            raise AssertionError(
                f"lgbm_cls_{layer} produced out-of-range probabilities"
            )

    print("[verify] joblib round-trip OK on 10-row sample for 9 models")


def print_summary(reg_rows: list[dict], cls_rows: list[dict]) -> None:
    reg = pd.DataFrame(reg_rows)
    cls = pd.DataFrame(cls_rows)
    print("\n== Regression CV summary (mean ± std over 5 folds) ==")
    reg_summary = (
        reg.groupby(["model", "layer"])[["mae", "rmse", "r2"]]
        .agg(["mean", "std"])
        .round(3)
    )
    print(reg_summary.to_string())
    print("\n== Classifier CV summary (mean ± std over 5 folds) ==")
    cls_summary = (
        cls.groupby(["model", "layer"])[["auc", "f1", "brier"]]
        .agg(["mean", "std"])
        .round(4)
    )
    print(cls_summary.to_string())


# ---- Main -----------------------------------------------------------------
def main() -> None:
    df = load_train()
    features_by_layer = load_feature_lists()
    splits = build_cv_splits(len(df))

    print(
        f"[load] train rows={len(df)}  airports={df[CAT_COL].nunique()}  "
        f"dates={df['date'].dt.date.nunique()}  "
        f"class balance={df[TARGET_CLS].mean():.4f}"
    )

    reg_rows: list[dict] = []
    cls_rows: list[dict] = []

    # 7.1 Naive baseline --------------------------------------------------
    reg_rows.extend(cv_naive(df, splits))
    write_baseline_predictions(df)

    # 7.3 Ridge × 3 layers ------------------------------------------------
    for layer, features in features_by_layer.items():
        layer_rows, best_alpha = cv_ridge(df, splits, features, layer)
        reg_rows.extend(layer_rows)
        final_ridge = fit_ridge_final(df, features, best_alpha)
        save_model(final_ridge, f"ridge_{layer}")

    # 7.4 LightGBM × 3 layers ---------------------------------------------
    for layer, features in features_by_layer.items():
        layer_rows, final_n = cv_lgbm_reg(df, splits, features, layer)
        reg_rows.extend(layer_rows)
        final_lgbm = fit_lgbm_reg_final(df, features, final_n)
        save_model(final_lgbm, f"lgbm_{layer}")

    # 7.5 LightGBM classifier × 3 layers ----------------------------------
    for layer, features in features_by_layer.items():
        layer_rows, final_n = cv_lgbm_cls(df, splits, features, layer)
        cls_rows.extend(layer_rows)
        final_cls = fit_lgbm_cls_final(df, features, final_n)
        save_model(final_cls, f"lgbm_cls_{layer}")

    write_cv_scores(reg_rows, cls_rows)
    verify_cv_results(reg_rows, cls_rows)
    verify_round_trip(df, features_by_layer)
    print_summary(reg_rows, cls_rows)
    print("\n[done] Phase 7 training complete.")


if __name__ == "__main__":
    main()
