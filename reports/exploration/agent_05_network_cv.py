"""Agent 05 — Network feature engineering CV sweep.

Replicates src/train_models.py LGBM L1+L2+L3 protocol and measures MAE delta
from adding one candidate L3 feature at a time.

Leakage rules:
- All new features use only info available on/before day t (the row's date).
- y_target[t] = y[t+1], delay_lag_1[t] = y[t-1], upstream_delay_exposure[t]
  is already built from origin delays on day t-1 (see src/build_l3_network.py
  compute_exposure), so it's safe to use at row t.
- Per-airport percentiles for the spike indicator are fit on TRAIN ROWS ONLY
  within each CV fold's training slice.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path("/Users/etienne/Documents/Emerging Topics Final Presentation")
DATA_PROCESSED = ROOT / "data/processed"
DATA_INTERIM = ROOT / "data/interim"
TMP = ROOT / "data/tmp"
TMP.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SPLITS = 5
CAT_COL = "airport"
TARGET = "y_target"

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
EARLY_STOPPING = 100


def load_base() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    tr = pd.read_parquet(DATA_PROCESSED / "train.parquet")
    tr = tr.sort_values(["date", CAT_COL]).reset_index(drop=True)
    fc = json.loads((DATA_PROCESSED / "feature_columns.json").read_text())
    feats = {
        "L1": list(fc["L1"]),
        "L2": list(fc["L2"]),
        "L3": list(fc["L3"]),
    }
    return tr, feats


def compute_2hop_exposure(dates: pd.DatetimeIndex, top40: list[str]) -> pd.DataFrame:
    """(W @ W) applied to delay vector at day t-2 — indirect propagation.

    Builds upstream-style W per month, propagates y[t-2] through W twice, yields
    feature at row t. Row t has y[t-2] = delay_lag_2, so this is safe.
    """
    l1c = pd.read_parquet(DATA_INTERIM / "l1_clean.parquet")
    od = pd.read_parquet(DATA_INTERIM / "od_monthly.parquet")
    N = len(top40)
    airport_idx = {a: i for i, a in enumerate(top40)}
    D_df = l1c.pivot(index="date", columns="airport", values="y")
    D_df = D_df.reindex(index=dates, columns=top40).fillna(0.0)
    D = D_df.to_numpy(dtype=np.float64)
    # shift 2 days: row t carries delay at t-2
    D_shift2 = np.zeros_like(D)
    D_shift2[2:] = D[:-2]

    od_top = od[od["adep"].isin(top40) & od["ades"].isin(top40)].copy()
    od_top["src_idx"] = od_top["adep"].map(airport_idx).astype("int64")
    od_top["dst_idx"] = od_top["ades"].map(airport_idx).astype("int64")

    ym_per_date = dates.strftime("%Y-%m").to_numpy()
    T = len(dates)
    twohop = np.zeros((T, N), dtype=np.float64)
    for ym, sub in od_top.groupby("year_month", sort=True):
        r = sub["src_idx"].to_numpy()
        c = sub["dst_idx"].to_numpy()
        w = sub["n_flights"].to_numpy(dtype=np.float64)
        W = coo_matrix((w, (r, c)), shape=(N, N)).toarray()
        denom1 = W.sum(axis=0)
        W_norm = np.divide(
            W, denom1, out=np.zeros_like(W), where=(denom1 > 0)
        )  # col-stochastic upstream operator
        W2 = W_norm @ W_norm  # (W_norm)^2: 2-hop upstream propagation
        mask = ym_per_date == ym
        if not mask.any():
            continue
        twohop[mask] = D_shift2[mask] @ W2

    out = pd.DataFrame(twohop, index=dates, columns=top40)
    out.index.name = "date"
    out.columns.name = "airport"
    return out.stack().rename("upstream_2hop").reset_index()


def compute_hub_filtered_upstream(
    dates: pd.DatetimeIndex, top40: list[str], l3_base: pd.DataFrame
) -> pd.DataFrame:
    """Upstream exposure restricted to OD partners with pagerank > 0.02.

    Uses pagerank FROM THE CURRENT MONTH (computed on full graph, no leakage
    since pagerank is structural and does not use delay info). Reuses l3_base
    airport pagerank per year-month: an origin i contributes if pagerank(i, ym)
    > 0.02.
    """
    l1c = pd.read_parquet(DATA_INTERIM / "l1_clean.parquet")
    od = pd.read_parquet(DATA_INTERIM / "od_monthly.parquet")
    N = len(top40)
    airport_idx = {a: i for i, a in enumerate(top40)}

    D_df = l1c.pivot(index="date", columns="airport", values="y")
    D_df = D_df.reindex(index=dates, columns=top40).fillna(0.0)
    D = D_df.to_numpy(dtype=np.float64)
    D_shift1 = np.zeros_like(D)
    D_shift1[1:] = D[:-1]

    od_top = od[od["adep"].isin(top40) & od["ades"].isin(top40)].copy()
    od_top["src_idx"] = od_top["adep"].map(airport_idx).astype("int64")
    od_top["dst_idx"] = od_top["ades"].map(airport_idx).astype("int64")

    # pagerank per (airport, year_month) from the already-computed l3_base
    l3_base = l3_base.copy()
    l3_base["year_month"] = pd.to_datetime(l3_base["date"]).dt.strftime("%Y-%m")
    pr = (
        l3_base.groupby(["airport", "year_month"])["pagerank"]
        .first()
        .reset_index()
    )

    ym_per_date = dates.strftime("%Y-%m").to_numpy()
    T = len(dates)
    out_arr = np.zeros((T, N), dtype=np.float64)

    for ym, sub in od_top.groupby("year_month", sort=True):
        r = sub["src_idx"].to_numpy()
        c = sub["dst_idx"].to_numpy()
        w = sub["n_flights"].to_numpy(dtype=np.float64)
        W = coo_matrix((w, (r, c)), shape=(N, N)).toarray()

        pr_ym = pr[pr["year_month"] == ym].set_index("airport")["pagerank"]
        pr_vec = np.zeros(N, dtype=np.float64)
        for a, i in airport_idx.items():
            pr_vec[i] = float(pr_ym.get(a, 0.0))
        origin_keep = (pr_vec > 0.02).astype(np.float64)  # mask rows

        W_f = W * origin_keep[:, None]  # zero out non-hub origins
        denom = W_f.sum(axis=0)
        mask = ym_per_date == ym
        if not mask.any():
            continue
        numer = D_shift1[mask] @ W_f
        out_arr[mask] = np.divide(
            numer, denom, out=np.zeros_like(numer), where=(denom > 0)
        )

    df = pd.DataFrame(out_arr, index=dates, columns=top40)
    df.index.name = "date"
    df.columns.name = "airport"
    return df.stack().rename("upstream_hub_filtered").reset_index()


def add_candidate_features(
    tr: pd.DataFrame, l3_full: pd.DataFrame
) -> pd.DataFrame:
    """Add all candidate features to the train frame.

    All are row-wise computable from already-present leakage-safe columns
    except the 2-hop and hub-filtered ones, which we precompute per-month.
    """
    df = tr.copy().sort_values([CAT_COL, "date"]).reset_index(drop=True)

    # 1. Time-decayed upstream: weights 0.5/0.3/0.2 on upstream at t, t-1, t-2
    #    upstream_delay_exposure[t] already uses y[t-1], so no extra shift needed.
    grp = df.groupby(CAT_COL, sort=False, observed=True)["upstream_delay_exposure"]
    df["upstream_decay3"] = (
        0.5 * df["upstream_delay_exposure"]
        + 0.3 * grp.shift(1).fillna(0.0)
        + 0.2 * grp.shift(2).fillna(0.0)
    )

    # 2. DoD change in upstream exposure
    df["upstream_dod_change"] = (
        df["upstream_delay_exposure"] - grp.shift(1).fillna(0.0)
    )

    # 5. Ratio: upstream / (roll7 + 1)
    df["upstream_ratio_baseline"] = (
        df["upstream_delay_exposure"] / (df["delay_roll7_mean"] + 1.0)
    )

    # 6. Centrality × lag interaction
    df["pagerank_x_lag1"] = df["pagerank"] * df["delay_lag_1"]

    # 7. Traffic-flow-normalised exposure
    df["upstream_per_indeg"] = (
        df["upstream_delay_exposure"] / (df["weighted_in_degree"] + 1.0)
    )

    # Resort into canonical (date, airport) order for CV splits.
    df = df.sort_values(["date", CAT_COL]).reset_index(drop=True)

    # 4. 2-hop upstream exposure
    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    top40 = sorted(df[CAT_COL].unique())
    twohop = compute_2hop_exposure(dates, top40)
    df = df.merge(twohop, on=[CAT_COL, "date"], how="left")

    # 3. Hub-filtered upstream (uses l3 full for pagerank per month)
    hub = compute_hub_filtered_upstream(dates, top40, l3_full)
    df = df.merge(hub, on=[CAT_COL, "date"], how="left")

    df = df.sort_values(["date", CAT_COL]).reset_index(drop=True)
    return df


def add_spike_indicator_fold(
    df: pd.DataFrame, tr_idx: np.ndarray
) -> pd.Series:
    """Per-airport p95 on training rows only (leakage-safe per fold).
    Returns a Series aligned with df index of 0/1 spike indicator."""
    tr_mask = np.zeros(len(df), dtype=bool)
    tr_mask[tr_idx] = True
    p95 = (
        df.loc[tr_mask]
        .groupby(CAT_COL, observed=True)["upstream_delay_exposure"]
        .quantile(0.95)
    )
    thresh = df[CAT_COL].map(p95).fillna(df["upstream_delay_exposure"].max() + 1)
    return (df["upstream_delay_exposure"] > thresh).astype(int)


def prepare_lgbm_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = df[[CAT_COL] + features].copy()
    out[CAT_COL] = pd.Categorical(
        out[CAT_COL], categories=sorted(df[CAT_COL].unique())
    )
    return out


def cv_lgbm(df: pd.DataFrame, features: list[str]) -> tuple[float, float, list[int]]:
    X = prepare_lgbm_frame(df, features)
    y = df[TARGET].to_numpy()
    splits = list(TimeSeriesSplit(n_splits=N_SPLITS).split(np.arange(len(df))))
    maes: list[float] = []
    iters: list[int] = []
    for tr_idx, val_idx in splits:
        X_tr = X.iloc[tr_idx]
        X_val = X.iloc[val_idx]
        y_tr = y[tr_idx]
        y_val = y[val_idx]
        model = lgb.LGBMRegressor(**LGBM_PARAMS)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric="l1",
            categorical_feature=[CAT_COL],
            callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
        )
        best_it = int(model.best_iteration_)
        pred = model.predict(X_val, num_iteration=best_it)
        maes.append(float(mean_absolute_error(y_val, pred)))
        iters.append(best_it)
    return float(np.mean(maes)), float(np.std(maes)), iters


def cv_lgbm_with_spike(df: pd.DataFrame, base_feats: list[str]) -> tuple[float, float, list[int]]:
    """Special CV for spike indicator: p95 fitted per airport per fold's train slice."""
    y = df[TARGET].to_numpy()
    splits = list(TimeSeriesSplit(n_splits=N_SPLITS).split(np.arange(len(df))))
    maes: list[float] = []
    iters: list[int] = []
    for tr_idx, val_idx in splits:
        spike = add_spike_indicator_fold(df, tr_idx)
        df_fold = df.copy()
        df_fold["upstream_spike_p95"] = spike
        feats = base_feats + ["upstream_spike_p95"]
        X = prepare_lgbm_frame(df_fold, feats)
        X_tr = X.iloc[tr_idx]
        X_val = X.iloc[val_idx]
        y_tr = y[tr_idx]
        y_val = y[val_idx]
        model = lgb.LGBMRegressor(**LGBM_PARAMS)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric="l1",
            categorical_feature=[CAT_COL],
            callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
        )
        best_it = int(model.best_iteration_)
        pred = model.predict(X_val, num_iteration=best_it)
        maes.append(float(mean_absolute_error(y_val, pred)))
        iters.append(best_it)
    return float(np.mean(maes)), float(np.std(maes)), iters


def main() -> None:
    tr, feats = load_base()
    base_feats = feats["L1"] + feats["L2"] + feats["L3"]
    print(f"[load] train rows={len(tr)} base_feats={len(base_feats)}")

    # Baseline
    print("[cv] baseline L1+L2+L3...")
    base_mae, base_std, base_iters = cv_lgbm(tr, base_feats)
    print(f"  baseline MAE={base_mae:.3f} ± {base_std:.3f}  iters={base_iters}")

    # Build augmented frame with all candidates
    l3_full = pd.read_parquet(DATA_PROCESSED / "l3_features.parquet")
    aug = add_candidate_features(tr, l3_full)
    # Save for audit
    cand_cols = [
        "upstream_decay3", "upstream_dod_change", "upstream_ratio_baseline",
        "pagerank_x_lag1", "upstream_per_indeg", "upstream_2hop",
        "upstream_hub_filtered",
    ]
    aug_out = aug[[CAT_COL, "date"] + cand_cols].copy()
    aug_out.to_parquet(TMP / "agent_05_candidates.parquet", index=False)
    print(f"[save] {TMP / 'agent_05_candidates.parquet'}")

    results: list[dict] = []
    results.append(dict(
        name="baseline_L1L2L3", mae=base_mae, std=base_std,
        delta=0.0, iters=str(base_iters),
    ))

    for cand in cand_cols:
        mae, std, iters = cv_lgbm(aug, base_feats + [cand])
        delta = mae - base_mae
        print(f"  + {cand:28s} MAE={mae:.3f} ± {std:.3f}  Δ={delta:+.4f}")
        results.append(dict(
            name=cand, mae=mae, std=std, delta=delta, iters=str(iters),
        ))

    # Spike indicator (fold-local fit)
    print("[cv] upstream_spike_p95 (per-fold percentile)...")
    mae, std, iters = cv_lgbm_with_spike(aug, base_feats)
    print(f"  + upstream_spike_p95 MAE={mae:.3f} ± {std:.3f} Δ={mae-base_mae:+.4f}")
    results.append(dict(
        name="upstream_spike_p95", mae=mae, std=std,
        delta=mae - base_mae, iters=str(iters),
    ))

    # Top-2 combinations (greedy)
    print("[cv] top-2 combination...")
    sorted_cands = sorted(
        [r for r in results if r["name"] != "baseline_L1L2L3"],
        key=lambda r: r["delta"],
    )
    top2 = [sorted_cands[0]["name"], sorted_cands[1]["name"]]
    if "upstream_spike_p95" in top2:
        # fallback to next, keep path simple
        extras = [c for c in cand_cols if c not in top2]
        combo_feats = base_feats + [x for x in top2 if x != "upstream_spike_p95"]
        # emulate spike per fold
        print(f"  combining {top2} (spike fold-local)")
        mae, std, iters = cv_lgbm_with_spike(aug, combo_feats)
    else:
        combo_feats = base_feats + top2
        mae, std, iters = cv_lgbm(aug, combo_feats)
    print(f"  combo {top2} MAE={mae:.3f} ± {std:.3f} Δ={mae-base_mae:+.4f}")
    results.append(dict(
        name=f"combo[{'+'.join(top2)}]", mae=mae, std=std,
        delta=mae - base_mae, iters=str(iters),
    ))

    res_df = pd.DataFrame(results)
    res_df.to_csv(TMP / "agent_05_cv_results.csv", index=False)
    print(f"[save] {TMP / 'agent_05_cv_results.csv'}")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
