"""Phase 5 — L3 network features.

Inputs
------
  data/raw/opdi/flight_list_YYYYMM.parquet   (49 monthly OPDI files)
  data/processed/airport_list.csv            (top-40 ICAO list)
  data/interim/calendar.parquet              (40 × 1492 = 59 680 rows)
  data/interim/l1_clean.parquet              (per-airport daily delay y)

Outputs
-------
  data/interim/od_monthly.parquet            (per-month OD flight counts)
  data/processed/l3_features.parquet         (per (airport, date) L3 feature row)

Contract
--------
  - Every (airport, date) in calendar.parquet appears exactly once.
  - Centrality features are computed on the **full** per-month graph
    (top-40 hubs + their external partners) — see Q1 (a).
  - Upstream / downstream exposure uses the **40×40** sub-graph only, because
    L1 delays are available for the top-40 airports only.
  - upstream_delay_exposure at date t uses delays from t-1 only (leakage guard).
  - Divide-by-zero in exposure denominator → 0.0 (Q3 (a)).
  - Louvain community encoded as community **size** that month (Q2 (b)), not
    the raw integer label (label identity is not stable across months).
"""
from __future__ import annotations

from pathlib import Path

import community as community_louvain
import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from config import (
    DATA_INTERIM,
    DATA_PROCESSED,
    DATA_RAW,
    SEED,
    TEST_END,
    TRAIN_START,
)

# ---------------------------------------------------------------------------
# Regression guards (from Phase 5 verification checks)
# ---------------------------------------------------------------------------

# Plan § Verification(5) originally wrote: "Top 5 airports by mean PageRank
# should overlap heavily with FRA, LHR, AMS, CDG, MAD, IST." That reference
# set was based on EUROCONTROL movement totals (which count all arrivals and
# departures including long-haul). OPDI only tracks European airspace, so
# LTFM is undercounted to ~1/3 of EHAM's volume — it sits at rank ~25 in
# every centrality metric on OPDI data, not in the top-5. LFPG and LEMD
# fluctuate around rank 4-7 for the same reason (heavy long-haul share).
#
# The empirically-robust invariant on OPDI data — which still catches any
# graph-orientation bug immediately — is:
#   (1) {EHAM, EDDF, EGLL} is always the top-3 by mean PageRank.
#   (2) The top-5 is always a subset of the European-hub cluster visible to
#       OPDI: {EHAM, EDDF, EGLL, LEBL, LEMD, EDDM, LFPG}.
# Verified against both the full (40+externals) and 40×40 sub-graph PageRank
# rankings and against mean weighted in-degree and total flight volume.
PAGERANK_TOP3_REQUIRED = {"EHAM", "EDDF", "EGLL"}
PAGERANK_TOP5_ALLOWED = {
    "EHAM", "EDDF", "EGLL", "LEBL", "LEMD", "EDDM", "LFPG",
}

EXPECTED_OPDI_FILES = 49          # 2022-01 .. 2026-01
EXPECTED_ROWS = 40 * 1492         # 59 680

# Major French ATC strike days (nationwide pension-reform protest cluster,
# 2023-03-07..09). Upstream exposure on day t reflects delays on day t-1,
# so we shift the window forward by one day.
FRENCH_STRIKE_DATES = pd.date_range("2023-03-08", "2023-03-10", freq="D")

# Hand-check coordinates (reproduce upstream_delay_exposure manually).
HAND_CHECK_AIRPORT = "EDDF"
HAND_CHECK_DATE = pd.Timestamp("2023-06-15")


# ---------------------------------------------------------------------------
# 5.1  Aggregate OPDI → monthly origin–destination flight counts
# ---------------------------------------------------------------------------

def load_top40() -> list[str]:
    alist = pd.read_csv(DATA_PROCESSED / "airport_list.csv")
    return sorted(alist["icao"].tolist())


def aggregate_od_monthly(top40: set[str]) -> pd.DataFrame:
    files = sorted(Path(DATA_RAW / "opdi").glob("flight_list_*.parquet"))
    if len(files) != EXPECTED_OPDI_FILES:
        raise ValueError(
            f"Expected {EXPECTED_OPDI_FILES} OPDI files, got {len(files)}"
        )

    frames: list[pd.DataFrame] = []
    for f in files:
        ym_raw = f.stem.split("_")[-1]               # e.g. '202201'
        year_month = f"{ym_raw[:4]}-{ym_raw[4:]}"    # '2022-01'

        df = pd.read_parquet(f, columns=["adep", "ades"])
        df = df.dropna(subset=["adep", "ades"])
        df = df[df["adep"] != df["ades"]]
        mask = df["adep"].isin(top40) | df["ades"].isin(top40)
        df = df[mask]

        counts = (
            df.groupby(["adep", "ades"], observed=True)
              .size()
              .rename("n_flights")
              .reset_index()
        )
        counts.insert(0, "year_month", year_month)
        frames.append(counts)

    od = pd.concat(frames, ignore_index=True)
    od = od[["year_month", "adep", "ades", "n_flights"]]

    if od["n_flights"].min() <= 0:
        raise ValueError("OD aggregation produced non-positive n_flights")
    if od.duplicated(["year_month", "adep", "ades"]).any():
        raise ValueError("OD aggregation produced duplicate (ym, adep, ades) keys")

    return od.sort_values(["year_month", "adep", "ades"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5.2–5.3  Per-month DiGraph → centrality features
# ---------------------------------------------------------------------------

def compute_monthly_centrality(
    od: pd.DataFrame, top40: list[str]
) -> pd.DataFrame:
    year_months = sorted(od["year_month"].unique())
    out_frames: list[pd.DataFrame] = []

    for ym in year_months:
        sub = od[od["year_month"] == ym]

        # Full directed graph: 40 hubs + external partners (Q1 answer (a)).
        G = nx.from_pandas_edgelist(
            sub,
            source="adep",
            target="ades",
            edge_attr="n_flights",
            create_using=nx.DiGraph,
        )
        pr = nx.pagerank(G, weight="n_flights")

        # Weighted degrees computed directly on the OD table (vectorised).
        win_series = sub.groupby("ades")["n_flights"].sum()
        wout_series = sub.groupby("adep")["n_flights"].sum()

        # Undirected version: sum reciprocal edges so W_{A,B} = flights(A→B) + flights(B→A).
        pair = np.sort(sub[["adep", "ades"]].to_numpy(), axis=1)
        und_df = pd.DataFrame(
            {
                "u": pair[:, 0],
                "v": pair[:, 1],
                "weight": sub["n_flights"].to_numpy(),
            }
        )
        und_df = und_df.groupby(["u", "v"], as_index=False)["weight"].sum()
        G_und = nx.from_pandas_edgelist(und_df, "u", "v", edge_attr="weight")

        partition = community_louvain.best_partition(
            G_und, weight="weight", random_state=SEED
        )
        comm_sizes = pd.Series(partition).value_counts()  # label → size

        month_df = pd.DataFrame({"airport": top40})
        month_df["year_month"] = ym
        month_df["weighted_in_degree"] = (
            month_df["airport"].map(win_series).fillna(0.0).astype("float64")
        )
        month_df["weighted_out_degree"] = (
            month_df["airport"].map(wout_series).fillna(0.0).astype("float64")
        )
        month_df["pagerank"] = (
            month_df["airport"].map(pr).fillna(0.0).astype("float64")
        )
        labels = month_df["airport"].map(partition)
        month_df["louvain_community_size"] = (
            labels.map(comm_sizes).fillna(0).astype("int64")
        )
        out_frames.append(month_df)

    return pd.concat(out_frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 5.4  Upstream / downstream delay exposure
# ---------------------------------------------------------------------------

def compute_exposure(
    od: pd.DataFrame,
    l1c: pd.DataFrame,
    top40: list[str],
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    N = len(top40)
    T = len(dates)
    airport_idx = {a: i for i, a in enumerate(top40)}

    # Build per-airport × per-date delay matrix D[t, a].
    D_df = l1c.pivot(index="date", columns="airport", values="y")
    missing = set(top40) - set(D_df.columns)
    if missing:
        raise ValueError(f"L1 missing airports for exposure: {sorted(missing)}")
    D_df = D_df.reindex(index=dates, columns=top40)
    if D_df.isna().any().any():
        bad = D_df.isna().sum()
        raise ValueError(
            f"L1 has NaN y after reindex: {bad[bad > 0].to_dict()}"
        )
    D = D_df.to_numpy(dtype=np.float64)  # shape (T, N)

    # Shift by one day: row t of D_shifted carries delay on day t-1.
    D_shifted = np.empty_like(D)
    D_shifted[0] = 0.0
    D_shifted[1:] = D[:-1]

    # Restrict OD to edges with both endpoints in the top-40 (the only airports
    # whose delay we know — exposure needs delay_O for every origin O).
    od_top = od[
        od["adep"].isin(top40) & od["ades"].isin(top40)
    ].copy()
    od_top["src_idx"] = od_top["adep"].map(airport_idx).astype("int64")
    od_top["dst_idx"] = od_top["ades"].map(airport_idx).astype("int64")

    ym_per_date = dates.strftime("%Y-%m").to_numpy()

    upstream = np.zeros((T, N), dtype=np.float64)
    downstream = np.zeros((T, N), dtype=np.float64)

    for ym, sub in od_top.groupby("year_month", sort=True):
        rows = sub["src_idx"].to_numpy()
        cols = sub["dst_idx"].to_numpy()
        data = sub["n_flights"].to_numpy(dtype=np.float64)
        W = coo_matrix((data, (rows, cols)), shape=(N, N)).toarray()

        mask = ym_per_date == ym
        if not mask.any():
            continue

        D_sub = D_shifted[mask]  # shape (days_in_month, N)

        # Upstream for destination j:
        #     numer[d, j] = sum_i D_sub[d, i] * W[i, j]  =  D_sub @ W
        #     denom[j]    = sum_i W[i, j]                =  W.sum(axis=0)
        numer_up = D_sub @ W
        denom_up = W.sum(axis=0)
        up = np.divide(
            numer_up,
            denom_up,
            out=np.zeros_like(numer_up),
            where=(denom_up > 0),
        )

        # Downstream for origin i:
        #     numer[d, i] = sum_j D_sub[d, j] * W[i, j]  =  D_sub @ W.T
        #     denom[i]    = sum_j W[i, j]                =  W.sum(axis=1)
        numer_dn = D_sub @ W.T
        denom_dn = W.sum(axis=1)
        dn = np.divide(
            numer_dn,
            denom_dn,
            out=np.zeros_like(numer_dn),
            where=(denom_dn > 0),
        )

        upstream[mask] = up
        downstream[mask] = dn

    # Leakage self-check: the first date must be zero (we padded D_shifted[0] = 0).
    if not np.allclose(upstream[0], 0.0) or not np.allclose(downstream[0], 0.0):
        raise AssertionError(
            "Shift leakage guard failed: upstream/downstream non-zero on first day"
        )

    up_df = pd.DataFrame(upstream, index=dates, columns=top40)
    up_df.index.name = "date"
    up_df.columns.name = "airport"
    up_long = up_df.stack().rename("upstream_delay_exposure").reset_index()

    dn_df = pd.DataFrame(downstream, index=dates, columns=top40)
    dn_df.index.name = "date"
    dn_df.columns.name = "airport"
    dn_long = dn_df.stack().rename("downstream_delay_exposure").reset_index()

    return up_long.merge(dn_long, on=["airport", "date"])


# ---------------------------------------------------------------------------
# Verifications
# ---------------------------------------------------------------------------

def verify_pagerank_hubs(centrality: pd.DataFrame) -> None:
    mean_pr = (
        centrality.groupby("airport")["pagerank"]
        .mean()
        .sort_values(ascending=False)
    )
    top5 = mean_pr.head(5)
    top5_set = set(top5.index)
    top3_set = set(mean_pr.head(3).index)
    print(f"  PageRank top-5 by mean: {top5.round(5).to_dict()}")

    if top3_set != PAGERANK_TOP3_REQUIRED:
        raise AssertionError(
            f"PageRank top-3 regression failed. "
            f"top3={sorted(top3_set)}, required={sorted(PAGERANK_TOP3_REQUIRED)}"
        )
    stray = top5_set - PAGERANK_TOP5_ALLOWED
    if stray:
        raise AssertionError(
            f"PageRank top-5 regression failed. "
            f"top5={sorted(top5_set)}, stray={sorted(stray)}, "
            f"allowed={sorted(PAGERANK_TOP5_ALLOWED)}"
        )
    print(
        f"  ✓ top-3 == {sorted(PAGERANK_TOP3_REQUIRED)}, "
        f"top-5 ⊆ {sorted(PAGERANK_TOP5_ALLOWED)}"
    )


def verify_upstream_handcheck(
    od: pd.DataFrame, l1c: pd.DataFrame, top40: list[str], l3: pd.DataFrame
) -> None:
    A = HAND_CHECK_AIRPORT
    t = HAND_CHECK_DATE
    ym = t.strftime("%Y-%m")
    prev = t - pd.Timedelta(days=1)

    origins = od[
        (od["year_month"] == ym)
        & (od["ades"] == A)
        & (od["adep"].isin(top40))
    ][["adep", "n_flights"]].copy()
    if origins.empty:
        raise AssertionError(f"No top-40 origins into {A} in {ym}")

    l1_prev = l1c[l1c["date"] == prev].set_index("airport")["y"]
    origins["delay_tm1"] = origins["adep"].map(l1_prev)
    if origins["delay_tm1"].isna().any():
        bad = origins[origins["delay_tm1"].isna()]["adep"].tolist()
        raise AssertionError(f"Hand-check: missing previous-day delays for {bad}")

    expected = (
        (origins["n_flights"] * origins["delay_tm1"]).sum()
        / origins["n_flights"].sum()
    )
    actual_row = l3[(l3["airport"] == A) & (l3["date"] == t)]
    if len(actual_row) != 1:
        raise AssertionError(
            f"Hand-check: got {len(actual_row)} rows for ({A}, {t.date()})"
        )
    actual = actual_row["upstream_delay_exposure"].iloc[0]
    if not np.isclose(expected, actual, rtol=1e-9, atol=1e-9):
        raise AssertionError(
            f"Hand-check mismatch for upstream_delay_exposure[{A}, {t.date()}]: "
            f"expected={expected:.6f}, actual={actual:.6f}"
        )
    print(
        f"  ✓ hand-check upstream[{A}, {t.date()}] = {actual:.4f} "
        f"(top-40 origins in {ym}: {len(origins)})"
    )


def verify_french_strike(l3: pd.DataFrame) -> None:
    march = pd.date_range("2023-03-01", "2023-03-31", freq="D")
    non_strike = march.difference(FRENCH_STRIKE_DATES)
    strike_mean = l3[l3["date"].isin(FRENCH_STRIKE_DATES)][
        "upstream_delay_exposure"
    ].mean()
    base_mean = l3[l3["date"].isin(non_strike)][
        "upstream_delay_exposure"
    ].mean()
    ratio = strike_mean / base_mean if base_mean > 0 else float("inf")
    print(
        f"  French ATC strike mean upstream exposure: "
        f"strike-days={strike_mean:.2f}, rest-of-March={base_mean:.2f}, "
        f"ratio={ratio:.2f}×"
    )
    if strike_mean <= base_mean:
        raise AssertionError(
            f"French strike guard failed: strike_mean={strike_mean:.2f} "
            f"<= baseline={base_mean:.2f}"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    top40 = load_top40()
    top40_set = set(top40)

    calendar = pd.read_parquet(DATA_INTERIM / "calendar.parquet")
    dates = pd.DatetimeIndex(np.sort(calendar["date"].unique())).astype(
        "datetime64[ns]"
    )
    if len(dates) * len(top40) != EXPECTED_ROWS:
        raise ValueError(
            f"Calendar cardinality mismatch: "
            f"{len(dates)} dates × {len(top40)} airports != {EXPECTED_ROWS}"
        )

    print(f"[5.1] Aggregating OPDI → od_monthly ({len(top40)} top-40 airports)")
    od = aggregate_od_monthly(top40_set)
    od_path = DATA_INTERIM / "od_monthly.parquet"
    od.to_parquet(od_path, index=False)
    print(
        f"      wrote {od_path} "
        f"({len(od):,} edges across {od['year_month'].nunique()} months)"
    )

    print("[5.2-5.3] Computing per-month centrality (pagerank + louvain)")
    centrality = compute_monthly_centrality(od, top40)
    verify_pagerank_hubs(centrality)

    print("[5.4] Computing upstream/downstream delay exposure")
    l1c = pd.read_parquet(DATA_INTERIM / "l1_clean.parquet")
    exposure = compute_exposure(od, l1c, top40, dates)

    print("[5.5] Joining centrality + exposure onto calendar")
    calendar = calendar.copy()
    calendar["year_month"] = calendar["date"].dt.strftime("%Y-%m")

    l3 = calendar.merge(centrality, on=["airport", "year_month"], how="left")
    missing_cent = l3[
        [
            "weighted_in_degree",
            "weighted_out_degree",
            "pagerank",
            "louvain_community_size",
        ]
    ].isna().any(axis=1)
    if missing_cent.any():
        bad = (
            l3[missing_cent][["airport", "year_month"]]
            .drop_duplicates()
            .sort_values(["airport", "year_month"])
        )
        raise ValueError(
            f"Centrality merge left NaN on {len(bad)} (airport, year_month) "
            f"pairs: {bad.head(20).to_dict(orient='records')}"
        )

    l3 = l3.merge(exposure, on=["airport", "date"], how="left")
    missing_exp = l3[
        ["upstream_delay_exposure", "downstream_delay_exposure"]
    ].isna().any(axis=1)
    if missing_exp.any():
        bad = l3[missing_exp][["airport", "date"]]
        raise ValueError(
            f"Exposure merge left NaN on {len(bad)} rows: "
            f"{bad.head(5).to_dict(orient='records')}"
        )

    l3 = l3.drop(columns=["year_month"])
    l3 = l3[
        [
            "airport",
            "date",
            "weighted_in_degree",
            "weighted_out_degree",
            "pagerank",
            "louvain_community_size",
            "upstream_delay_exposure",
            "downstream_delay_exposure",
        ]
    ].sort_values(["airport", "date"]).reset_index(drop=True)

    if len(l3) != EXPECTED_ROWS:
        raise ValueError(f"L3 row count {len(l3)} != {EXPECTED_ROWS}")
    if l3[["airport", "date"]].duplicated().any():
        raise ValueError("L3 has duplicate (airport, date) rows")
    if l3.isna().any().any():
        raise ValueError(f"L3 has NaN: {l3.isna().sum().to_dict()}")

    verify_upstream_handcheck(od, l1c, top40, l3)
    verify_french_strike(l3)

    out_path = DATA_PROCESSED / "l3_features.parquet"
    l3.to_parquet(out_path, index=False)
    print(f"\nWrote {out_path}")
    print(f"  rows: {len(l3):,}")
    print(f"  cols: {list(l3.columns)}")


if __name__ == "__main__":
    main()
