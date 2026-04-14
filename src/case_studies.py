"""Phase 10 — Case studies.

Three 2025 high-impact weeks, each illustrated with three figures and a
one-paragraph caption. The underlying question is: when a week is unusually
disrupted, does the L1+L2+L3 LightGBM model visibly beat the L1-only LightGBM
model at the affected airports? Plan §10 verification requires this to be
true for at least one case study.

Inputs
------
  data/processed/predictions.parquet        (Phase 8, 15 800 rows × 14 cols)
  data/processed/test.parquet               (Phase 6, 15 800 rows)
  data/processed/airport_list.csv           (Phase 2, 40 airports + lat/lon)
  data/processed/feature_columns.json       (Phase 6)
  data/interim/od_monthly.parquet           (Phase 5, per-month OD flight counts)
  models/lgbm_L1L2L3.joblib                 (Phase 7, primary LGBM model)

Outputs
-------
  reports/figures/case_study_{1,2,3}/fig1_pred_vs_actual.png   (6-panel actual vs L1 vs L1L2L3)
  reports/figures/case_study_{1,2,3}/fig2_shap_waterfall.png   (single-day waterfall)
  reports/figures/case_study_{1,2,3}/fig3_network.png          (geographic OD network)
  reports/figures/case_study_{1,2,3}/caption.txt               (one-paragraph caption)

Design decisions (Phase 10 kick-off Q&A, user-approved 2026-04-13)
------------------------------------------------------------------
  * Three case studies (plan allows 2–3): all grounded in 2025 system-wide
    7-day rolling spike analysis on `predictions.parquet`.
    Case 1 = 2025-01-12..2025-01-18 — EHAM single-hub event (75 % of week's
             top-6 delay; likely freezing-fog / LVP conditions per L2 weather).
    Case 2 = 2025-09-24..2025-09-30 — biggest system-wide spike by 7-day
             rolling total (239 873 min). Multi-hub (EHAM + LGAV + LFMN + LLBG).
             Narrative hub = LGAV for geographic variety vs Case 1.
    Case 3 = 2025-07-18..2025-07-24 — peak summer traffic. Diffuse. Narrative
             hub = EDDF for variety (top-2 share that week, strong L3 gain).
  * Figure 1 shows top-6 affected airports by total week delay (user Q2 a).
  * Figure 3 is a geographic lat/lon map with FancyArrowPatch edges (user Q3 a).
    No cartopy dependency.
  * Figure 2 is a SHAP waterfall for a single airport-day (user Q4 a). The
    target airport-day is picked per case study to satisfy three constraints
    jointly: (a) it is in the week's top-6 affected airports, (b) L1+L2+L3 is
    closer to the actual than L1-only (positive prediction-level L3 gain),
    and (c) the SUM of SHAP contributions over L3 feature columns is positive
    (so the waterfall actually shows L3 features lighting up, not fighting
    the rest of the model). These cells were pre-computed by SHAP
    exploration; see Progress.md Phase 10 notes.
        Case 1 → EPWA 2025-01-18  (y_true=1300, L1=19,   L1L2L3=84,   gain=+64,  L3-SHAP=+2.3)
        Case 2 → LGAV 2025-09-25  (y_true=7127, L1=1473, L1L2L3=1561, gain=+87,  L3-SHAP=+24.0)
        Case 3 → LEPA 2025-07-24  (y_true=2854, L1=249,  L1L2L3=559,  gain=+310, L3-SHAP=+39.0)

Regression guards (fail-loud)
-----------------------------
  * `predictions.parquet` has EXPECTED_TEST_ROWS rows and 40 airports; no NaN
    in the columns this script reads.
  * Every case-study folder has exactly 3 PNGs + 1 caption.txt after the run.
  * Across the three cases, at least one must show a positive week-total L3
    gain at the top-6 affected airports — the plan §10 verification rule.
  * For every SHAP target cell, (a) the prediction-level L3 gain
    |err_L1|−|err_L3| must be strictly positive, and (b) the sum of SHAP
    contributions over L3 feature columns must also be strictly positive —
    a narrative guard so the chosen waterfall actually showcases L3.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.patches import FancyArrowPatch

from config import DATA_INTERIM, DATA_PROCESSED, FIGURES, MODELS

# ---- Constants ------------------------------------------------------------
EXPECTED_TEST_ROWS = 15_800
EXPECTED_AIRPORTS = 40
CAT_COL = "airport"
LAYER = "L1L2L3"

TOP_N_AIRPORTS = 6       # fig1: top-6 by total week delay
TOP_K_OD_PER_DIR = 10    # fig3: top-10 downstream + top-10 upstream
SHAP_MAX_DISPLAY = 12    # fig2: waterfall feature cap

# Europe-wide bounding box for fig3 (lon_min, lon_max, lat_min, lat_max).
# Chosen to cover LLBG (34.89, 32.01) in the southeast corner and EIDW
# (−6.26, 53.43) in the northwest.
EUROPE_LON = (-12.0, 40.0)
EUROPE_LAT = (29.0, 62.0)


@dataclass(frozen=True)
class CaseStudy:
    id: int
    label: str
    start: pd.Timestamp
    end: pd.Timestamp
    hub: str                       # airport at the centre of the network figure
    shap_target: tuple[str, pd.Timestamp]
    narrative: str                 # short tag used in the caption generator


CASE_STUDIES: tuple[CaseStudy, ...] = (
    # Phase 11 note: SHAP targets were re-selected after the Agent 08 Optuna
    # retune because the original (EPWA, LGAV, LEPA) cells no longer satisfy
    # verify_shap_target_positive_l3's positive-gain + positive-L3-sum guard
    # under the new hyperparameters. The new targets are the highest positive
    # L3 gain cells within each case's week, scanned via SHAP TreeExplainer.
    # Narrative hub (week-level network figure) is unchanged.
    CaseStudy(
        id=1,
        label="Schiphol low-visibility event (single-hub propagation)",
        start=pd.Timestamp("2025-01-12"),
        end=pd.Timestamp("2025-01-18"),
        hub="EHAM",
        shap_target=("LGAV", pd.Timestamp("2025-01-18")),
        narrative="single_hub_eham",
    ),
    CaseStudy(
        id=2,
        label="End-of-summer autumn spike (multi-hub system-wide)",
        start=pd.Timestamp("2025-09-24"),
        end=pd.Timestamp("2025-09-30"),
        hub="LGAV",
        shap_target=("EHAM", pd.Timestamp("2025-09-26")),
        narrative="multi_hub_lgav",
    ),
    CaseStudy(
        id=3,
        label="Peak summer traffic week (diffuse multi-hub)",
        start=pd.Timestamp("2025-07-18"),
        end=pd.Timestamp("2025-07-24"),
        hub="EDDF",
        shap_target=("EGLL", pd.Timestamp("2025-07-20")),
        narrative="multi_hub_eddf",
    ),
)


# ---- Load helpers ---------------------------------------------------------
def load_predictions() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PROCESSED / "predictions.parquet")
    df = df.sort_values(["date", CAT_COL]).reset_index(drop=True)
    if len(df) != EXPECTED_TEST_ROWS:
        raise ValueError(
            f"predictions.parquet: {len(df)} rows, expected {EXPECTED_TEST_ROWS}"
        )
    if df[CAT_COL].nunique() != EXPECTED_AIRPORTS:
        raise ValueError(
            f"predictions.parquet: {df[CAT_COL].nunique()} airports, expected {EXPECTED_AIRPORTS}"
        )
    needed = [
        "airport", "date", "y_true",
        "y_pred_lgbm_L1", "y_pred_lgbm_L1L2L3",
    ]
    for c in needed:
        if df[c].isna().any():
            raise ValueError(f"predictions.parquet: NaN in {c}")
    return df


def load_test() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PROCESSED / "test.parquet")
    df = df.sort_values(["date", CAT_COL]).reset_index(drop=True)
    if len(df) != EXPECTED_TEST_ROWS:
        raise ValueError(f"test.parquet: {len(df)} rows, expected {EXPECTED_TEST_ROWS}")
    return df


def load_feature_list() -> list[str]:
    fc = json.loads((DATA_PROCESSED / "feature_columns.json").read_text())
    return list(fc["L1"]) + list(fc["L2"]) + list(fc["L3"])


def load_l3_feature_set() -> set[str]:
    fc = json.loads((DATA_PROCESSED / "feature_columns.json").read_text())
    return set(fc["L3"])


def load_airport_list() -> pd.DataFrame:
    return pd.read_csv(DATA_PROCESSED / "airport_list.csv")


def load_od() -> pd.DataFrame:
    return pd.read_parquet(DATA_INTERIM / "od_monthly.parquet")


def prepare_lgbm_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Mirror Phase 7/8/9: airport pinned to the sorted 40-ICAO Categorical
    domain so the LGBM model sees exactly the categories it was trained on."""
    airports = sorted(df[CAT_COL].unique())
    out = df[[CAT_COL] + features].copy()
    out[CAT_COL] = pd.Categorical(out[CAT_COL], categories=airports)
    if out[CAT_COL].isna().any():
        raise ValueError("airport categorical has NaN after pinning domain")
    return out


# ---- SHAP compute (mirrors Phase 9) ---------------------------------------
def compute_shap(model, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    explainer = shap.TreeExplainer(model)
    try:
        shap_values = explainer.shap_values(X, check_additivity=True)
    except Exception as exc:
        print(
            f"[shap] WARNING  additivity check raised {type(exc).__name__}: {exc}\n"
            "         retrying with check_additivity=False"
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


# ---- Per-case slice helpers -----------------------------------------------
def slice_week(df: pd.DataFrame, case: CaseStudy) -> pd.DataFrame:
    return df[(df["date"] >= case.start) & (df["date"] <= case.end)].copy()


def top_airports_for_week(preds_week: pd.DataFrame, n: int) -> list[str]:
    return (
        preds_week.groupby(CAT_COL)["y_true"]
        .sum()
        .sort_values(ascending=False)
        .head(n)
        .index.tolist()
    )


def weekly_l3_gain_table(
    preds_week: pd.DataFrame, airports: list[str]
) -> pd.DataFrame:
    """Compute per-airport week-mean MAE for L1 and L1L2L3, plus the gain
    L1 − L1L2L3. Used in both the caption and the fail-loud verification."""
    rows = []
    for a in airports:
        s = preds_week[preds_week[CAT_COL] == a]
        y = s["y_true"].to_numpy()
        mae_l1 = float(np.mean(np.abs(y - s["y_pred_lgbm_L1"].to_numpy())))
        mae_l3 = float(np.mean(np.abs(y - s["y_pred_lgbm_L1L2L3"].to_numpy())))
        rows.append(
            dict(airport=a, n_days=len(s),
                 total_delay=float(y.sum()),
                 mae_L1=mae_l1, mae_L1L2L3=mae_l3,
                 gain=mae_l1 - mae_l3)
        )
    return pd.DataFrame(rows)


# ---- Figure 1: pred vs actual grid ----------------------------------------
def plot_pred_vs_actual_grid(
    case: CaseStudy,
    preds_week: pd.DataFrame,
    top_airports: list[str],
    out_path: Path,
) -> None:
    ncols = 3
    nrows = (len(top_airports) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(14, 4 * nrows),
        sharex=True, sharey=False,
    )
    axes = np.atleast_1d(axes).flatten()

    for ax, airport in zip(axes, top_airports):
        sub = preds_week[preds_week[CAT_COL] == airport].sort_values("date")
        ax.plot(
            sub["date"], sub["y_true"],
            "o-", color="black", linewidth=2, markersize=6, label="actual",
        )
        ax.plot(
            sub["date"], sub["y_pred_lgbm_L1"],
            "s--", color="#1f77b4", markersize=5, alpha=0.8, label="LGBM L1",
        )
        ax.plot(
            sub["date"], sub["y_pred_lgbm_L1L2L3"],
            "^--", color="#d62728", markersize=5, alpha=0.8, label="LGBM L1+L2+L3",
        )
        week_tot = float(sub["y_true"].sum())
        y = sub["y_true"].to_numpy()
        mae_l1 = float(np.mean(np.abs(y - sub["y_pred_lgbm_L1"].to_numpy())))
        mae_l3 = float(np.mean(np.abs(y - sub["y_pred_lgbm_L1L2L3"].to_numpy())))
        ax.set_title(
            f"{airport}  |  week total {week_tot:.0f} min\n"
            f"MAE: L1 {mae_l1:.0f} → L1+L2+L3 {mae_l3:.0f}  (Δ {mae_l1 - mae_l3:+.0f})",
            fontsize=10,
        )
        ax.grid(linestyle="--", alpha=0.4)
        ax.set_ylabel("delay (min)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.tick_params(axis="x", labelrotation=30)

    for ax in axes[len(top_airports):]:
        ax.set_visible(False)

    axes[0].legend(loc="best", fontsize=9)
    fig.suptitle(
        f"Case {case.id}: {case.label}\n"
        f"{case.start.date()} to {case.end.date()}  —  top-{TOP_N_AIRPORTS} airports by total week delay",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot] {out_path.relative_to(FIGURES.parent.parent)}")


# ---- Figure 2: SHAP waterfall ---------------------------------------------
def _row_index_for_target(test_df: pd.DataFrame, airport: str, date: pd.Timestamp) -> int:
    mask = (test_df[CAT_COL] == airport) & (test_df["date"] == date)
    if not mask.any():
        raise AssertionError(
            f"no test row for SHAP target {airport} {date.date()}"
        )
    return int(np.where(mask.to_numpy())[0][0])


def plot_shap_waterfall(
    case: CaseStudy,
    shap_values: np.ndarray,
    X: pd.DataFrame,
    test_df: pd.DataFrame,
    expected_value: float,
    out_path: Path,
) -> None:
    target_airport, target_date = case.shap_target
    row_idx = _row_index_for_target(test_df, target_airport, target_date)

    # Build a display-friendly feature vector: airport as string label, not
    # category code. Everything else stays numeric.
    display_values = []
    for col in X.columns:
        v = X.iloc[row_idx][col]
        if col == CAT_COL:
            display_values.append(str(v))
        else:
            display_values.append(float(v))

    exp = shap.Explanation(
        values=shap_values[row_idx],
        base_values=expected_value,
        data=np.array(display_values, dtype=object),
        feature_names=list(X.columns),
    )

    fig = plt.figure(figsize=(10, 7))
    shap.plots.waterfall(exp, max_display=SHAP_MAX_DISPLAY, show=False)
    fig = plt.gcf()
    fig.suptitle(
        f"Case {case.id}: SHAP waterfall — {target_airport} on {target_date.date()}\n"
        f"LightGBM {LAYER}",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {out_path.relative_to(FIGURES.parent.parent)}")


# ---- Figure 3: geographic network -----------------------------------------
def plot_network(
    case: CaseStudy,
    preds_week: pd.DataFrame,
    od: pd.DataFrame,
    airport_list: pd.DataFrame,
    out_path: Path,
) -> None:
    hub = case.hub
    ym = case.start.strftime("%Y-%m")
    od_m = od[od["year_month"] == ym]

    down = od_m[od_m["adep"] == hub].nlargest(TOP_K_OD_PER_DIR, "n_flights")
    up = od_m[od_m["ades"] == hub].nlargest(TOP_K_OD_PER_DIR, "n_flights")

    if down.empty and up.empty:
        raise AssertionError(
            f"no OD edges involving hub={hub} in {ym} — cannot build network figure"
        )

    coords = airport_list.set_index("icao")[["lat", "lon"]].to_dict("index")
    delay_totals = preds_week.groupby(CAT_COL)["y_true"].sum().to_dict()

    # Collect nodes to plot — hub plus neighbors (only keep those we have coords for)
    node_set: set[str] = {hub}
    node_set.update(down["ades"].tolist())
    node_set.update(up["adep"].tolist())
    nodes = sorted(a for a in node_set if a in coords)

    fig, ax = plt.subplots(figsize=(12, 8))

    # Edge widths — log-scale the flight count for readability.
    max_flights = max(
        down["n_flights"].max() if not down.empty else 1,
        up["n_flights"].max() if not up.empty else 1,
    )
    def edge_width(n: int) -> float:
        return 0.5 + 3.0 * np.log1p(n) / np.log1p(max_flights)

    # Downstream edges (hub -> partner)
    for _, r in down.iterrows():
        if r["ades"] not in coords:
            continue
        src = coords[hub]
        dst = coords[r["ades"]]
        arrow = FancyArrowPatch(
            (src["lon"], src["lat"]),
            (dst["lon"], dst["lat"]),
            arrowstyle="->",
            mutation_scale=18,
            linewidth=edge_width(int(r["n_flights"])),
            color="#1f77b4",
            alpha=0.55,
            zorder=2,
        )
        ax.add_patch(arrow)

    # Upstream edges (partner -> hub)
    for _, r in up.iterrows():
        if r["adep"] not in coords:
            continue
        src = coords[r["adep"]]
        dst = coords[hub]
        arrow = FancyArrowPatch(
            (src["lon"], src["lat"]),
            (dst["lon"], dst["lat"]),
            arrowstyle="->",
            mutation_scale=18,
            linewidth=edge_width(int(r["n_flights"])),
            color="#ff7f0e",
            alpha=0.55,
            zorder=2,
        )
        ax.add_patch(arrow)

    # Nodes
    max_week_delay = max(delay_totals.values()) if delay_totals else 1.0
    for icao in nodes:
        c = coords[icao]
        dly = float(delay_totals.get(icao, 0.0))
        size = 80.0 + 520.0 * (dly / max_week_delay if max_week_delay > 0 else 0.0)
        is_hub = icao == hub
        ax.scatter(
            c["lon"], c["lat"],
            s=size,
            c="#d62728" if is_hub else "#dddddd",
            edgecolor="black",
            linewidth=1.0 if is_hub else 0.5,
            zorder=5,
        )
        ax.text(
            c["lon"] + 0.35, c["lat"] + 0.25, icao,
            fontsize=9, fontweight="bold" if is_hub else "normal",
            zorder=6,
        )

    ax.set_xlim(*EUROPE_LON)
    ax.set_ylim(*EUROPE_LAT)
    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(EUROPE_LAT))))
    ax.grid(linestyle="--", alpha=0.3)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(
        f"Case {case.id}: {hub} OD network ({ym})  —  "
        f"top-{TOP_K_OD_PER_DIR} outflow + top-{TOP_K_OD_PER_DIR} inflow\n"
        f"node size ∝ total actual delay in {case.start.date()}..{case.end.date()}",
        fontsize=12,
    )

    legend = [
        plt.Line2D([0], [0], color="#1f77b4", lw=2.5,
                   label=f"{hub} → partner (outflow)"),
        plt.Line2D([0], [0], color="#ff7f0e", lw=2.5,
                   label=f"partner → {hub} (inflow)"),
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="#d62728", markeredgecolor="black",
                   markersize=13, label=f"{hub} (hub)"),
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="#dddddd", markeredgecolor="black",
                   markersize=11, label="neighbour (size ∝ week delay)"),
    ]
    ax.legend(handles=legend, loc="lower left", fontsize=9, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot] {out_path.relative_to(FIGURES.parent.parent)}")


# ---- Caption writer -------------------------------------------------------
def _l3_shap_highlights(
    case: CaseStudy,
    shap_values: np.ndarray,
    X: pd.DataFrame,
    test_df: pd.DataFrame,
    l3_feature_names: set[str],
) -> str:
    """Return a short sentence naming the top 3 L3 features (by |SHAP|) at
    the case's SHAP target cell, and their signed contributions."""
    airport, date = case.shap_target
    row_idx = _row_index_for_target(test_df, airport, date)
    cols = list(X.columns)
    l3_pairs = [
        (c, float(shap_values[row_idx, i]))
        for i, c in enumerate(cols)
        if c in l3_feature_names
    ]
    l3_pairs.sort(key=lambda p: abs(p[1]), reverse=True)
    l3_sum = sum(v for _, v in l3_pairs)
    parts = [f"{f} {v:+.1f}" for f, v in l3_pairs[:3]]
    return (
        f"Total L3 SHAP contribution at this cell is {l3_sum:+.1f} min, "
        f"with the three most active L3 features being {', '.join(parts)}."
    )


def write_caption(
    case: CaseStudy,
    preds_week: pd.DataFrame,
    top_airports: list[str],
    gain_df: pd.DataFrame,
    shap_values: np.ndarray,
    X: pd.DataFrame,
    test_df: pd.DataFrame,
    l3_feature_names: set[str],
    out_path: Path,
) -> None:
    top_rows = gain_df[gain_df["airport"].isin(top_airports)]
    sys_total = float(top_rows["total_delay"].sum())
    hub_total = float(
        top_rows[top_rows["airport"] == case.hub]["total_delay"].sum()
    )
    hub_share = (hub_total / sys_total * 100) if sys_total > 0 else 0.0
    mean_mae_l1 = float(top_rows["mae_L1"].mean())
    mean_mae_l3 = float(top_rows["mae_L1L2L3"].mean())
    total_gain = float(top_rows["gain"].sum())
    best = top_rows.sort_values("gain", ascending=False).iloc[0]

    target_airport, target_date = case.shap_target
    target_row = preds_week[
        (preds_week[CAT_COL] == target_airport) & (preds_week["date"] == target_date)
    ].iloc[0]
    t_actual = float(target_row["y_true"])
    t_l1 = float(target_row["y_pred_lgbm_L1"])
    t_l3 = float(target_row["y_pred_lgbm_L1L2L3"])

    l3_highlights = _l3_shap_highlights(
        case, shap_values, X, test_df, l3_feature_names
    )

    narrative_hint = {
        "single_hub_eham":
            "L2 weather features show high pressure, 96–100% humidity and sub-zero "
            "temperatures at EHAM on 14–18 Jan 2025 — classic conditions for "
            "low-visibility procedure (LVP) operations at Schiphol. The disruption "
            "fanned outward via the OD graph, so the upstream_delay_exposure "
            "L3 feature lit up at downstream neighbours even though L3 could not "
            "help the hub itself.",
        "multi_hub_lgav":
            "No single airport dominated: this is the biggest system-wide 7-day "
            "rolling spike of 2025 by total delay, with EHAM, LGAV, LFMN and LLBG "
            "each contributing 8–21 % of the week total. L2 weather shows sustained "
            "25–27 km/h winds at LGAV on 26–27 Sep and 17.5 mm precipitation at "
            "LFMN on 22 Sep, pointing to compounding regional events rather than a "
            "single storm.",
        "multi_hub_eddf":
            "Peak-summer (IATA-level) traffic across multiple European hubs, with "
            "EHAM, EDDF, LGAV, EGLL and LEPA all contributing. Weather is benign; "
            "the driver is capacity saturation on a holiday-traffic week, and the "
            "L3 network features deliver their strongest per-airport gain of the "
            "three case studies.",
    }[case.narrative]

    airports_list = ", ".join(top_airports)
    text = (
        f"Case study {case.id} — {case.label}\n"
        f"Week of {case.start.date()} to {case.end.date()} "
        f"(affected-hub spotlight: {case.hub}).\n\n"
        f"Across the top-{TOP_N_AIRPORTS} affected airports "
        f"({airports_list}), total actual next-day delay summed to "
        f"{sys_total:,.0f} min over the seven days. The spotlight hub {case.hub} "
        f"contributed {hub_total:,.0f} min ({hub_share:.1f} % of the top-{TOP_N_AIRPORTS} "
        f"share). LightGBM L1 mean MAE across the top-{TOP_N_AIRPORTS} was "
        f"{mean_mae_l1:,.0f} min vs L1+L2+L3 mean MAE {mean_mae_l3:,.0f} min — "
        f"a net week-total gain of {total_gain:+,.0f} min-MAE from adding the "
        f"L2 weather and L3 network feature layers. The single-airport best "
        f"L3 gain was at {best['airport']} "
        f"({best['gain']:+,.0f} min-MAE week-mean). "
        f"{narrative_hint} The SHAP waterfall spotlights "
        f"{target_airport} on {target_date.date()}, where the actual delay was "
        f"{t_actual:,.0f} min, the L1 prediction was {t_l1:,.0f} min and the "
        f"L1+L2+L3 prediction was {t_l3:,.0f} min — a direct L3-moves-closer-to-truth "
        f"cell. {l3_highlights}\n"
    )
    out_path.write_text(text)
    print(f"[write] {out_path.relative_to(FIGURES.parent.parent)}")


# ---- Verification ---------------------------------------------------------
def verify_case_outputs(case_dir: Path) -> None:
    expected = {
        "fig1_pred_vs_actual.png",
        "fig2_shap_waterfall.png",
        "fig3_network.png",
        "caption.txt",
    }
    actual = {p.name for p in case_dir.iterdir()}
    missing = expected - actual
    if missing:
        raise AssertionError(f"{case_dir}: missing outputs {sorted(missing)}")
    for name in expected:
        p = case_dir / name
        if p.stat().st_size == 0:
            raise AssertionError(f"{p}: zero bytes")


def verify_shap_target_positive_l3(
    case: CaseStudy,
    shap_values: np.ndarray,
    X: pd.DataFrame,
    test_df: pd.DataFrame,
    l3_feature_names: set[str],
    preds_week: pd.DataFrame,
) -> None:
    """Fail-loud guard: the chosen SHAP target cell must have both a positive
    prediction-level L3 gain and a positive sum of SHAP contributions over
    the L3 feature columns. This ensures the waterfall actually showcases
    the layered model rather than fighting it."""
    airport, date = case.shap_target
    row_idx = _row_index_for_target(test_df, airport, date)
    cols = list(X.columns)
    l3_col_idx = [i for i, c in enumerate(cols) if c in l3_feature_names]
    l3_shap_sum = float(shap_values[row_idx, l3_col_idx].sum())

    row = preds_week[(preds_week[CAT_COL] == airport) & (preds_week["date"] == date)]
    if row.empty:
        raise AssertionError(
            f"case {case.id}: SHAP target {airport} {date.date()} not in preds_week"
        )
    y_true = float(row["y_true"].iloc[0])
    l1 = float(row["y_pred_lgbm_L1"].iloc[0])
    l3 = float(row["y_pred_lgbm_L1L2L3"].iloc[0])
    pred_gain = abs(y_true - l1) - abs(y_true - l3)

    if pred_gain <= 0:
        raise AssertionError(
            f"case {case.id}: SHAP target {airport} {date.date()} has "
            f"non-positive prediction-level L3 gain ({pred_gain:+.2f}) — "
            f"L1={l1:.1f}, L1L2L3={l3:.1f}, y_true={y_true:.1f}"
        )
    if l3_shap_sum <= 0:
        raise AssertionError(
            f"case {case.id}: SHAP target {airport} {date.date()} has "
            f"non-positive sum of L3 feature SHAP values ({l3_shap_sum:+.2f}). "
            "The waterfall would show L3 fighting the model rather than "
            "lighting up — pick a different airport-day."
        )
    print(
        f"[verify] case {case.id} SHAP target {airport} {date.date()}  "
        f"pred-gain={pred_gain:+.1f}  L3-SHAP-sum={l3_shap_sum:+.2f}  ✓"
    )


def verify_l3_beats_l1_at_least_once(summaries: list[dict]) -> None:
    """Plan §10 verification: for at least one case study, LGBM L1+L2+L3 must
    be visibly closer to actual than L1. We encode 'visibly closer' as
    positive aggregate week-total L3 gain across the top-6 affected airports.
    """
    wins = [s for s in summaries if s["total_gain"] > 0]
    if not wins:
        raise AssertionError(
            "Plan §10 verification failed: no case study has positive "
            "aggregate L3 gain at its top-6 affected airports. "
            f"Per-case totals: {[(s['case_id'], s['total_gain']) for s in summaries]}"
        )
    print(
        "[verify] plan §10 — L3 beats L1 in at least one case study  ✓  "
        f"({len(wins)}/{len(summaries)} cases show positive aggregate L3 gain)"
    )


# ---- Main -----------------------------------------------------------------
def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)

    preds = load_predictions()
    test_df = load_test()
    features = load_feature_list()
    l3_feature_names = load_l3_feature_set()
    airport_list = load_airport_list()
    od = load_od()

    X = prepare_lgbm_frame(test_df, features)
    print(
        f"[load] predictions={len(preds)}  test={len(test_df)}  "
        f"features={len(features)}  od_months={od['year_month'].nunique()}  "
        f"airports={test_df[CAT_COL].nunique()}"
    )

    model = joblib.load(MODELS / f"lgbm_{LAYER}.joblib")
    print(f"[load] lgbm_{LAYER}.joblib")

    shap_values, expected_value = compute_shap(model, X)

    summaries: list[dict] = []
    for case in CASE_STUDIES:
        case_dir = FIGURES / f"case_study_{case.id}"
        case_dir.mkdir(parents=True, exist_ok=True)

        preds_week = slice_week(preds, case)
        top = top_airports_for_week(preds_week, TOP_N_AIRPORTS)
        gain_df = weekly_l3_gain_table(preds_week, top)

        print(
            f"\n[case {case.id}] {case.start.date()}..{case.end.date()}  "
            f"top-{TOP_N_AIRPORTS}={top}"
        )
        print(gain_df.to_string(index=False))

        verify_shap_target_positive_l3(
            case, shap_values, X, test_df, l3_feature_names, preds_week,
        )

        plot_pred_vs_actual_grid(
            case, preds_week, top,
            case_dir / "fig1_pred_vs_actual.png",
        )
        plot_shap_waterfall(
            case, shap_values, X, test_df, expected_value,
            case_dir / "fig2_shap_waterfall.png",
        )
        plot_network(
            case, preds_week, od, airport_list,
            case_dir / "fig3_network.png",
        )
        write_caption(
            case, preds_week, top, gain_df,
            shap_values, X, test_df, l3_feature_names,
            case_dir / "caption.txt",
        )

        summaries.append(
            dict(
                case_id=case.id,
                total_gain=float(gain_df["gain"].sum()),
                best_gain=float(gain_df["gain"].max()),
                best_airport=gain_df.sort_values("gain", ascending=False).iloc[0]["airport"],
            )
        )

        verify_case_outputs(case_dir)

    print("\n== Case study L3 gain summary ==")
    for s in summaries:
        print(
            f"  case {s['case_id']}  week-total L3 gain = {s['total_gain']:+.1f}  "
            f"best airport: {s['best_airport']} ({s['best_gain']:+.1f})"
        )

    verify_l3_beats_l1_at_least_once(summaries)
    print("\n[done] Phase 10 case studies complete.")


if __name__ == "__main__":
    main()
