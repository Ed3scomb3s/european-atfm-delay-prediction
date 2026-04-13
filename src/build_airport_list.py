"""Phase 2 — select the top N_AIRPORTS European airports and build the master calendar grid.

Reads the 2022-2024 yearly Airport Traffic CSVs, ranks airports by
`FLT_ARR_1 + FLT_DEP_1` summed across the training window, takes the top
N_AIRPORTS, joins OurAirports on ICAO to attach IATA/name/country/lat/lon,
and writes two artefacts:

    * data/processed/airport_list.csv   (N_AIRPORTS rows, ranked by movements)
    * data/interim/calendar.parquet     (N_AIRPORTS x days-in-window rows)

Fail-loud guards:
    * OurAirports join must not produce duplicate ICAO matches.
    * Every selected airport must have non-null lat/lon.
    * Top-10 ICAO order must match the Phase-1-verified sanity list — if it
      ever drifts, something upstream has changed and downstream assumptions
      need re-checking before continuing.
"""
from __future__ import annotations

import sys

import pandas as pd

from src.config import (
    DATA_INTERIM,
    DATA_PROCESSED,
    DATA_RAW,
    N_AIRPORTS,
    TEST_END,
    TRAIN_END,
    TRAIN_START,
)

EUROCONTROL_DIR = DATA_RAW / "eurocontrol"
OURAIRPORTS_CSV = DATA_RAW / "ourairports" / "airports.csv"

# Verified in Phase 1 against the (now-deleted) XLSX bulk files. Regression guard.
EXPECTED_TOP10 = [
    "LTFM", "EHAM", "LFPG", "EGLL", "EDDF",
    "LEMD", "LEBL", "EDDM", "LIRF", "EGKK",
]


def load_traffic_years() -> pd.DataFrame:
    """Concatenate the 2022-2024 yearly Airport Traffic CSVs."""
    frames = []
    for year in range(TRAIN_START.year, TRAIN_END.year + 1):
        path = EUROCONTROL_DIR / f"airport_traffic_{year}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frames.append(pd.read_csv(path))
    df = pd.concat(frames, ignore_index=True)
    # ISO-8601 Zulu timestamps — strip tz so later comparisons against naive Timestamps work.
    df["FLT_DATE"] = (
        pd.to_datetime(df["FLT_DATE"], utc=True)
        .dt.tz_localize(None)
        .astype("datetime64[ns]")
    )
    return df


def rank_top_airports(traffic: pd.DataFrame) -> pd.DataFrame:
    """Sum movements per ICAO within the training window and take the top N_AIRPORTS."""
    mask = (
        (traffic["FLT_DATE"] >= pd.Timestamp(TRAIN_START))
        & (traffic["FLT_DATE"] <= pd.Timestamp(TRAIN_END))
    )
    window = traffic.loc[mask].copy()
    window["movements"] = window["FLT_ARR_1"].fillna(0) + window["FLT_DEP_1"].fillna(0)
    ranked = (
        window.groupby("APT_ICAO", as_index=False)["movements"]
        .sum()
        .rename(columns={"APT_ICAO": "icao", "movements": "total_movements_22_24"})
        .sort_values(
            ["total_movements_22_24", "icao"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )
    return ranked.head(N_AIRPORTS).copy()


def attach_metadata(top: pd.DataFrame) -> pd.DataFrame:
    """Join OurAirports to attach iata/name/country/lat/lon. Fail loud on misses or dupes."""
    oa = pd.read_csv(OURAIRPORTS_CSV, low_memory=False)
    subset = oa.loc[
        oa["ident"].isin(top["icao"]),
        ["ident", "iata_code", "name", "iso_country", "latitude_deg", "longitude_deg"],
    ].copy()

    dupe_icaos = subset.loc[subset["ident"].duplicated(keep=False), "ident"].unique().tolist()
    if dupe_icaos:
        raise ValueError(
            f"OurAirports has duplicate ident matches for ICAOs: {sorted(dupe_icaos)}"
        )

    merged = top.merge(
        subset.rename(
            columns={
                "ident": "icao",
                "iata_code": "iata",
                "iso_country": "country",
                "latitude_deg": "lat",
                "longitude_deg": "lon",
            }
        ),
        on="icao",
        how="left",
    )

    missing_geo = merged.loc[
        merged["lat"].isna() | merged["lon"].isna(), "icao"
    ].tolist()
    if missing_geo:
        raise ValueError(
            f"OurAirports join produced NaN lat/lon for ICAOs: {sorted(missing_geo)}"
        )

    return merged[["icao", "iata", "name", "country", "lat", "lon", "total_movements_22_24"]]


def build_calendar(icaos: list[str]) -> pd.DataFrame:
    """Vectorised (airport, date) grid for TRAIN_START..TEST_END, sorted by (airport, date)."""
    dates = pd.date_range(TRAIN_START, TEST_END, freq="D").astype("datetime64[ns]")
    idx = pd.MultiIndex.from_product(
        [sorted(icaos), dates],
        names=["airport", "date"],
    )
    return idx.to_frame(index=False)


def main() -> int:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    DATA_INTERIM.mkdir(parents=True, exist_ok=True)

    print("[load] airport traffic 2022-2024")
    traffic = load_traffic_years()
    print(f"       {len(traffic):,} rows, {traffic['APT_ICAO'].nunique()} airports")

    print(f"[rank] top {N_AIRPORTS} by 2022-2024 movements")
    top = rank_top_airports(traffic)
    if len(top) != N_AIRPORTS:
        raise ValueError(f"expected {N_AIRPORTS} ranked rows, got {len(top)}")

    actual_top10 = top["icao"].head(10).tolist()
    if actual_top10 != EXPECTED_TOP10:
        raise AssertionError(
            f"top-10 regression: expected {EXPECTED_TOP10}, got {actual_top10}"
        )
    print("       top-10 matches Phase-1 sanity list")

    print("[join] OurAirports metadata")
    airport_list = attach_metadata(top)
    print(f"       {len(airport_list)} rows, all lat/lon populated")

    out_csv = DATA_PROCESSED / "airport_list.csv"
    airport_list.to_csv(out_csv, index=False)
    print(f"[write] {out_csv.relative_to(DATA_RAW.parent.parent)}")

    print("[build] master calendar grid")
    calendar = build_calendar(airport_list["icao"].tolist())

    n_days = (TEST_END - TRAIN_START).days + 1
    expected_rows = N_AIRPORTS * n_days
    if len(calendar) != expected_rows:
        raise ValueError(
            f"calendar row count: expected {expected_rows}, got {len(calendar)}"
        )
    if list(calendar.columns) != ["airport", "date"]:
        raise ValueError(f"calendar columns: expected ['airport','date'], got {list(calendar.columns)}")
    if calendar["date"].dtype != "datetime64[ns]":
        raise ValueError(f"calendar date dtype: {calendar['date'].dtype}")
    if not isinstance(calendar["airport"].iloc[0], str):
        raise ValueError(f"calendar airport element type: {type(calendar['airport'].iloc[0])}")
    sorted_view = calendar.sort_values(["airport", "date"]).reset_index(drop=True)
    if not calendar.equals(sorted_view):
        raise ValueError("calendar is not sorted by (airport, date)")
    print(f"       {len(calendar):,} rows = {N_AIRPORTS} x {n_days}")

    out_pq = DATA_INTERIM / "calendar.parquet"
    calendar.to_parquet(out_pq, index=False)
    print(f"[write] {out_pq.relative_to(DATA_RAW.parent.parent)}")

    print("[done]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
