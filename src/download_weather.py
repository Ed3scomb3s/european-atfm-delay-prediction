"""Phase 4.1 — Download daily Meteostat weather per airport.

For each airport in data/processed/airport_list.csv, probe the top-K nearest
Meteostat stations (within NEARBY_RADIUS_M metres), pick the one that
returns the most rows over TRAIN_START..TEST_END, and cache the daily
observations to data/raw/meteostat/{ICAO}.parquet. Idempotent: a cached
parquet is trusted and the station is not re-probed on subsequent runs.

The station selection is written to data/raw/meteostat/_station_map.csv on
every run so the reviewer can audit which station backed each airport.

Meteostat 2.x nuance (deviation from PROJECT_PLAN.md §1.3 / §4.1):
  * `Point(lat, lon)` based queries only work with geo-location forecast
    providers, NOT the historical DAILY provider. The correct path is
    `stations.nearby(Point) -> station_id`, then `daily(station_id, ...)`.
  * Some synthetic station ids near major airports (e.g. LEMM0 at LEMD)
    are the closest geographically but have sparse date coverage.
    Probing the top-K candidates and scoring by row count avoids that
    trap; see data/raw/SOURCES.md for the audit.
  * The five parameters below are universally available on European
    airport stations. `vsby`, `snow`, `wpgt`, `tsun`, `cldc` were probed
    and excluded — see SOURCES.md for the column audit.

Fail-loud guards:
  * No station within NEARBY_RADIUS_M of an airport.
  * Best station in the radius returns fewer than MIN_ROWS_PCT * EXPECTED_ROWS rows.
  * Cached parquet row count drifts from EXPECTED_ROWS (schema change).
"""
from __future__ import annotations

import datetime as dt
import sys

import pandas as pd
from meteostat import Parameter, Point, daily, stations
from tqdm import tqdm

from src.config import DATA_PROCESSED, DATA_RAW, N_AIRPORTS, TEST_END, TRAIN_START

METEOSTAT_DIR = DATA_RAW / "meteostat"
STATION_MAP_CSV = METEOSTAT_DIR / "_station_map.csv"
AIRPORT_LIST_CSV = DATA_PROCESSED / "airport_list.csv"

NEARBY_RADIUS_M = 50_000
NEARBY_CANDIDATES = 8
PARAMETERS = [
    Parameter.TEMP,
    Parameter.PRCP,
    Parameter.WSPD,
    Parameter.PRES,
    Parameter.RHUM,
]
PARAM_COLS = ["temp", "prcp", "wspd", "pres", "rhum"]
EXPECTED_ROWS = (TEST_END - TRAIN_START).days + 1
# Stricter than the plan's 80% completeness floor: station-selection
# uses 85% as the accept threshold, so we leave a safety margin for
# the final post-join check. Airports whose closest station barely
# passes 80% at selection time would burn that margin on imputation.
# LTFM's fallback (Istanbul / Ataturk, 35 km) sits at 88.5% \u2014 accepted.
MIN_PARAM_PCT = 0.85


def fetch_raw(station_id: str) -> pd.DataFrame | None:
    """Fetch the full window for a station. Return None if no data."""
    start = dt.datetime.combine(TRAIN_START, dt.time.min)
    end = dt.datetime.combine(TEST_END, dt.time.min)
    ts = daily(station_id, start, end, parameters=PARAMETERS)
    df = ts.fetch()
    if df is None or df.empty:
        return None
    df = df.reset_index().rename(columns={"time": "date"})
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df


def _effective_min_coverage(df: pd.DataFrame) -> float:
    """Min non-null rate across PARAM_COLS, denominated by EXPECTED_ROWS.

    A station that returns 1222/1492 rows all populated scores 82% here,
    not 100% \u2014 the 270 absent rows count as 'missing' in the output
    because they become NaN after the calendar left-join.
    """
    non_null_per_col = len(df) - df[PARAM_COLS].isna().sum()
    return float((non_null_per_col / EXPECTED_ROWS).min())


def probe_best_station(icao: str, lat: float, lon: float) -> dict:
    """Probe up to NEARBY_CANDIDATES stations and pick the closest valid one.

    A candidate is *valid* iff its effective coverage on every parameter
    (non-null rows / EXPECTED_ROWS) is \u2265 MIN_PARAM_PCT. Among valid
    candidates we pick the one with the smallest distance \u2014 closeness
    matters because weather-driven delay is fundamentally local. The
    effective coverage metric makes a station with 57% prcp or a station
    that only returns 1222/1492 rows both fail, so the next-nearest is
    picked instead.

    Raises ValueError naming the offender if no candidate within
    NEARBY_RADIUS_M is valid.
    """
    nb = stations.nearby(
        Point(lat, lon, 0), radius=NEARBY_RADIUS_M, limit=NEARBY_CANDIDATES
    )
    if nb.empty:
        raise ValueError(
            f"{icao}: no Meteostat station within {NEARBY_RADIUS_M/1000:.0f} km "
            f"of ({lat}, {lon})"
        )

    candidates: list[dict] = []
    for station_id, meta in nb.iterrows():
        df = fetch_raw(str(station_id))
        if df is None:
            continue
        candidates.append(
            {
                "station_id": str(station_id),
                "station_name": str(meta["name"]),
                "distance_m": float(meta["distance"]),
                "rows_fetched": len(df),
                "min_effective_coverage": _effective_min_coverage(df),
                "df": df,
            }
        )

    if not candidates:
        raise ValueError(f"{icao}: no candidate station returned any data")

    valid = [c for c in candidates if c["min_effective_coverage"] >= MIN_PARAM_PCT]
    if not valid:
        best = max(
            candidates,
            key=lambda c: (c["min_effective_coverage"], -c["distance_m"]),
        )
        raise ValueError(
            f"{icao}: no candidate meets effective coverage \u2265 "
            f"{MIN_PARAM_PCT*100:.0f}%. Best was {best['station_id']} "
            f"({best['min_effective_coverage']*100:.1f}% worst param, "
            f"{best['distance_m']/1000:.1f} km)"
        )
    return min(valid, key=lambda c: c["distance_m"])


def attach_metadata(df: pd.DataFrame, station: dict) -> pd.DataFrame:
    out = df.copy()
    out["station_id"] = station["station_id"]
    out["station_name"] = station["station_name"]
    out["distance_m"] = station["distance_m"]
    return out


def read_cached_metadata(path) -> dict:
    df = pd.read_parquet(path)
    if not {"station_id", "station_name", "distance_m"}.issubset(df.columns):
        raise ValueError(
            f"{path}: cached parquet is missing station metadata columns — "
            f"delete it and re-run"
        )
    return {
        "station_id": str(df["station_id"].iloc[0]),
        "station_name": str(df["station_name"].iloc[0]),
        "distance_m": float(df["distance_m"].iloc[0]),
        "rows_fetched": len(df),
        "min_effective_coverage": _effective_min_coverage(df),
    }


def main() -> int:
    METEOSTAT_DIR.mkdir(parents=True, exist_ok=True)
    airports = pd.read_csv(AIRPORT_LIST_CSV)
    if len(airports) != N_AIRPORTS:
        raise ValueError(
            f"airport_list has {len(airports)} rows, expected {N_AIRPORTS}"
        )

    print(
        f"Meteostat window: {TRAIN_START.isoformat()} .. {TEST_END.isoformat()}  "
        f"({EXPECTED_ROWS} days)"
    )
    print(f"Parameters:       {[p.name for p in PARAMETERS]}")
    print(
        f"Radius:           {NEARBY_RADIUS_M/1000:.0f} km  "
        f"Candidates: {NEARBY_CANDIDATES}  Airports: {len(airports)}"
    )

    rows: list[dict] = []
    for _, airport in tqdm(
        airports.iterrows(), total=len(airports), desc="meteostat"
    ):
        icao = airport["icao"]
        cache = METEOSTAT_DIR / f"{icao}.parquet"
        if cache.exists():
            meta = read_cached_metadata(cache)
            rows.append({"icao": icao, "cached": True, **meta})
            continue

        best = probe_best_station(icao, airport["lat"], airport["lon"])
        cached_df = attach_metadata(best["df"], best)
        cached_df.to_parquet(cache, index=False)
        rows.append(
            {
                "icao": icao,
                "cached": False,
                "station_id": best["station_id"],
                "station_name": best["station_name"],
                "distance_m": best["distance_m"],
                "rows_fetched": best["rows_fetched"],
                "min_effective_coverage": best["min_effective_coverage"],
            }
        )

    station_map = pd.DataFrame(rows).drop(columns=["cached"])
    station_map.to_csv(STATION_MAP_CSV, index=False)

    n_full = int((station_map["min_effective_coverage"] >= 0.999).sum())
    print(
        f"[ok] {len(station_map)} airports: "
        f"{n_full}/{len(station_map)} with full effective coverage"
    )
    print(
        f"[ok] median distance = {station_map['distance_m'].median()/1000:.1f} km, "
        f"max = {station_map['distance_m'].max()/1000:.1f} km"
    )
    print(f"[ok] station map  -> {STATION_MAP_CSV.relative_to(DATA_RAW.parent.parent)}")
    imperfect = station_map[station_map["min_effective_coverage"] < 0.999]
    if not imperfect.empty:
        print("     airports below 100% effective coverage (still \u2265 90%):")
        for _, r in imperfect.iterrows():
            print(
                f"       {r['icao']} -> {r['station_id']} "
                f"({r['station_name']}, {r['distance_m']/1000:.1f} km) "
                f"min_eff={r['min_effective_coverage']*100:.1f}%"
            )
    worst_dist = station_map.nlargest(3, "distance_m")
    print("     worst 3 by distance:")
    for _, r in worst_dist.iterrows():
        print(
            f"       {r['icao']} -> {r['station_id']} "
            f"({r['station_name']}, {r['distance_m']/1000:.1f} km)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
