"""Phase 4.2 .. 4.4 — Build L2 weather features.

Reads the 40 per-airport raw parquets from data/raw/meteostat/, concatenates
into a long table keyed on (airport, date), renames Meteostat columns to
the agreed L2 names, left-joins onto the master calendar, asserts per-
airport completeness \u2265 MIN_COMPLETENESS, forward-fills small gaps
(\u2264 MAX_FILL_GAP consecutive days per airport) and flags imputed rows,
then writes data/processed/l2_features.parquet.

Feature set (user-confirmed in Phase 4.0; see Progress.md):
    temp_mean_c   \u2190 Meteostat temp   (\u00b0C)
    precip_mm     \u2190 Meteostat prcp   (mm, daily total)
    wind_speed_mean_kmh \u2190 Meteostat wspd (km/h, daily mean)
    pressure_hpa  \u2190 Meteostat pres   (hPa, MSL)
    humidity_pct  \u2190 Meteostat rhum   (0-100, acts as visibility proxy)

Fail-loud guards:
    * Missing raw parquet for any top-40 airport.
    * Row count after calendar join not equal to N_AIRPORTS \u00d7 window days.
    * Per-airport completeness < MIN_COMPLETENESS on any feature
      (ValueError naming the offending (airport, feature, pct) tuples).
    * Phase-1 sanity regression: mean August temperature at LEMD (Madrid)
      must exceed mean August temperature at EFHK (Helsinki).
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
    TRAIN_START,
)

METEOSTAT_DIR = DATA_RAW / "meteostat"
CALENDAR_PARQUET = DATA_INTERIM / "calendar.parquet"
AIRPORT_LIST_CSV = DATA_PROCESSED / "airport_list.csv"
OUTPUT_PARQUET = DATA_PROCESSED / "l2_features.parquet"

COLUMN_RENAMES: dict[str, str] = {
    "temp": "temp_mean_c",
    "prcp": "precip_mm",
    "wspd": "wind_speed_mean_kmh",
    "pres": "pressure_hpa",
    "rhum": "humidity_pct",
}
FEATURES: list[str] = list(COLUMN_RENAMES.values())

MIN_COMPLETENESS = 0.80
MAX_FILL_GAP = 5

# Phase 11 sprint (Agent 02 / Agent 04). Hub set is hard-coded — not
# data-fitted — so no leakage. Used only to compute the wind × hub interaction;
# the scratch is_hub column is not persisted.
HUB_AIRPORTS = frozenset(
    {"EHAM", "EDDF", "EGLL", "LFPG", "LEBL", "LEMD", "EDDM", "LIRF", "EGKK", "LTFM"}
)


def load_raw_airport(icao: str) -> pd.DataFrame:
    path = METEOSTAT_DIR / f"{icao}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{icao}: raw parquet missing at {path}")
    df = pd.read_parquet(path)
    df["airport"] = icao
    keep = ["airport", "date", *COLUMN_RENAMES.keys()]
    missing = [c for c in keep if c not in df.columns]
    if missing:
        raise ValueError(f"{icao}: raw parquet missing columns {missing}")
    return df[keep]


def load_all_raw(icaos: list[str]) -> pd.DataFrame:
    frames = [load_raw_airport(icao) for icao in icaos]
    wide = pd.concat(frames, ignore_index=True).rename(columns=COLUMN_RENAMES)
    for c in FEATURES:
        wide[c] = wide[c].astype("float64")
    wide["date"] = pd.to_datetime(wide["date"]).astype("datetime64[ns]")
    return wide


def merge_on_calendar(weather: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    merged = calendar.merge(weather, on=["airport", "date"], how="left")
    expected_rows = N_AIRPORTS * ((TEST_END - TRAIN_START).days + 1)
    if len(merged) != expected_rows:
        raise ValueError(
            f"calendar join: expected {expected_rows} rows, got {len(merged)}"
        )
    if merged.duplicated(subset=["airport", "date"]).any():
        raise ValueError("duplicate (airport, date) rows after calendar join")
    return merged.sort_values(["airport", "date"]).reset_index(drop=True)


def assert_completeness(df: pd.DataFrame, stage: str) -> None:
    """Raise if any (airport, feature) falls below MIN_COMPLETENESS."""
    offenders: list[str] = []
    for feat in FEATURES:
        pct = df.groupby("airport")[feat].apply(lambda s: s.notna().mean())
        below = pct[pct < MIN_COMPLETENESS]
        for icao, p in below.items():
            offenders.append(f"{icao}:{feat}={p*100:.1f}%")
    if offenders:
        raise ValueError(
            f"[{stage}] per-airport completeness < {MIN_COMPLETENESS*100:.0f}% on: "
            + ", ".join(sorted(offenders))
        )


def forward_fill_short_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill NaN runs of length \u2264 MAX_FILL_GAP within each airport.

    Runs longer than MAX_FILL_GAP are left untouched (still NaN). A boolean
    `weather_imputed` column flags any row whose value came from a fill.
    """
    df = df.sort_values(["airport", "date"]).reset_index(drop=True).copy()
    imputed = pd.Series(False, index=df.index)

    airport_changes = df["airport"].ne(df["airport"].shift())

    for feat in FEATURES:
        is_na = df[feat].isna()
        run_break = is_na.ne(is_na.shift()) | airport_changes
        run_id = run_break.cumsum()
        run_length = is_na.groupby(run_id).transform("sum")

        eligible = is_na & (run_length <= MAX_FILL_GAP)
        if not eligible.any():
            continue

        filled = df.groupby("airport", group_keys=False)[feat].ffill()
        filled_eligible = eligible & filled.notna()
        df.loc[filled_eligible, feat] = filled[filled_eligible]
        imputed |= filled_eligible

    df["weather_imputed"] = imputed
    return df


def verify_madrid_vs_helsinki(df: pd.DataFrame) -> None:
    """Phase 4 plan verification: mean August temp at LEMD > EFHK."""
    aug = df[df["date"].dt.month == 8]
    mad = aug.loc[aug["airport"] == "LEMD", "temp_mean_c"].mean()
    hel = aug.loc[aug["airport"] == "EFHK", "temp_mean_c"].mean()
    if not (mad > hel):
        raise AssertionError(
            f"Madrid August temp ({mad:.2f}\u00b0C) is not greater than "
            f"Helsinki August temp ({hel:.2f}\u00b0C) \u2014 likely station swap"
        )
    print(
        f"       Madrid(LEMD) Aug mean = {mad:.2f}\u00b0C, "
        f"Helsinki(EFHK) Aug mean = {hel:.2f}\u00b0C  (ok)"
    )


def main() -> int:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    print("[load] airport_list + calendar")
    airports = pd.read_csv(AIRPORT_LIST_CSV)
    if len(airports) != N_AIRPORTS:
        raise ValueError(
            f"airport_list has {len(airports)} rows, expected {N_AIRPORTS}"
        )
    calendar = pd.read_parquet(CALENDAR_PARQUET)

    print(f"[load] raw Meteostat parquets for {N_AIRPORTS} airports")
    weather = load_all_raw(airports["icao"].tolist())
    print(f"       weather rows = {len(weather):,}")

    print("[merge] left-join onto calendar")
    merged = merge_on_calendar(weather, calendar)
    pre_nn = (1 - merged[FEATURES].isna().mean()).mul(100).round(2).to_dict()
    print(f"        non-null % per feature (pre-fill): {pre_nn}")

    print("[check] per-airport completeness \u2265 80% (pre-fill)")
    assert_completeness(merged, stage="pre-fill")

    print(f"[fill] forward-fill runs \u2264 {MAX_FILL_GAP} days per airport")
    filled = forward_fill_short_gaps(merged)
    n_imputed = int(filled["weather_imputed"].sum())
    post_nn = (1 - filled[FEATURES].isna().mean()).mul(100).round(2).to_dict()
    print(f"       imputed rows = {n_imputed:,} ({n_imputed/len(filled)*100:.2f}%)")
    print(f"       non-null % per feature (post-fill): {post_nn}")

    print("[check] regression: Madrid Aug > Helsinki Aug")
    verify_madrid_vs_helsinki(filled)

    # Phase 11 sprint (Agent 04). NaN in any input yields False (no-data
    # defaults to "not severe"); comparison operators propagate NaN as False.
    filled["severe_weather"] = (
        (filled["wind_speed_mean_kmh"] >= 40.0)
        | (filled["precip_mm"] >= 15.0)
        | (filled["pressure_hpa"] <= 1000.0)
    ).astype("int8")

    # Phase 11 sprint (Agent 02). is_hub is an inline scratch value; only the
    # interaction itself is written so the model sees no redundant signal the
    # airport categorical already encodes.
    hub_mask = filled["airport"].isin(HUB_AIRPORTS)
    filled["wind_hub_interaction"] = (
        filled["wind_speed_mean_kmh"] * hub_mask.astype("float32")
    )

    out_cols = [
        "airport", "date", *FEATURES, "weather_imputed",
        "severe_weather", "wind_hub_interaction",
    ]
    out = filled[out_cols]
    out.to_parquet(OUTPUT_PARQUET, index=False)
    print(
        f"[write] {OUTPUT_PARQUET.relative_to(DATA_RAW.parent.parent)}  "
        f"rows={len(out):,}  cols={len(out.columns)}"
    )
    print("[done]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
