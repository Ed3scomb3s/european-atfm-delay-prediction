"""Phase 3 — Clean EUROCONTROL delay/traffic and build L1 delay-history features.

Reads yearly delay + traffic CSVs, filters to the top-40 airports, merges into a
single airport-day frame, left-joins onto the Phase 2 master calendar, fills the
three known EIDW Christmas-Day gaps, then builds lag / rolling / calendar
features keyed on (airport, date).

Writes:
    data/interim/l1_clean.parquet       — airport-day frame with y, arrivals,
                                          departures, country, is_imputed
    data/processed/l1_features.parquet  — l1_clean plus lags, rolling stats,
                                          y_target, and calendar features

Fail-loud guards:
    * Encoding fallback (UTF-8 → Latin-1) per data/raw/SOURCES.md.
    * All 40 top-40 airports must be present in every yearly file.
    * No negative delay values (would indicate a parse bug).
    * No duplicate (airport, date) pairs in either source post-filter.
    * The only acceptable calendar-join NaN pattern is EIDW × {2023, 2024,
      2025}-12-25; any other missing airport-day raises ValueError and names
      the offending rows.
    * Regression guard on EDDF 2023-06-15: delay_lag_1 must equal y on
      2023-06-14 and delay_roll7_mean must equal mean(y[2023-06-08..14]).
      This is the single-most-common leakage bug per PROJECT_PLAN.md §Top risks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import holidays
import pandas as pd

from src.config import (
    DATA_INTERIM,
    DATA_PROCESSED,
    DATA_RAW,
    N_AIRPORTS,
    TEST_END,
    TRAIN_START,
)

EUROCONTROL_DIR = DATA_RAW / "eurocontrol"
CALENDAR_PARQUET = DATA_INTERIM / "calendar.parquet"
AIRPORT_LIST_CSV = DATA_PROCESSED / "airport_list.csv"

# Known data gaps in the raw EUROCONTROL CSVs. Any airport-day outside this
# allow-list becoming NaN after the calendar left-join is a fail-loud condition.
EXPECTED_MISSING: list[tuple[str, pd.Timestamp]] = [
    ("EIDW", pd.Timestamp("2023-12-25")),
    ("EIDW", pd.Timestamp("2024-12-25")),
    ("EIDW", pd.Timestamp("2025-12-25")),
]

# Regression guard: hand-verified look-ahead test.
LOOKAHEAD_AIRPORT = "EDDF"
LOOKAHEAD_DATE = pd.Timestamp("2023-06-15")


def load_csv(path: Path, compression: str | None = None) -> pd.DataFrame:
    """Read a CSV, falling back to Latin-1 if UTF-8 fails (2025-2026 delay files)."""
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, compression=compression, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"could not decode {path} with utf-8 or latin-1")


def load_yearly(prefix: str, suffix: str, compression: str | None) -> pd.DataFrame:
    """Concatenate `{prefix}_{year}{suffix}` files for every year in the window."""
    frames = []
    for year in range(TRAIN_START.year, TEST_END.year + 1):
        path = EUROCONTROL_DIR / f"{prefix}_{year}{suffix}"
        if not path.exists():
            raise FileNotFoundError(path)
        frames.append(load_csv(path, compression=compression))
    df = pd.concat(frames, ignore_index=True)
    df["FLT_DATE"] = (
        pd.to_datetime(df["FLT_DATE"], utc=True)
        .dt.tz_localize(None)
        .astype("datetime64[ns]")
    )
    return df


def filter_and_rename(df: pd.DataFrame, top40: set[str], cols: dict[str, str]) -> pd.DataFrame:
    """Filter to top-40 + window, project selected columns, and rename to clean names."""
    mask = (
        df["APT_ICAO"].isin(top40)
        & (df["FLT_DATE"] >= pd.Timestamp(TRAIN_START))
        & (df["FLT_DATE"] <= pd.Timestamp(TEST_END))
    )
    sub = df.loc[mask, list(cols)].copy()
    return sub.rename(columns=cols)


def build_l1_clean(airport_list: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    top40 = set(airport_list["icao"])

    delay_raw = load_yearly("apt_dly", ".csv.bz2", compression="bz2")
    traffic_raw = load_yearly("airport_traffic", ".csv", compression=None)

    delay = filter_and_rename(
        delay_raw,
        top40,
        {"APT_ICAO": "airport", "FLT_DATE": "date", "DLY_APT_ARR_1": "y"},
    )
    # Marker column to distinguish "row absent from delay source" (a genuine
    # missing airport-day) from "row present with null y" (2022 null-means-
    # no-regulation semantics; see data/raw/SOURCES.md). Null y gets fillna(0);
    # absent rows must be in the EXPECTED_MISSING allow-list.
    delay["_delay_present"] = True

    traffic = filter_and_rename(
        traffic_raw,
        top40,
        {
            "APT_ICAO": "airport",
            "FLT_DATE": "date",
            "FLT_ARR_1": "arrivals",
            "FLT_DEP_1": "departures",
        },
    )
    traffic["_traffic_present"] = True

    if delay["airport"].nunique() != N_AIRPORTS:
        missing = sorted(top40 - set(delay["airport"]))
        raise ValueError(f"delay data missing airports: {missing}")
    if traffic["airport"].nunique() != N_AIRPORTS:
        missing = sorted(top40 - set(traffic["airport"]))
        raise ValueError(f"traffic data missing airports: {missing}")

    n_neg = int((delay["y"].dropna() < 0).sum())
    if n_neg:
        raise ValueError(f"delay data has {n_neg} negative DLY_APT_ARR_1 values")

    for name, df in [("delay", delay), ("traffic", traffic)]:
        dup_mask = df.duplicated(subset=["airport", "date"], keep=False)
        if dup_mask.any():
            offenders = sorted(
                {(a, d.strftime("%Y-%m-%d")) for a, d in zip(df.loc[dup_mask, "airport"], df.loc[dup_mask, "date"])}
            )
            raise ValueError(f"duplicate (airport, date) pairs in {name} data: {offenders[:20]}")

    merged = (
        calendar.merge(delay, on=["airport", "date"], how="left")
        .merge(traffic, on=["airport", "date"], how="left")
        .merge(
            airport_list[["icao", "country"]].rename(columns={"icao": "airport"}),
            on="airport",
            how="left",
        )
    )

    if merged["country"].isna().any():
        missing = sorted(merged.loc[merged["country"].isna(), "airport"].unique())
        raise ValueError(f"country not populated for airports: {missing}")

    # A row is "missing" iff it was absent from the delay source OR the traffic
    # source (not merely null-valued within a present row).
    missing_mask = merged["_delay_present"].isna() | merged["_traffic_present"].isna()
    missing_pairs = {(a, d) for a, d in zip(merged.loc[missing_mask, "airport"], merged.loc[missing_mask, "date"])}
    unexpected = sorted(missing_pairs - set(EXPECTED_MISSING))
    if unexpected:
        preview = [(a, d.strftime("%Y-%m-%d")) for a, d in unexpected[:20]]
        raise ValueError(
            f"unexpected missing airport-days after calendar join "
            f"({len(unexpected)} total, first 20): {preview}"
        )

    merged["is_imputed"] = False
    for (icao, d) in EXPECTED_MISSING:
        row_mask = (merged["airport"] == icao) & (merged["date"] == d)
        if int(row_mask.sum()) != 1:
            raise ValueError(
                f"expected exactly 1 calendar row for ({icao}, {d.date()}), got {int(row_mask.sum())}"
            )
        merged.loc[row_mask, "is_imputed"] = True

    merged["y"] = merged["y"].fillna(0.0).astype("float64")
    merged["arrivals"] = merged["arrivals"].fillna(0.0).astype("float64")
    merged["departures"] = merged["departures"].fillna(0.0).astype("float64")

    expected_rows = N_AIRPORTS * ((TEST_END - TRAIN_START).days + 1)
    if len(merged) != expected_rows:
        raise ValueError(f"l1_clean row count: expected {expected_rows}, got {len(merged)}")
    if merged.duplicated(subset=["airport", "date"]).any():
        raise ValueError("l1_clean has duplicate (airport, date) rows after calendar join")

    return merged[["airport", "date", "country", "y", "arrivals", "departures", "is_imputed"]]


def add_lag_rolling_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["airport", "date"]).reset_index(drop=True).copy()

    g_y = df.groupby("airport", group_keys=False)["y"]
    df["delay_lag_1"] = g_y.shift(1)
    df["delay_lag_2"] = g_y.shift(2)
    df["delay_lag_7"] = g_y.shift(7)

    # Rolling stats are shifted by 1 to avoid look-ahead — at row t, they only
    # see values up to and including t-1.
    for col, prefix in [("y", "delay"), ("arrivals", "arr"), ("departures", "dep")]:
        g = df.groupby("airport", group_keys=False)[col]
        df[f"{prefix}_roll7_mean"]  = g.transform(lambda s: s.shift(1).rolling(7).mean())
        df[f"{prefix}_roll7_std"]   = g.transform(lambda s: s.shift(1).rolling(7).std())
        df[f"{prefix}_roll28_mean"] = g.transform(lambda s: s.shift(1).rolling(28).mean())
        df[f"{prefix}_roll28_std"]  = g.transform(lambda s: s.shift(1).rolling(28).std())

    # Phase 11 sprint (Agent 03, Agent 02): derived interactions on the already
    # leak-safe shifted rolling stats.
    df["delay_vol_ratio"] = df["delay_roll7_std"] / (df["delay_roll7_mean"] + 1.0)
    df["delay_roll_interaction"] = df["delay_roll7_mean"] * df["delay_roll28_mean"]

    df["y_target"] = df.groupby("airport", group_keys=False)["y"].shift(-1)
    return df


def build_holiday_lookup(countries: list[str], years: list[int]) -> pd.DataFrame:
    """Vectorised (country, date, is_holiday) lookup frame.

    Drops entries whose name is exactly "Sunday" — python-holidays tags every
    Sunday as a public holiday for Sweden, which would otherwise make is_holiday
    a near-duplicate of is_weekend in that country.
    """
    rows: list[tuple[str, pd.Timestamp]] = []
    for cc in countries:
        try:
            h = holidays.country_holidays(country=cc, years=years)
        except NotImplementedError as e:
            raise ValueError(f"python-holidays does not support country code {cc!r}") from e
        for d, name in h.items():
            if name == "Sunday":
                continue
            rows.append((cc, pd.Timestamp(d)))
    lookup = pd.DataFrame(rows, columns=["country", "date"]).drop_duplicates()
    lookup["is_holiday"] = True
    return lookup


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dow"] = df["date"].dt.weekday.astype("int8")
    df["month"] = df["date"].dt.month.astype("int8")
    df["is_weekend"] = (df["dow"] >= 5)

    countries = sorted(df["country"].unique())
    years = sorted(df["date"].dt.year.unique().tolist())
    lookup = build_holiday_lookup(countries, years)

    df = df.merge(lookup, on=["country", "date"], how="left")
    df["is_holiday"] = df["is_holiday"].fillna(False).astype("bool")
    return df


def verify_lookahead(df: pd.DataFrame) -> None:
    row = df[(df["airport"] == LOOKAHEAD_AIRPORT) & (df["date"] == LOOKAHEAD_DATE)]
    if len(row) != 1:
        raise AssertionError(
            f"lookahead guard: expected 1 row for ({LOOKAHEAD_AIRPORT}, {LOOKAHEAD_DATE.date()}), got {len(row)}"
        )

    prev = df[(df["airport"] == LOOKAHEAD_AIRPORT) & (df["date"] == LOOKAHEAD_DATE - pd.Timedelta(days=1))]
    expected_lag1 = float(prev["y"].iloc[0])
    actual_lag1 = float(row["delay_lag_1"].iloc[0])
    if abs(actual_lag1 - expected_lag1) > 1e-9:
        raise AssertionError(f"lookahead delay_lag_1 drift: expected {expected_lag1}, got {actual_lag1}")

    window = df[
        (df["airport"] == LOOKAHEAD_AIRPORT)
        & (df["date"] >= LOOKAHEAD_DATE - pd.Timedelta(days=7))
        & (df["date"] <= LOOKAHEAD_DATE - pd.Timedelta(days=1))
    ]
    if len(window) != 7:
        raise AssertionError(f"lookahead rolling window: expected 7 rows, got {len(window)}")
    expected_r7 = float(window["y"].mean())
    actual_r7 = float(row["delay_roll7_mean"].iloc[0])
    if abs(actual_r7 - expected_r7) > 1e-9:
        raise AssertionError(f"lookahead delay_roll7_mean drift: expected {expected_r7}, got {actual_r7}")

    print(f"       lookahead guard passed — delay_lag_1={actual_lag1:.3f}, delay_roll7_mean={actual_r7:.3f}")


def main() -> int:
    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    print("[load] airport_list + calendar")
    airport_list = pd.read_csv(AIRPORT_LIST_CSV)
    if len(airport_list) != N_AIRPORTS:
        raise ValueError(f"airport_list has {len(airport_list)} rows, expected {N_AIRPORTS}")
    calendar = pd.read_parquet(CALENDAR_PARQUET)

    print("[clean] concat + merge delay & traffic onto calendar")
    l1_clean = build_l1_clean(airport_list, calendar)
    n_imputed = int(l1_clean["is_imputed"].sum())
    print(f"        {len(l1_clean):,} rows, {n_imputed} imputed EIDW Christmas days")
    out_clean = DATA_INTERIM / "l1_clean.parquet"
    l1_clean.to_parquet(out_clean, index=False)
    print(f"[write] {out_clean.relative_to(DATA_RAW.parent.parent)}")

    print("[feat] lag + rolling + target")
    l1 = add_lag_rolling_target(l1_clean)

    print("[feat] calendar + holidays")
    l1 = add_calendar_features(l1)

    print("[check] lookahead regression guard")
    verify_lookahead(l1)

    expected_rows = N_AIRPORTS * ((TEST_END - TRAIN_START).days + 1)
    if len(l1) != expected_rows:
        raise ValueError(f"l1_features row count: {len(l1)} vs expected {expected_rows}")

    n_null_target = int(l1["y_target"].isna().sum())
    if n_null_target != N_AIRPORTS:
        raise ValueError(
            f"y_target null count: {n_null_target}, expected {N_AIRPORTS} "
            f"(one NaN per airport on TEST_END = {TEST_END.isoformat()})"
        )

    first28_non_null = int(l1.groupby("airport").head(28)["delay_roll28_mean"].notna().sum())
    if first28_non_null != 0:
        raise ValueError(
            f"delay_roll28_mean should be NaN on the first 28 rows per airport, "
            f"got {first28_non_null} non-null"
        )

    out_feat = DATA_PROCESSED / "l1_features.parquet"
    l1.to_parquet(out_feat, index=False)
    print(f"[write] {out_feat.relative_to(DATA_RAW.parent.parent)}  rows={len(l1):,}  cols={len(l1.columns)}")
    print("[done]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
