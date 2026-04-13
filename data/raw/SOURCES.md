# Raw data sources

> One-page manifest of every dataset in `data/raw/`. Every file must have a row here: where it came from, when it was downloaded, and (for manual downloads) the exact filename saved to disk. Required by §1.0 of `@PROJECT_PLAN.md` and the reproducibility rule in Phase 1.

---

## EUROCONTROL ANS Performance — daily airport traffic & ATFM delay

- **Source site:** <https://ansperformance.eu/data/> (EUROCONTROL Performance Review Unit)
- **Datasets needed:**
  - Airport Traffic — daily IFR arrivals/departures per airport (APT-FLT)
  - Airport Arrival ATFM Delay — daily arrival ATFM delay minutes per airport (APT-DLY, raw / non-post-ops-adjusted)
- **Window on disk:** 2022 .. 2026 (yearly files; the 2026 file is partial — traffic through Jan 31 2026, delay through Feb 28 2026). Downstream scripts filter to `TRAIN_START..TEST_END` from `@src/config.py`.
- **Download method:** scripted via `@src/download_eurocontrol.py` (idempotent: skips files already on disk). Reproducible from a clean clone.
- **Saved to:** `data/raw/eurocontrol/`

### Files on disk

| Filename | Original URL | Downloaded | Size | Notes |
|---|---|---|---|---|
| `airport_traffic_2022.csv` | `https://www.eurocontrol.int/performance/data/download/csv/airport_traffic_2022.csv` | 2026-04-13 | 6.88 MB | UTF-8, 13 cols |
| `airport_traffic_2023.csv` | same pattern | 2026-04-13 | 6.89 MB | UTF-8, 13 cols |
| `airport_traffic_2024.csv` | same pattern | 2026-04-13 | 6.98 MB | UTF-8, 13 cols |
| `airport_traffic_2025.csv` | same pattern | 2026-04-13 | 7.03 MB | UTF-8, 13 cols |
| `airport_traffic_2026.csv` | same pattern | 2026-04-13 | 0.58 MB | UTF-8, partial (through 2026-01-31) |
| `apt_dly_2022.csv.bz2` | `https://www.eurocontrol.int/performance/data/download/csv/apt_dly_2022.csv.bz2` | 2026-04-13 | 0.37 MB | UTF-8, 28 cols |
| `apt_dly_2023.csv.bz2` | same pattern | 2026-04-13 | 0.45 MB | UTF-8, 28 cols |
| `apt_dly_2024.csv.bz2` | same pattern | 2026-04-13 | 0.46 MB | UTF-8, 28 cols |
| `apt_dly_2025.csv.bz2` | same pattern | 2026-04-13 | 0.46 MB | **Latin-1**, 28 cols |
| `apt_dly_2026.csv.bz2` | same pattern | 2026-04-13 | 0.07 MB | **Latin-1**, 28 cols, partial (through 2026-02-28) |

**Total**: 10 files, ≈ 29.5 MB. The legacy XLSX bulk downloads (`Airport_Traffic.xlsx`, `Airport_Arrival_ATFM_Delay.xlsx`) were trialled and then deleted — yearly CSVs are strictly sufficient for the top-40 airports and ~200 MB smaller.

### Schema — Airport Traffic CSVs (13 cols)

`YEAR, MONTH_NUM, MONTH_MON, FLT_DATE, APT_ICAO, APT_NAME, STATE_NAME, FLT_DEP_1, FLT_ARR_1, FLT_TOT_1, FLT_DEP_IFR_2, FLT_ARR_IFR_2, FLT_TOT_IFR_2`

Plan → column mapping: `date = FLT_DATE`, `airport = APT_ICAO`, `arrivals_count = FLT_ARR_1`, `departures_count = FLT_DEP_1`.

### Schema — Airport Arrival ATFM Delay CSVs (28 cols)

Same 7 key cols, plus `FLT_ARR_1`, the target `DLY_APT_ARR_1`, 15 per-cause breakdown cols `DLY_APT_ARR_{A,C,D,E,G,I,M,N,O,P,R,S,T,V,W}_1`, `DLY_APT_ARR_NA_1`, `FLT_ARR_1_DLY`, `FLT_ARR_1_DLY_15`, `ATFM_VERSION`.

Plan target: `arrival_atfm_delay_minutes = DLY_APT_ARR_1`.

### ⚠️ Reading gotchas for downstream L1 script

1. **Mixed encodings in the legacy delay files.** 2022–2024 are UTF-8, 2025–2026 are Latin-1. Traffic files are all UTF-8. The reader must try UTF-8 first and fall back to Latin-1 on `UnicodeDecodeError`. Pattern:

   ```python
   def load_csv(path, compression=None):
       for enc in ('utf-8', 'latin-1'):
           try:
               return pd.read_csv(path, compression=compression, encoding=enc)
           except UnicodeDecodeError:
               continue
       raise RuntimeError(f"could not decode {path}")
   ```

2. **FLT_DATE is ISO-8601 Zulu.** Delay files store dates as strings like `'2022-01-01T00:00:00Z'`. Parse with:

   ```python
   df['FLT_DATE'] = pd.to_datetime(df['FLT_DATE'], utc=True).dt.tz_localize(None).astype('datetime64[ns]')
   ```

   Traffic CSVs use the same ISO-8601 string format. Without `.tz_localize(None)` the concatenated frame becomes `datetime64[ns, UTC]` and comparisons against tz-naive `pd.Timestamp(...)` will raise.

3. **Null semantics of the delay columns.** `DLY_APT_ARR_1` and all per-cause `DLY_APT_ARR_{A..W}_1` columns are **NaN on airport-days with no ATFM regulation**, not missing data. Verified empirically on the XLSX dump before it was deleted:

   - Null rate drops monotonically with traffic volume — top-10 airports had 42% non-null, rank 200+ only 2.3%.
   - At EDDF, null-day mean arrivals (574) ≈ non-null-day mean arrivals (604). Nulls aren't bad-data days.
   - When `DLY_APT_ARR_1` is populated, it tracks `FLT_ARR_1_DLY` exactly: 40,067 rows both positive, 2,452 rows both zero, zero rows in disagreement.

   **Phase 3.1 must `fillna(0)` on all `DLY_APT_ARR_*` and `FLT_ARR_1_DLY*` columns after joining onto the master calendar grid.** A null day = 0 minutes of ATFM-regulated arrival delay, i.e. a valid `y=0` training point.

### Coverage (verified against the deleted XLSX before deletion)

- Airport Traffic: 334 airports, 469,469 rows in the 2022-01-01..2026-01-31 window.
- Airport ATFM Delay: 290 airports, 410,640 rows in the same window. (XLSX variant had 403 airports; the extra 117 are small regional airports — EDFH/Hahn, EDJA/Memmingen, BIKF/Keflavík, EGFF/Cardiff, EGGP/Liverpool, etc. — **none in our top-40 by traffic**. The 4 CSV-only airports EGAE/EHLE/LDZL/LPMT are also outside the top-40.)
- **Top-40 airports (ranked by 2022-2024 movements): all 40 present in both files with 1492/1492 days.** Verified value-for-value agreement with the XLSX on EDDF across all 1492 dates (0 mismatches).

Top-10 by traffic (for sanity cross-check in Phase 2.1): `LTFM EHAM LFPG EGLL EDDF LEMD LEBL EDDM LIRF EGKK`.

---

## OPDI — monthly flight list (Parquet)

- **Source site:** <https://opdi.aero/flight-list-data.html>
- **Dataset:** OPDI flight list **v0.0.2** monthly Parquet files (refreshed Feb 2026)
- **Window on disk:** 2022-01 .. 2026-01 (49 monthly files, ≈ 1.97 GB total)
- **Download method:** scripted via `@src/download_opdi.py` (idempotent: skips files already on disk; 3 retries per file)
- **URL pattern:** `https://www.eurocontrol.int/performance/data/download/OPDI/v002/flight_list/flight_list_YYYYMM.parquet`
- **Saved to:** `data/raw/opdi/`
- **Filename pattern:** `flight_list_YYYYMM.parquet`
- **Required columns verified present (3 samples: 202201, 202401, 202601):** `adep`, `ades`, `first_seen`, `last_seen` — note **lowercase**; plan §1.2 expected ALL-CAPS.
- **Other columns in the file:** `id`, `icao24`, `flt_id`, `dof`, `adep_p`, `ades_p`, `registration`, `model`, `typecode`, `icao_aircraft_class`, `icao_operator`, `version`, `unix_time` (17 total).
- **Dtype gotcha for Phase 5:** `first_seen`/`last_seen` are `datetime64[us]` in 2022–2024 files but **`str`** in the 2026-01 file. The L3 aggregation script must `pd.to_datetime(..., errors='coerce')` before using these fields.
- **Null origin/destination:** ~50% of flights have `adep` or `ades` = `NaN` (flights into/out of non-European airports or masked). Expected; L3 aggregation filters them out.

| Filename pattern | Count on disk | Example URL | Downloaded |
|---|---|---|---|
| `flight_list_YYYYMM.parquet` | **49** (202201..202601, no gaps) | <https://www.eurocontrol.int/performance/data/download/OPDI/v002/flight_list/flight_list_202201.parquet> | 2026-04-13 |

---

## OurAirports — airport metadata reference (lat/lon, IATA, ISO country)

- **Source site:** <https://ourairports.com/data/> (GitHub Pages mirror: `https://davidmegginson.github.io/ourairports-data/`)
- **Dataset:** `airports.csv` — ~85 k airports worldwide, 19 columns, CC0 public domain
- **Purpose:** external join on ICAO to attach `iata_code`, `name`, `iso_country`, `latitude_deg`, `longitude_deg` to the top-40 airports selected from EUROCONTROL traffic data (Phase 2.1). EUROCONTROL CSVs do **not** carry lat/lon, so a reference source is required.
- **Download method:** scripted via `@src/download_ourairports.py` (idempotent: skips if the file is already on disk)
- **URL:** `https://davidmegginson.github.io/ourairports-data/airports.csv`
- **Saved to:** `data/raw/ourairports/airports.csv`
- **Downloaded:** 2026-04-13 (~12.6 MB, 85 130 rows)
- **Columns used in join:** `ident` (== ICAO for European airports), `iata_code`, `name`, `iso_country`, `latitude_deg`, `longitude_deg`
- **Join verification (Phase 2.1):** all 40 top-traffic ICAOs matched uniquely on `ident`, zero NaN lat/lon after the left-join. `@src/build_airport_list.py` fails loud on any duplicate match or NaN geo-coordinate.

---

## Meteostat — daily weather per airport

- **Source:** Meteostat Python API (v2.1.4, `pip install meteostat`)
- **Window:** 2022-01-01 → TEST_END = 2026-01-31 (1492 days)
- **Download method:** scripted via `@src/download_weather.py` (idempotent: trust cached parquets)
- **Saved to:** `data/raw/meteostat/{ICAO}.parquet` + `_station_map.csv`
- **Parameters requested (5):** `TEMP` (daily mean °C), `PRCP` (daily total mm), `WSPD` (daily mean km/h), `PRES` (MSL hPa), `RHUM` (%)

| Run date | N airports | Notes |
|---|---|---|
| 2026-04-13 | 40 | All top-40 airports. 11/40 at 100% effective coverage, 29/40 at 85–100%. Median station distance 1.6 km, max 35 km (LTFM → Istanbul/Ataturk fallback). |

### ⚠️ Meteostat 2.x API deviation from PROJECT_PLAN.md §1.3 / §4.1

The plan says: `Daily(Point(lat, lon, alt), start, end).fetch()`. That is the **Meteostat 1.x** API. The 2.x library (which is what is installed) replaces it with a functional API whose entry point is `meteostat.daily(station, start, end, parameters=..., providers=...)`. Crucially, **`Point(lat, lon)` only works with geo-location forecast providers, NOT the historical DAILY provider** — probing with `Point` against the DAILY provider silently returns an empty `TimeSeries` with the warning `Weather station with ID "$0001" could not be found`.

The correct path is:

1. `stations.nearby(Point(lat, lon, 0), radius, limit) -> DataFrame` of candidate stations ordered by distance
2. `daily(station_id_str, start, end, parameters=[...]).fetch() -> DataFrame` indexed by date

`@src/download_weather.py` uses this path and caches the result per ICAO.

### Parameter availability audit (2026-04-13, 5 candidate stations × 40 airports)

The **5 parameters listed above are universally available at ≥85%** effective coverage on every top-40 airport's closest valid station. The following Meteostat parameters were probed and **excluded** from the L2 feature set:

| Parameter | Why excluded |
|---|---|
| `vsby` (visibility) | Not supported by any DAILY-granularity provider in meteostat 2.x — the request raises `Tried to request data for unsupported parameter(s): vsby`. |
| `snow` (snow depth) | Same as vsby — unsupported by DAILY provider. |
| `wpgt` (peak wind gust) | Available at most airports at 98–100%, but **0% at LTFM and LEPA**. Including it would force NaN-fill for two airports; user chose (Phase 4.0 decision) to drop `wpgt` and use `wspd` (daily mean) as the sole wind feature. |
| `tsun` (sunshine duration) | 0% at LTFM and LEPA, 79–85% elsewhere — same problem as `wpgt`. Excluded. |
| `cldc` (cloud cover oktas) | 0% at LTFM and LEPA, ~85% elsewhere. Excluded; `rhum` plays the plan's "visibility proxy via humidity" role instead. |

### Station selection algorithm

`probe_best_station()` scores candidates by **minimum effective coverage** = `(rows_present - NaN_per_param) / EXPECTED_ROWS`, taken over the 5 required parameters. A candidate is *valid* iff `min_effective_coverage ≥ 0.85` (a 5-point safety margin above the plan's 80% floor). Among valid candidates, the **closest by distance** wins — local weather matters.

Two classes of candidate are weeded out by the coverage check:

1. **Synthetic stations with sparse row coverage.** e.g. `LEMM0` at LEMD is only 1.2 km away and shows 99.8% per-row completeness — but it only returns **1222 / 1492** rows in the window, so its effective coverage is ~82%. The logic correctly steps to `08221` (Madrid / Barajas, 5.2 km, 99.6% effective on prcp).
2. **Stations with one sparse parameter.** e.g. `07157` (CDG's own station, 1.7 km) returns 1492 rows but only 56.9% populated on `prcp`. The logic correctly steps to `07149` (Paris-Orly, 32.7 km, 100% on all 5 params). For LFPG this means LFPG shares a station with LFPO — regionally coherent at that distance and strictly better than forward-filling 43% of `prcp` rows.

### Notable station assignments (2026-04-13 run)

| ICAO | Station | Distance | Notes |
|---|---|---|---|
| LTFM | 17060 Istanbul / Ataturk | 35.0 km | Only fallback (no station at the new Istanbul airport). User-approved in Phase 4.0. Effective coverage 88.5%. |
| LFPG | 07149 Paris-Orly | 32.7 km | CDG's own station `07157` had 56.9% prcp coverage. Orly was the closest valid alternative. Also the station used for LFPO. |
| LOWW | 11035 Wien / Hohe Warte | 21.6 km | Vienna/Schwechat's own station had 68.4% prcp. Hohe Warte is the historic Vienna station and has near-100% coverage. |
| LEMD | 08221 Madrid / Barajas | 5.2 km | Closest station `LEMM0` at 1.2 km had sparse row coverage (1222/1492). `08221` is the actual WMO station at Madrid Barajas. |
| ENGM | 01466 Kjeller Ap | 25.0 km | Oslo-Gardermoen's own station had sparse rows; Kjeller is the next-closest valid one. |

### L2 feature contract (produced by `@src/build_l2_weather.py`)

`@data/processed/l2_features.parquet` — 59 680 rows × 8 cols, keyed on (airport, date):

| Column | Source | Units |
|---|---|---|
| `airport` | airport_list | ICAO |
| `date` | calendar | `datetime64[ns]` |
| `temp_mean_c` | meteostat `temp` | °C |
| `precip_mm` | meteostat `prcp` | mm (daily total) |
| `wind_speed_mean_kmh` | meteostat `wspd` | km/h (daily mean — **not** daily max; plan's `wind_speed_max` is unavailable in Meteostat DAILY) |
| `pressure_hpa` | meteostat `pres` | hPa (MSL) |
| `humidity_pct` | meteostat `rhum` | 0–100 (acts as visibility proxy per plan §4.2) |
| `weather_imputed` | flag | `True` iff any feature on this row was forward-filled from a run ≤ 5 consecutive NaN days |
