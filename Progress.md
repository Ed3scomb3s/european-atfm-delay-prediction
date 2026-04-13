# Progress Log

> **Purpose:** Running record of every piece of work done on the European Airport Next-Day Delay Prediction project. Read top-to-bottom to see the latest state; scroll down for full history. Tied directly to the phases in `@PROJECT_PLAN.md`.

---

## How to write an entry

Every work session adds at least one entry. Use the template below verbatim — same fields, same order, every time. Newest entries go **at the top** of the `## Entries` section.

### Template

```markdown
### YYYY-MM-DD — Phase X.Y — <short title>

- **Status:** in progress | done | blocked
- **What I did:** 1–3 sentences in plain English. No code dumps.
- **Files touched:** @path/to/file1, @path/to/file2
- **Verifications passed:** which checklist items from `@PROJECT_PLAN.md` were ticked off (or "none yet" / "n/a")
- **Next:** the very next concrete step
- **Notes / blockers:** anything surprising, decisions made, or "—" if nothing
```

### Field rules

- **Date** — always `YYYY-MM-DD`, the date you did the work, not the date of the phase.
- **Phase** — must match a phase or sub-phase in `@PROJECT_PLAN.md` (e.g. *Phase 3.4*). If your work doesn't map to a phase, you're either off-plan or the plan needs updating — fix that first.
- **Status** — exactly one of `in progress`, `done`, `blocked`. No other values.
- **What I did** — three sentences max. Plain English. Not "refactored the parser" but "Cleaned the EUROCONTROL CSVs and joined them onto the calendar grid; got 58 400 rows as expected."
- **Files touched** — every file you created, edited, or generated, written with the `@` prefix. If you produced a parquet, list it. If you only read a file, don't list it.
- **Verifications passed** — name the checklist items you confirmed (e.g. *"Phase 3 lag/rolling shift check passed for EDDF on 2023-06-15"*). If none, write `none yet`.
- **Next** — one sentence. The literal next thing you'll do.
- **Notes / blockers** — write `—` if nothing. Otherwise, the surprise, the decision, the unexpected count, the API quirk.

### Don'ts

- Don't delete or rewrite past entries. If something turned out wrong, add a new entry that says so.
- Don't batch a whole week into one mega-entry — split by session/task.
- Don't paste code, stack traces, or long output here. Link the file with `@` instead.
- Don't forget to flip `in progress` → `done` when you actually finish (it's easy to leave entries stuck at `in progress`).

---

## Entries

<!-- Newest entries go directly below this line. -->

### 2026-04-13 — Phase 3 — L1 delay-history features

- **Status:** done
- **What I did:** Wrote `@src/build_l1_history.py` end-to-end: concatenates the 10 yearly EUROCONTROL files (5 delay `.csv.bz2` with UTF-8 → Latin-1 fallback, 5 traffic `.csv`), filters both to the top-40 airports and the 2022-01-01..2026-01-31 window, marks each source with a `_delay_present` / `_traffic_present` indicator, left-joins both onto `@data/interim/calendar.parquet`, imputes the 3 allow-listed EIDW Christmas-Day gaps (2023/24/25-12-25) with `fillna(0)` + `is_imputed=True`, and `fillna(0)` on y/arrivals/departures for the 2022 null-no-regulation rows. Writes `@data/interim/l1_clean.parquet` (7 cols, 59 680 rows), then builds lag (`delay_lag_{1,2,7}`), group-wise shift-by-1 rolling (`{delay,arr,dep}_roll{7,28}_{mean,std}` = 12 cols), `y_target = y.shift(-1)` per airport, and calendar features (`dow`, `month`, `is_weekend`, `is_holiday`) via a vectorised (country, date) lookup built from `python-holidays` for all 20 country codes. Writes `@data/processed/l1_features.parquet` (27 cols).
- **Files touched:** @src/build_l1_history.py, @data/interim/l1_clean.parquet, @data/processed/l1_features.parquet
- **Verifications passed:** all five Phase 3 checks — (1) EDDF 2023-06-15 lookahead guard: `delay_lag_1 = 0.0 = y[2023-06-14]`, `delay_roll7_mean = 952.286 = mean(y[2023-06-08..14]) = (6666 + 0×6)/7` (the 6666-min spike on Jun 8 dominates the window and the formula matches to 9 decimals); (2) `delay_roll7_mean[EDDF, 2023-06-15]` matches `.mean()` of the hand-extracted 7-row window; (3) first-7-rows-per-airport have NaN in `delay_roll7_mean` and first-28 have NaN in `delay_roll28_mean` — built-in regression guard confirmed 0 non-null in `groupby.head(28)`; (4) no rolling/lag feature uses `y` from date ≥ its own row — guarded by shift-by-1 pattern `s.shift(1).rolling(N).mean()` and the hand-check at EDDF; (5) plan's "summer 2023 ATC visible" spike check passes — EDDF May-2023 mean delay = 4369 min (≈7× other months, French ATC strike cluster), EHAM/EGLL Dec-2023 winter-storm spikes visible. Also verified: EIDW Xmas imputation flagged on exactly the 3 rows (y=arrivals=departures=0, is_imputed=True), LFPG 14 Juillet `is_holiday=True`, EDDF 2023-12-25 `is_holiday=True`, ESSA (Sweden) 2023 has 13 holidays (not 63 — the "Sunday" entries are filtered in `build_holiday_lookup`), `y_target` NaN count = exactly 40 (one per airport on TEST_END 2026-01-31), all 40 airports have exactly 1492 rows.
- **Next:** Phase 4.1 — instantiate `@src/download_weather.py` and pull Meteostat daily data per airport.
- **Notes / blockers:** Three decisions logged. (1) **Traffic rolling features included in full** (user-picked): `arr_roll{7,28}_{mean,std}` and `dep_roll{7,28}_{mean,std}` alongside the 4 delay rolling stats, giving 12 rolling cols total. (2) **`y_target` lives in `l1_features.parquet`** (user-picked): keeps the shift logic in one place and doesn't duplicate into Phase 6; `y_target_high` is still deferred to Phase 6 because it depends on the train-window 75th-percentile threshold (noted for Phase 6 follow-up: empirical q75 on training window = **149.0 min**, mean = 332.2, median = 0, 68.6% of rows = 0). (3) **EIDW Dec-25 2023/24/25 treated as `fillna(0)` imputation** with a 3-pair `EXPECTED_MISSING` allow-list (user-picked) — any other missing airport-day fails loud. Two implementation gotchas worth recording for Phase 4+ downstream builders: (a) the naive `merged["y"].isna()` test for "genuinely missing airport-day" is wrong because 2022 uses NaN to mean "no ATFM regulation" — 11 025 such rows existed and the first run of the script flagged them as missing. Fix: attach `_delay_present` / `_traffic_present` indicator columns to the source frames before the left-join, and check those for "genuinely missing" rather than the value columns. (b) `python-holidays` tags **every Sunday as a public holiday in Sweden** (313 entries for SE across the 5-year window, 248 of them Sundays). Unfiltered this makes `is_holiday` a near-duplicate of `is_weekend` for Swedish airports; `build_holiday_lookup` drops entries whose name is exactly `"Sunday"`, shrinking SE to 65 dates (≈13/year) — in line with the other 19 countries (20–75 dates each over 5 years). Other European countries in the list don't have the Sunday issue so the filter is harmless for them. **No deviation from plan § 3.1–3.6** otherwise.

### 2026-04-13 — Phase 2 — Airport selection and master calendar

- **Status:** done
- **What I did:** Added a CC0 OurAirports downloader (`@src/download_ourairports.py`) so we have a reproducible source of lat/lon/IATA/ISO-country metadata. Wrote `@src/build_airport_list.py` which concatenates the 2022-2024 yearly traffic CSVs (343 698 rows across 334 airports), ranks by `FLT_ARR_1 + FLT_DEP_1` summed over the training window, takes the top 40, joins OurAirports on ICAO (`ident` column), and builds the master calendar grid via `pd.MultiIndex.from_product` — no Python loops. Fail-loud guards wired in for (a) duplicate ICAO matches in OurAirports, (b) any NaN lat/lon after the join, (c) top-10 ICAO regression against the Phase-1-verified sanity list, and (d) the dtype/shape/sort contract on the calendar.
- **Files touched:** @src/download_ourairports.py, @src/build_airport_list.py, @data/raw/ourairports/airports.csv, @data/raw/SOURCES.md, @data/processed/airport_list.csv, @data/interim/calendar.parquet
- **Verifications passed:** all three Phase 2 checks — (1) `airport_list.csv` has exactly 40 rows, zero NaN on `lat`/`lon`/`iata`/`country`; (2) `calendar.parquet` has 59 680 rows = 40 × 1492 days, columns exactly `['airport','date']`, `date` dtype `datetime64[ns]`, sorted by (airport, date), 1 492 rows per airport; (3) top-10 by movements matches the expected sequence `LTFM EHAM LFPG EGLL EDDF LEMD LEBL EDDM LIRF EGKK` exactly. Bottom of the top-40 is EGGW/EDDK/LKPR/EDDH/EGPH — all plausible mid-sized European hubs.
- **Next:** Phase 3.1 — clean the EUROCONTROL delay data into `data/interim/l1_clean.parquet`, then build the lag / rolling / calendar features for `data/processed/l1_features.parquet`.
- **Notes / blockers:** Two things worth recording. (1) `pd.date_range(..., freq='D')` returns `datetime64[s]` on pandas 2.x out of the box — not `datetime64[ns]`. First build-script run failed the dtype guard on this, fixed with an explicit `.astype('datetime64[ns]')` on the index before passing it into `MultiIndex.from_product`. Future scripts that build date grids should cast explicitly rather than relying on the default. (2) The scaffold in §0.1 of `@PROJECT_PLAN.md` never listed a Phase 2 script stub, so `build_airport_list.py` is a new file not in the original scaffold — logged here so the reader knows it was an intentional addition, not scope creep. OurAirports is the only new external dependency.

### 2026-04-13 — Phase 1 — Corrected: yearly CSVs replace XLSX bulk downloads

- **Status:** done (supersedes the earlier Phase 1 XLSX entry below)
- **What I did:** User manually grabbed the 10 yearly CSV files from `ansperformance.eu` (5 × `airport_traffic_YYYY.csv`, 5 × `apt_dly_YYYY.csv.bz2`, 2022–2026). I verified them against the previously-downloaded XLSX bulk files and confirmed the CSVs are strictly sufficient for the plan (top-40 airports have identical row counts and identical `DLY_APT_ARR_1` values). Deleted both XLSX files (203 MB freed), rewrote `@src/download_eurocontrol.py` to fetch the yearly CSV URLs instead of the two XLSX bulks, HEAD-checked the new URL pattern (`https://www.eurocontrol.int/performance/data/download/csv/airport_traffic_YYYY.csv` and `/apt_dly_YYYY.csv.bz2`) returns 200, dropped `openpyxl` from `@pyproject.toml` since no script reads XLSX anymore, and re-ran the downloader to confirm it is idempotent against the existing files.
- **Files touched:** @src/download_eurocontrol.py (rewritten), @pyproject.toml, @uv.lock, @data/raw/SOURCES.md (rewritten), @data/raw/eurocontrol/airport_traffic_{2022..2026}.csv, @data/raw/eurocontrol/apt_dly_{2022..2026}.csv.bz2; deleted @data/raw/eurocontrol/airport_traffic.xlsx and @data/raw/eurocontrol/airport_atfm_delay.xlsx.
- **Verifications passed:** (a) all 10 CSV files open cleanly after encoding fallback; (b) traffic CSV top-40 row counts match XLSX exactly (1492/1492 for every one of the top-10 hubs); (c) delay CSV top-40 row counts match XLSX exactly (1492/1492); (d) EDDF cross-check — 1492 merged dates between CSV and XLSX, 0 value mismatches on the 530 populated target days; (e) delay schema identical to XLSX (same 28 cols, including per-cause breakdown); (f) 40/40 candidate top airports present in delay CSV; (g) OPDI integrity re-confirmed — 49 files, 1.97 GB, no `.part` leftovers, middle-file spot-check of 202401 shows 1.06M rows with all required columns.
- **Next:** Phase 2.1 — rank airports by 2022-2024 total movements, write `data/processed/airport_list.csv` (N_AIRPORTS=40), then build the master calendar grid.
- **Notes / blockers:** Three new gotchas surfaced during verification and are recorded in `@data/raw/SOURCES.md` for the Phase 3.1 L1 reader: (1) **mixed encodings** — traffic CSVs and the 2022–2024 delay CSVs are UTF-8, but the 2025 and 2026 delay CSVs are Latin-1; reader must try UTF-8 then fall back. (2) **ISO-8601 Zulu dates** — `FLT_DATE` is a string like `'2022-01-01T00:00:00Z'`; parse with `pd.to_datetime(..., utc=True).dt.tz_localize(None)`. Without stripping tz, concatenation produces `datetime64[ns, UTC]` and breaks comparisons against naive timestamps. (3) **Coverage difference** — the legacy delay CSV has 290 airports vs the XLSX's 403, but the 117 extra XLSX airports are all small regional (EDFH, EDJA, BIKF, EGFF, EGGP…); **none are in our top-40**. The CSV also has 4 airports absent from the XLSX (EGAE, EHLE, LDZL, LPMT) — also small. Null-semantics of `DLY_APT_ARR_1` (NaN = no ATFM regulation = 0 minutes) still holds for the CSV; `fillna(0)` treatment in Phase 3.1 unchanged.

### 2026-04-13 — Phase 1 — Data acquisition (EUROCONTROL + OPDI)

- **Status:** done
- **What I did:** Built scripted idempotent downloaders for EUROCONTROL (2 bulk XLSX files, 203 MB) and OPDI v0.0.2 (49 monthly parquets, 1.9 GB, 2022-01..2026-01). Wrote the `@data/raw/SOURCES.md` manifest and the Phase 1 Meteostat stub (`@src/download_weather.py` raises `NotImplementedError` until Phase 4). Extended `TEST_END` to 2026-01-31 in `@src/config.py` (user decision), added `openpyxl` to `@pyproject.toml` so pandas can read the EUROCONTROL XLSXs, and ran all four Phase 1 verifications clean.
- **Files touched:** @src/config.py, @src/download_eurocontrol.py, @src/download_opdi.py, @src/download_weather.py, @pyproject.toml, @uv.lock, @data/raw/SOURCES.md, @data/raw/eurocontrol/airport_traffic.xlsx, @data/raw/eurocontrol/airport_atfm_delay.xlsx, @data/raw/opdi/flight_list_202201.parquet … @data/raw/opdi/flight_list_202601.parquet
- **Verifications passed:** all four Phase 1 checks — (a) `@data/raw/SOURCES.md` lists EUROCONTROL, OPDI, Meteostat with URLs and download dates; (b) `len(glob('data/raw/opdi/flight_list_*.parquet')) == 49` for window 2022-01..2026-01; (c) `pd.read_parquet` on 3 OPDI samples (202201/202401/202601) shows required columns `adep`, `ades`, `first_seen`, `last_seen` all present; (d) EUROCONTROL `DATA` sheets show ≥365 rows/airport/year for EDDF, EGLL, EHAM, LFPG across 2022–2025 plus 59 rows for Jan–Feb 2026.
- **Next:** Phase 2.1 — rank airports by total movements (2022–2024) from `airport_traffic.xlsx`, write `data/processed/airport_list.csv` (N_AIRPORTS=40 with ICAO/IATA/lat/lon), then build the master calendar grid.
- **Notes / blockers:** Four plan deviations / data gotchas worth flagging. (1) EUROCONTROL publishes two **bulk XLSX** files (APT-FLT Jan 2016–Feb 2026; APT-DLY Jan 2019–Feb 2026), not yearly CSV splits — naming convention adjusted to `airport_traffic.xlsx` / `airport_atfm_delay.xlsx`. Required plan columns map to `FLT_DATE`, `APT_ICAO`, `FLT_ARR_1`, `FLT_DEP_1` and `DLY_APT_ARR_1` (the target). (2) OPDI v0.0.2 uses **lowercase** column names (`adep`, `ades`, `first_seen`, `last_seen`) — downstream scripts must use lowercase. (3) `first_seen`/`last_seen` are `datetime64[us]` in 2022–2024 OPDI files but **`str`** in the 2026-01 file — Phase 5 L3 aggregation will need `pd.to_datetime(..., errors='coerce')`. Only the raw (non–post-ops-adjusted) ATFM delay file is publicly addressable; we proceed with that. (4) **Null semantics of `DLY_APT_ARR_1`**: ~92% of rows in the window have NaN delay columns. Empirically verified that this means "no ATFM regulation that day = 0 minutes of delay", not missing data — null rate drops monotonically with airport traffic tier (top-10: 42% non-null; rank 200+: 2.3% non-null), null-day traffic at EDDF ≈ non-null-day traffic, and `DLY_APT_ARR_1` tracks `FLT_ARR_1_DLY` in lock-step (never one zero/positive while the other isn't). **Phase 3.1 must `fillna(0)` on `DLY_APT_ARR_*` and `FLT_ARR_1_DLY*` after the calendar join.** Full detail in `@data/raw/SOURCES.md`. All 40 candidate top airports (ranked by 2022–2024 movements) have 1489–1492 days out of 1492 in the window — effectively full coverage once the fill is applied.

### 2026-04-13 — Phase 0 — Scaffold, Python env, local git, and config.py

- **Status:** done
- **What I did:** Built the full Phase 0 skeleton in one session: folder scaffold and 11 empty script stubs in `src/`, a Python 3.11 venv installed via `uv sync` (126 packages, lock file generated), a local-only git repo with the literal §0.3 first commit plus a follow-up commit for the scaffold, and `src/config.py` populated with the §0.4 constants (`N_AIRPORTS=40`, `SEED=42`, 2022–2024 train / 2025 test).
- **Files touched:** @.gitignore, @README.md, @pyproject.toml, @uv.lock, @src/__init__.py, @src/config.py, @src/download_eurocontrol.py, @src/download_opdi.py, @src/download_weather.py, @src/build_l1_history.py, @src/build_l2_weather.py, @src/build_l3_network.py, @src/assemble_master.py, @src/train_models.py, @src/evaluate.py, @src/shap_analysis.py, @src/case_studies.py
- **Verifications passed:** All three Phase 0 checks — (1) `python -c "import lightgbm, shap, networkx, meteostat, pandas, sklearn; print('ok')"` prints `ok`; (2) 10/10 required directories and 20/20 required files present on disk; (3) `git log --oneline` shows two commits, `686e91b` (plan-literal first commit: PROJECT_PLAN.md + Progress.md + Proposal + .gitignore) and `a1d1a34` (scaffold + pyproject.toml + uv.lock + src/).
- **Next:** Phase 1.0 — create `data/raw/SOURCES.md` and begin the EUROCONTROL ANS Performance manual downloads.
- **Notes / blockers:** `N_AIRPORTS` locked at 40 (plan default, user-confirmed). Two-commit split chosen over one bundled commit so commit 1 matches §0.3 word-for-word now that the plan was updated to make it local-only and to include `Progress.md` in the first commit. uv installed 126 packages (SHAP pulls in scipy/numba transitively — expected).

### 2026-04-13 — Phase 0.0 — Project plan and progress log created

- **Status:** done
- **What I did:** Read the proposal, drafted the full execution plan covering Phases 0–11 with verifications and a definition-of-done, and set up this progress log with its template.
- **Files touched:** @PROJECT_PLAN.md, @Progress.md, @Proposal_Hybrid_Model.docx.md
- **Verifications passed:** n/a (planning step, no code yet)
- **Next:** Phase 0.1 — create the repo folder scaffold and initialise git.
- **Notes / blockers:** —
