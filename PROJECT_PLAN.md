# European Airport Next-Day Delay Prediction — Coding Execution Plan

> **Owner:** Etienne (lead developer/modeller)
> **Source proposal:** `Proposal_Hybrid_Model.docx.md`
> **Goal:** Predict next-day arrival ATFM delay minutes for the top 30–50 European airports using a layered model (L1 history → L2 weather → L3 network), trained on 2022–2024 with a strict 2025 hold-out test.
> **You are doing all the coding yourself**: data download, cleaning, feature engineering, modelling, evaluation, SHAP, case studies, deliverables.

---

## Plan philosophy

Each phase has **(a) what to build**, **(b) concrete verifications you must pass before moving on**, and **(c) the artefact that should exist on disk when you finish**. If a verification fails, fix it before moving forward — do not paper over it. Each artefact should be reproducible from a single script or notebook so you can rerun the pipeline end-to-end.

The end-state artefacts are listed in section **"Definition of Done"** at the bottom. Read that first so you always know where you are heading.

---

## ⚠️ IMPORTANT — Clean code standards (applies to every phase)

**All code in this project must follow clean code standards. It must be as simple and efficient as possible. Never make things more complicated than they need to be.**

This is a non-negotiable constraint that applies to every script, notebook, function, and line written across all 11 phases. If you find yourself writing something that feels complicated, stop and simplify before continuing.

### Concrete rules

1. **Simplicity first.** The simplest implementation that passes the verification wins. No clever tricks, no premature abstractions, no design-pattern theatre. If a 10-line function does the job, do not turn it into a class hierarchy.
2. **No speculative generality.** Do not build for hypothetical future requirements. If you only need to handle 40 airports, do not write a framework that could handle 4000 — handle 40, well.
3. **Small, focused functions.** Each function should do one thing, with a name that says what it does. If you need to scroll to read a function, split it. Aim for ≤ 40 lines per function as a soft cap.
4. **Readable names.** `compute_upstream_delay_exposure` beats `cude` or `process_data`. A teammate skimming the file should understand it without comments.
5. **No dead code or commented-out blocks.** If you stop using something, delete it. Git remembers.
6. **Comments only where the *why* is non-obvious.** Do not narrate what the code does — the code does that. Comment only invariants, gotchas, or workarounds (e.g. *"shift by 1 to avoid look-ahead bias"*).
7. **Pandas idioms over loops.** Use vectorised operations and `groupby` over Python `for` loops on rows. If you must loop, loop over groups, not rows.
8. **Efficient by default.** Read parquet, not CSV, once raw is downloaded. Cache intermediate tables to disk. Never recompute something you already saved. Profile before optimising — but pick the right algorithm the first time (e.g. sparse matrix for the upstream-exposure computation in Phase 5, not nested Python loops).
9. **Single source of truth.** Constants (paths, dates, N_AIRPORTS, the 75th-percentile threshold) live in `config.py`. Never duplicate a magic number across files.
10. **Don't repeat yourself — but don't over-DRY either.** Three similar lines is fine. The same 30-line block copied twice is not — extract a helper.
11. **Fail loudly.** Use `assert` statements and explicit `raise ValueError(...)` calls for invariants. Never hide a bug behind a silent `try/except: pass`.
12. **Idempotency.** Every script must be safe to re-run. Downloads skip files that already exist; feature builders overwrite their output cleanly; nothing depends on hidden state from a previous run.
13. **One script = one responsibility.** `download_*` only downloads; `build_l*` only builds features; `train_models.py` only trains; `evaluate.py` only evaluates. No script secretly does two jobs.
14. **Type hints on function signatures.** They cost nothing and prevent half the bugs you'd otherwise hit at runtime.
15. **Consistent style by hand.** Pick a style (4-space indent, snake_case, line length around 100) and stick to it. No formatter or linter to set up — that's extra tooling complexity this project doesn't need.

### Simple over efficient when they conflict
If you have to choose between *simple-and-fast-enough* versus *complex-and-marginally-faster*, **always pick simple**. The pipeline runs end-to-end maybe 20 times in this project's lifetime. Saving 30 seconds per run is not worth 200 extra lines of cleverness.

### Self-check before every commit
Ask yourself two questions:
- **"Could a teammate read this file cold and understand it in 5 minutes?"** If no, simplify.
- **"Is there anything in here I added 'just in case'?"** If yes, delete it.

---

## ⚠️ IMPORTANT — Progress logging in `Progress.md`

**Everything we do on this project must be recorded in `Progress.md`.** No exceptions. If work happens and it doesn't appear in `Progress.md`, it didn't happen as far as the project is concerned. This is what keeps you (and the rest of the team, when they read the file) able to pick the project up cold and know exactly where things stand.

### Rules

1. **One entry per work session, per logical task.** If a session covers two distinct things (e.g. finishing Phase 3 and starting Phase 4), write two entries.
2. **Entries are appended newest-first**, directly under the `## Entries` heading. Newest at the top — you should never have to scroll to see the latest state.
3. **Use the exact template** that is already set up in `Progress.md`. Don't invent new fields per entry — consistency matters more than expressiveness.
4. **Reference files with the `@` syntax.** E.g. `@src/build_l1_history.py`, `@data/processed/l1_features.parquet`. This makes it trivial for anyone reading the log to jump to the file in question.
5. **Tie every entry to a phase from `PROJECT_PLAN.md`.** The header of each entry must include the phase number (e.g. *"Phase 3.4 — rolling delay features"*) so progress against the plan is visible at a glance.
6. **Record verifications.** When you tick a verification from a phase's checklist, write down which one in the entry. If a verification failed and you fixed it, say what failed and what you changed.
7. **Log blockers immediately**, even mid-session. A blocker entry is just an entry with `Status: blocked` and a one-paragraph description of what you're stuck on.
8. **Never delete past entries.** If something turned out to be wrong, write a *new* entry that supersedes it. The history is the value.
9. **Keep entries short.** Each entry should fit on one screen. Three sentences of prose is plenty — the file is a log, not a report.

The format is already set up in `Progress.md`. Open that file now, read the template at the top, and write your first entry the moment you start Phase 0.

---

## Phase 0 — Project setup (½ day)

### 0.1 Repository scaffold

Create this exact folder structure inside `Emerging Topics Final Presentation/`:

```
.
├── data/
│   ├── raw/
│   │   ├── eurocontrol/        # ANS Performance delay CSVs
│   │   ├── opdi/               # OPDI monthly flight-list parquets
│   │   └── meteostat/          # cached daily weather per airport
│   ├── interim/                # cleaned but not yet feature-engineered
│   └── processed/              # final feature tables & master dataset
├── src/
│   ├── __init__.py
│   ├── config.py               # paths, airport list, date windows, constants
│   ├── download_eurocontrol.py
│   ├── download_opdi.py
│   ├── download_weather.py
│   ├── build_l1_history.py
│   ├── build_l2_weather.py
│   ├── build_l3_network.py
│   ├── assemble_master.py
│   ├── train_models.py
│   ├── evaluate.py
│   ├── shap_analysis.py
│   └── case_studies.py
├── notebooks/                  # exploratory, never the source of truth
├── models/                     # joblib/pickle of trained models + CV scores
├── reports/
│   ├── figures/
│   └── tables/
├── PROJECT_PLAN.md             # this file
├── README.md
├── pyproject.toml              # or requirements.txt
└── .gitignore
```

### 0.2 Python environment

- Use **Python 3.11** (LightGBM + SHAP wheels are stable here).
- Recommended: `uv venv && source .venv/bin/activate` (fast). Conda is fine too.
- Install: `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `lightgbm`, `shap`, `networkx`, `python-louvain` (community detection), `meteostat`, `requests`, `tqdm`, `matplotlib`, `seaborn`, `holidays`, `jupyter`, `joblib`.
- Pin versions in `pyproject.toml` once everything imports. Commit the lock file.

### 0.3 Git (stays 100% local — no GitHub required)

```bash
cd "Emerging Topics Final Presentation"
git init
echo -e "data/raw/\ndata/interim/\nmodels/\n.venv/\n__pycache__/\n*.ipynb_checkpoints" > .gitignore
git add PROJECT_PLAN.md Progress.md Proposal_Hybrid_Model.docx.md .gitignore
git commit -m "scaffold project plan, progress log, and gitignore"
```

**Local-only is fine — and it gives you the full power of git.** `git init` creates a purely local repository. Nothing is uploaded anywhere unless you explicitly add a remote (`git remote add origin ...`) and run `git push`. We are **not** doing that on this project.

What you still get from a local-only repo:

- `git log` — full commit history
- `git diff <commit>` — compare any past state against the current files
- `git checkout <commit>` — visit any past version of the project
- `git revert <commit>` — cleanly undo a single past commit
- `git reset --hard <commit>` — wipe back to a past state (destructive, use carefully)
- Branches, tags, stashes — all work normally

**The only risk** is deleting the hidden `.git/` folder (or the whole project folder). If `.git/` is gone, the history is gone. So:

- **Never** run `rm -rf .git`.
- Be careful with "Move to Trash" on the project folder.

### 0.4 `src/config.py` constants

Centralise everything that other scripts will reuse:

```python
from pathlib import Path
import datetime as dt

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"

TRAIN_START = dt.date(2022, 1, 1)
TRAIN_END   = dt.date(2024, 12, 31)
TEST_START  = dt.date(2025, 1, 1)
TEST_END    = dt.date(2025, 12, 31)   # adjust to latest available

N_AIRPORTS = 40   # target between 30 and 50 — pick once, document
SEED = 42
```

### ✅ Verification (Phase 0)
- `python -c "import lightgbm, shap, networkx, meteostat, pandas, sklearn; print('ok')"` prints `ok`.
- All folders above exist (`tree -L 2 .` matches the scaffold).
- `git log --oneline` shows your initial commit.

### 📦 Artefact
- Reproducible empty project skeleton committed to git.

---

## Phase 1 — Data acquisition (1–2 days)

> **Important:** Download once, cache to `data/raw/`, never re-download in feature scripts. Whichever method you use, the rule is the same: every file lands in `data/raw/<source>/`, and `data/raw/SOURCES.md` records where it came from so the project stays reproducible.

### Manual vs. scripted — pick whatever's simplest per source

You do **not** need to script every download. Use the simplest method per source:

| Source | Recommendation | Why |
|---|---|---|
| EUROCONTROL ANS Performance | **Manual download from the website** | Only a handful of yearly files. Scripting it is overkill. |
| OPDI flight list | **Either** — manual if you have patience, Python loop if not | 36–48 monthly parquets. Tedious to click but doable; a tiny `requests` loop is faster. |
| Meteostat | **Python (no choice)** | It's an API queried by lat/lon per airport, not a download page. |

**Rule of thumb:** if the data lives behind a few download buttons → click them. If it's an API or hundreds of files → script it. Either way, the rest of the pipeline doesn't care how the bytes got onto disk, as long as they are in the right folder.

### 1.0 `data/raw/SOURCES.md`
Maintain a one-page markdown file listing every dataset, its source URL, the date you downloaded it, and (for manual downloads) the exact filename you saved. This replaces the auto-generated manifest for any source you didn't script.

### 1.1 EUROCONTROL ANS Performance — daily airport delay

- Source: <https://ansperformance.eu/data/> — look for the **"Airport Traffic"** and **"Airport ATFM Delay"** datasets (both are downloadable as CSV/Parquet).
- **Recommended: manual download.** Click through, save each yearly file into `data/raw/eurocontrol/`. Note the URL + date in `SOURCES.md`.
- You need at minimum, per airport per day, **2022-01-01 → 2025-most-recent**:
  - `airport` (ICAO code)
  - `date`
  - `arrival_atfm_delay_minutes` (target)
  - `arrivals_count`, `departures_count` (for L1 traffic features)
- Store as `data/raw/eurocontrol/airport_traffic_YYYY.csv` and `airport_atfm_delay_YYYY.csv` (rename whatever the website gives you to this convention so downstream scripts can glob them).

### 1.2 OPDI flight list (monthly Parquet)

- Source: <https://www.opdi.aero/dataset> — the **flight list v0.0.x** monthly Parquets.
- **Either approach works:**
  - *Manual:* download each monthly file from the browser and drop it into `data/raw/opdi/`. Tedious (36–48 files) but no code to debug.
  - *Scripted:* a small `download_opdi.py` with `requests` + `tqdm` + retry-on-fail. Files are big (hundreds of MB); confirm disk space first. Make it idempotent — skip files that already exist.
- Save as `data/raw/opdi/flight_list_YYYYMM.parquet` regardless of method.
- Each file should contain at minimum: `ADEP` (departure ICAO), `ADES` (arrival ICAO), `FIRST_SEEN` / `LAST_SEEN` (timestamps), and a flight identifier.

### 1.3 Meteostat — daily weather per airport

- This depends on the airport list, so do it **after Phase 2.1**. Stub the script now.
- This is the only download that **must** be scripted (the data comes from an API, not a download page).
- For each selected airport, query `Daily(Point(lat, lon, alt), start, end).fetch()` and save to `data/raw/meteostat/{ICAO}.parquet`.
- Cache on disk so reruns are free.

### ✅ Verification (Phase 1)
- `data/raw/SOURCES.md` lists every dataset (URL + download date) and any scripted downloads also produce a `_manifest.csv` if you go that route.
- For OPDI: `len(list(Path('data/raw/opdi').glob('flight_list_*.parquet')))` equals the number of months between 2022-01 and your last 2025 month (e.g. 36–48).
- Open one OPDI parquet with `pd.read_parquet(...).head()` and verify the columns above are present.
- Open one EUROCONTROL CSV and verify it covers a full year with daily granularity (≥360 rows per airport per year).

### 📦 Artefact
- All raw inputs sitting in `data/raw/`, never to be re-touched by downstream code.
- `data/raw/SOURCES.md` documenting where every file came from.

---

## Phase 2 — Airport selection & master calendar (½ day)

### 2.1 Select N_AIRPORTS

- Load the EUROCONTROL airport traffic file(s).
- Rank European airports by total movements (arrivals + departures) over 2022–2024.
- Pick the top **N_AIRPORTS** (you set it to 40 in `config.py`; you can change to 30 or 50).
- Save the result to `data/processed/airport_list.csv` with columns: `icao`, `iata`, `name`, `country`, `lat`, `lon`, `total_movements_22_24`.
- For lat/lon, you may need an external join (OurAirports CSV is a clean public source: <https://ourairports.com/data/>).

### 2.2 Master calendar

- Build a complete `(airport, date)` grid for `airports × pd.date_range(TRAIN_START, TEST_END, freq='D')`.
- Save as `data/interim/calendar.parquet`.
- This grid is the **canonical row index** — every feature table you build later must left-join into it.

### ✅ Verification (Phase 2)
- `airport_list.csv` has exactly N_AIRPORTS rows, all with non-null lat/lon.
- The calendar grid has `N_AIRPORTS × number_of_days` rows (e.g. 40 × ~1460 ≈ 58 400).
- Sanity-check the top 10 airports — you should see FRA, LHR, AMS, CDG, MAD, IST, BCN, FCO, MUC, LGW (or similar). If you don't, your selection logic is wrong.

### 📦 Artefacts
- `data/processed/airport_list.csv`
- `data/interim/calendar.parquet`

---

## Phase 3 — L1 features (delay history) (1 day)

> Implements the L1 row of the proposal table.

### 3.1 Clean the EUROCONTROL delay data
- Concatenate yearly files into one long table.
- Filter to the airports in `airport_list.csv`.
- Filter to `TRAIN_START..TEST_END`.
- Cast types, sort by `(airport, date)`, drop exact duplicates.
- Left-join onto `calendar.parquet` so missing airport-days appear as NaN (not silently absent).
- Save `data/interim/l1_clean.parquet`.

### 3.2 Define the target

- `y = arrival_atfm_delay_minutes` (today's delay).
- The supervised target you predict is the **next-day** value: `y_target = y.shift(-1)` per airport.
- Also build `y_target_high = (y_target > y_train.quantile(0.75)).astype(int)` — note the threshold must be computed on **training data only**, save it as a constant in `config.py` once you compute it in Phase 6.

### 3.3 Lag features (per airport, group-wise)

- `delay_lag_1 = y.shift(1)`
- `delay_lag_2 = y.shift(2)`
- `delay_lag_7 = y.shift(7)`

### 3.4 Rolling features (per airport, group-wise, **shifted by 1 to avoid look-ahead**)

- `delay_roll7_mean = y.shift(1).rolling(7).mean()`
- `delay_roll7_std  = y.shift(1).rolling(7).std()`
- `delay_roll28_mean = y.shift(1).rolling(28).mean()`
- `delay_roll28_std  = y.shift(1).rolling(28).std()`
- Same for `arrivals_count` and `departures_count` if you want traffic rolling means.

### 3.5 Calendar features
- `dow = date.weekday()`
- `month`
- `is_weekend = dow >= 5`
- `is_holiday`: use the `holidays` library, country code from `airport_list.csv`. Compute one column per airport-day.

### 3.6 Save L1
- `data/processed/l1_features.parquet` — keys `(airport, date)`, plus all features above and the raw `y`.

### ✅ Verification (Phase 3)
- For one airport (e.g. `EDDF`/Frankfurt), verify by hand: `df.loc[(df.airport=='EDDF') & (df.date=='2023-06-15'), 'delay_lag_1']` equals `df.loc[(df.airport=='EDDF') & (df.date=='2023-06-14'), 'y']`.
- `delay_roll7_mean` on the same date equals `df.loc[(df.airport=='EDDF') & (df.date.between('2023-06-08','2023-06-14')),'y'].mean()`.
- The first 28 rows per airport will have NaNs in the rolling features — that's expected.
- No rolling/lag feature uses `y` from a date `>=` the row's date. **This is the single most common bug. Test it explicitly.**
- Plot the daily delay time series for 5 airports to eyeball spikes (e.g. summer 2023 ATC issues should be visible).

### 📦 Artefact
- `data/processed/l1_features.parquet`

---

## Phase 4 — L2 features (weather) (1 day)

### 4.1 Pull weather per airport
- Loop over `airport_list.csv`, call meteostat `Daily(Point(lat, lon)).fetch()` for `[TRAIN_START, TEST_END]`.
- Save raw daily output as `data/raw/meteostat/{icao}.parquet`.

### 4.2 Engineer features
For each `(airport, date)` row, compute:
- `wind_speed_max` (m/s or km/h, document units)
- `wind_gust_max`
- `precip_total_mm`
- `temp_mean_c`
- `pressure_msl_hpa`
- `visibility_km` if available; otherwise compute a proxy (e.g. `1 - (cloud_cover/100)` or use `humidity` as documented in your report).

### 4.3 Handle missing data
- Compute per-airport completeness. If any airport has **>20%** missing weather, drop it from the study (or fall back to the next nearest weather station via `Stations().nearby(...)`). Document any drops.
- For minor gaps (≤5 consecutive days), forward-fill within airport. Mark imputed rows with a `weather_imputed` flag column for transparency.

### 4.4 Save L2
- `data/processed/l2_features.parquet`, keyed on `(airport, date)`.

### ✅ Verification (Phase 4)
- Per-airport completeness ≥ 80% on weather variables.
- Average August temperature in MAD (Madrid) > average August temperature in EFHK (Helsinki). If not, you have a coordinate or join bug.
- Wind speed for a known stormy week (e.g. Storm Eunice in mid-Feb 2022) should peak well above the airport's annual median for impacted airports.

### 📦 Artefact
- `data/processed/l2_features.parquet`

---

## Phase 5 — L3 features (network) (2 days, this is the hardest)

### 5.1 Aggregate OPDI to monthly origin–destination flight counts
- Read each monthly parquet, filter to flights where `ADEP` **or** `ADES` is in `airport_list.csv` (you only need edges touching your airports).
- Group by `(year_month, ADEP, ADES)` and count flights → produce `data/interim/od_monthly.parquet` with columns `(year_month, ADEP, ADES, n_flights)`.

### 5.2 Build a directed weighted graph per month
- For each `year_month`, build a `networkx.DiGraph` from the OD table, edge weight = `n_flights`.
- Cache the graphs in memory (or re-build on demand — they're small once aggregated).

### 5.3 Static-per-month centrality features
For each `(airport, year_month)`:
- `weighted_in_degree` = sum of incoming flight weights
- `weighted_out_degree` = sum of outgoing flight weights
- `pagerank` = `nx.pagerank(G_month, weight='n_flights')[airport]`
- `louvain_community` = community label from `community.best_partition(G_month.to_undirected(), weight='n_flights')` (use `python-louvain`)

Forward-fill these per `(airport, date)` so every day in a given month gets that month's value.

### 5.4 Dynamic upstream/downstream delay exposure (the L3 punchline)

For each airport `A` and each date `t`, compute:

```
upstream_delay_exposure_t = sum_over_origins_O( w_OA * delay_O(t-1) ) / sum(w_OA)
```

Where:
- `O` ranges over all origins flying into `A` in the **current month**.
- `w_OA = n_flights(O→A)` from `od_monthly.parquet` for the month containing `t`.
- `delay_O(t-1)` is the previous day's `arrival_atfm_delay_minutes` at airport `O`, taken from your L1 cleaned table.

Compute the symmetric `downstream_delay_exposure_t` using outgoing flights and destination delays.

This is the only L3 feature that uses **other airports' delays**, so it's where the network signal lives. Implement it carefully:
- Build a `(airport, date) → delay` lookup from L1.
- For each month, build a sparse weight matrix of shape `(N_airports, N_airports)` from `od_monthly`.
- For each day, `upstream_vector_t = (W @ delay_vector_{t-1}) / W.sum(axis=0)`.

### 5.5 Save L3
- `data/processed/l3_features.parquet`, keyed on `(airport, date)`, columns: `weighted_in_degree`, `weighted_out_degree`, `pagerank`, `louvain_community`, `upstream_delay_exposure`, `downstream_delay_exposure`.

### ✅ Verification (Phase 5)
- Top 5 airports by mean PageRank should overlap heavily with FRA, LHR, AMS, CDG, MAD, IST. If not, your graph orientation is wrong.
- For one (airport, date), reproduce `upstream_delay_exposure` by hand using a Jupyter cell and 3–5 origin airports. The script's value must match within floating-point tolerance.
- The **shift** is critical: `upstream_delay_exposure` at date `t` must use only delays from `t-1` and earlier. Test this with a small example.
- Plot a heatmap of upstream exposure during a known disruption week (e.g. French ATC strike) — you should see a cluster of elevated rows.

### 📦 Artefact
- `data/processed/l3_features.parquet`
- `data/interim/od_monthly.parquet` (kept as input cache)

---

## Phase 6 — Master dataset assembly (½ day)

### 6.1 Join everything
Start from `calendar.parquet`, left-join L1, then L2, then L3 on `(airport, date)`. Every row must end with one delay target and a complete (or NaN-flagged) feature vector.

### 6.2 Add target & high-delay flag
- `y_target = group(by=airport).y.shift(-1)`
- Compute `y_target_high_threshold` = 75th percentile of `y_target` **on the training window only** (`2022-01-01..2024-12-31`). Save the value to `config.py` (so it's reproducible) and create `y_target_high = (y_target > threshold).astype(int)`.

### 6.3 Drop rows that can't be used
- Rows where `y_target` is NaN (i.e. last day per airport) — drop.
- Rows in the first ~28 days of an airport's record (rolling NaNs) — drop, or impute. Document either way.

### 6.4 Train/test split
- `train_df = df[df.date.between(TRAIN_START, TRAIN_END)]`
- `test_df = df[df.date.between(TEST_START, TEST_END)]`
- Save both as `data/processed/train.parquet` and `data/processed/test.parquet`.

### ✅ Verification (Phase 6)
- `train_df` covers full 2022-01-01..2024-12-31 for almost every airport (allow small dropouts from rolling NaNs at the very start).
- `test_df` covers 2025.
- `assert train_df.date.max() < test_df.date.min()` — strict temporal split.
- `assert not (train_df.columns & {'leak1','leak2'})` style — explicitly list the feature columns you'll feed each model and check that **none** of them are computed from `y_target`.
- Spot-check 3 random rows: features at row `t` only depend on delays at `t-1` or earlier.

### 📦 Artefacts
- `data/processed/train.parquet`
- `data/processed/test.parquet`
- A `feature_columns.json` listing each column's layer membership (`L1`, `L2`, `L3`) so the modelling script can subset cleanly.

---

## Phase 7 — Modelling (2–3 days)

You will train **9 ML configurations + 1 baseline = 10 model artefacts** total:

| Model       | L1 only | L1+L2 | L1+L2+L3 |
|-------------|---------|-------|----------|
| Naive       | ✅ (one) | —     | —        |
| Ridge       | ✅      | ✅    | ✅       |
| LightGBM    | ✅      | ✅    | ✅       |

Plus the same 9 retrained as classifiers for the binary high-delay flag (proposal section 4.5). You can keep classifier results lighter (LightGBMClassifier on the 3 layer configs is the minimum).

### 7.1 Naive baseline
- `y_pred = delay_roll7_mean` (already computed in L1) — i.e. tomorrow ≈ rolling 7-day mean of the past week.
- No fitting required. Just compute predictions on the test set.

### 7.2 Cross-validation strategy
- Use `sklearn.model_selection.TimeSeriesSplit(n_splits=5)` on the **chronologically sorted** training set.
- Sort by `date`, then `airport` for determinism. The expanding window ensures fold k is trained only on data before fold k+1.
- Track CV MAE/RMSE/R² per fold and report mean ± std.

### 7.3 Ridge regression (L1, L1+L2, L1+L2+L3)
- Pipeline: `StandardScaler` → `Ridge(alpha=...)`.
- Encode `airport` as one-hot (or target-encode if you prefer — document the choice).
- Tune `alpha` over `{0.1, 1, 10, 100}` via the CV above.
- Save best model with `joblib.dump` to `models/ridge_{layer}.joblib`.

### 7.4 LightGBM (L1, L1+L2, L1+L2+L3) — primary model
- Use `lightgbm.LGBMRegressor`.
- Pass `categorical_feature=['airport']` (and `louvain_community` if you include L3 — it's also categorical).
- Reasonable starting hyperparams:
  ```python
  LGBMRegressor(
      n_estimators=2000,
      learning_rate=0.03,
      num_leaves=63,
      min_child_samples=50,
      subsample=0.8, subsample_freq=1,
      colsample_bytree=0.8,
      reg_alpha=0.0, reg_lambda=1.0,
      random_state=SEED,
  )
  ```
- Use early stopping on each CV fold's validation slice (`callbacks=[lightgbm.early_stopping(100)]`).
- After CV, retrain on the **full training set** with the median best `n_estimators` from CV.
- Save to `models/lgbm_{layer}.joblib`.
- Save CV scores per fold to `models/cv_scores.csv`.

### 7.5 (Optional but cheap) Classification heads
- Same features, target = `y_target_high`. `LGBMClassifier`. Save to `models/lgbm_cls_{layer}.joblib`.

### ✅ Verification (Phase 7)
- CV scores saved as a tidy CSV with columns `model, layer, fold, mae, rmse, r2`.
- All 9 regressors load cleanly from disk via `joblib.load(...)`.
- LightGBM log shows early stopping kicking in (i.e. best_iter < n_estimators) — if it always hits the cap, raise `n_estimators` and rerun.
- Sanity check: LightGBM L1+L2+L3 mean CV MAE **must be lower** than the naive baseline on the same training folds. If it isn't, you have a bug, not a research finding.

### 📦 Artefacts
- 9 trained models in `models/`
- `models/cv_scores.csv`
- `models/baseline_train_predictions.parquet` (for sanity)

---

## Phase 8 — Test-set evaluation (1 day)

### 8.1 Generate predictions
- For each model in `models/`, call `.predict(test_df[features])` and store predictions in a single tidy table:
  `tests/predictions.parquet` with columns `airport, date, y_true, y_pred_naive, y_pred_ridge_L1, ..., y_pred_lgbm_L1L2L3`.

### 8.2 Compute aggregate metrics
- For each `(model, layer)`: MAE, RMSE, R² on **the entire 2025 test set**.
- For each `(model, layer)` classifier head: AUC-ROC, F1 at 0.5 threshold, Brier score, calibration curve points.
- Save to `reports/tables/headline_metrics.csv`.

### 8.3 Stratified analysis (proposal §4.5)
Slice `predictions.parquet` and recompute MAE/RMSE/R² along three axes:
- **By airport** — one row per airport. Save `reports/tables/metrics_by_airport.csv`.
- **By season** — winter/spring/summer/autumn buckets. Save `reports/tables/metrics_by_season.csv`.
- **By severity** — top 5% worst delay days vs the rest of test (the threshold computed on train). Save `reports/tables/metrics_by_severity.csv`.

### 8.4 Plots
- Bar chart: MAE for naive vs ridge vs lgbm × 3 layers (one of the headline figures).
- Calibration curve for the LightGBM classifier (L1+L2+L3).
- Predicted vs actual scatter for one hub airport (e.g. EDDF) on 2025.
- Save all to `reports/figures/`.

### ✅ Verification (Phase 8)
- Headline metrics file contains exactly 10 rows (1 baseline + 9 ML configs).
- Test set has zero airports with NaN `y_true`. If any, the data acquisition for early 2025 was incomplete — patch first, re-run.
- L1+L2 LightGBM MAE < L1 LightGBM MAE (proposal hypothesis). If it isn't, document and investigate (could be a real null result or a feature bug).
- L1+L2+L3 ≤ L1+L2 (or, if not, you can still report it — but verify it's not a leakage bug masking improvement).

### 📦 Artefacts
- `data/processed/predictions.parquet`
- `reports/tables/headline_metrics.csv`
- `reports/tables/metrics_by_{airport,season,severity}.csv`
- `reports/figures/*.png`

---

## Phase 9 — SHAP analysis & interpretability (1 day)

### 9.1 Compute SHAP
- Load `lgbm_L1L2L3.joblib`.
- `explainer = shap.TreeExplainer(model)`.
- `shap_values = explainer.shap_values(test_df[features])` (use a sample of ~10 000 rows if memory is tight).

### 9.2 Global plots
- `shap.summary_plot(shap_values, test_df[features], plot_type='bar')` → `reports/figures/shap_global_bar.png`
- `shap.summary_plot(shap_values, test_df[features])` (beeswarm) → `reports/figures/shap_global_beeswarm.png`

### 9.3 Per-airport SHAP
- Group SHAP values by airport, take mean(|shap|) per feature.
- Save `reports/tables/shap_per_airport.csv`.
- For 3 hub airports (e.g. EDDF, EHAM, LFPG) and 3 spoke airports (smaller members of your top-N), produce per-airport SHAP bar plots.
- The expectation from the proposal: hubs should weight `upstream_delay_exposure`, `pagerank`, weighted in-degree more heavily than spokes. Write down what you actually find — null findings are valuable.

### ✅ Verification (Phase 9)
- Top 5 globally important features are plausible (lag/rolling delay features should dominate; weather and network in the next tier).
- SHAP value sign for `wind_speed_max` is positive (more wind → more delay) on average. If negative, dig in.

### 📦 Artefacts
- `reports/figures/shap_*.png`
- `reports/tables/shap_per_airport.csv`

---

## Phase 10 — Case studies (½–1 day)

### 10.1 Pick 2–3 high-impact weeks in 2025
- Compute system-wide daily total delay (sum across airports) for 2025.
- Sort descending. Pick 2–3 spikes that look like real events (storms, strikes). One of them should be **driven by a single hub** so you can show the network feature lighting up.

### 10.2 For each case study
- Plot actual vs predicted delay for the affected airports across the week (one subplot per airport).
- Plot SHAP attributions for the affected airport-days (waterfall or force plot).
- Show the upstream/downstream network around the affected hub for that week.

### 10.3 Write a one-paragraph caption per case study, ready for the report.

### ✅ Verification (Phase 10)
- Each case study folder has 3 figures + 1 caption text file.
- For at least one case study, the LightGBM L1+L2+L3 prediction is visibly closer to the actual than the L1 prediction — that's the headline narrative for the report.

### 📦 Artefacts
- `reports/figures/case_study_{1,2,3}/*.png`
- `reports/figures/case_study_{1,2,3}/caption.txt`

---

## Phase 11 — Wrap-up & handoff (½ day)

### 11.1 README
Document for your teammates:
- How to install the env
- Order of scripts to run (`python -m src.download_eurocontrol && python -m src.build_l1_history && ...`)
- Where every artefact lives
- Known caveats (any airports dropped, any imputed weather, etc.)

### 11.2 Reproducibility check
- From a clean clone, run the full pipeline end-to-end. It should regenerate everything in `data/processed/`, `models/`, `reports/`.
- If anything depends on a manual step, **fix that** before declaring done.

### 11.3 Push & tag
- `git add -A && git commit -m "complete delay prediction pipeline" && git tag v1.0`.

---

## Definition of Done — what should exist when you finish

When you complete this plan, the following must all be true:

### Data
- [ ] `data/raw/` contains EUROCONTROL CSVs, OPDI monthly parquets, Meteostat per-airport parquets, plus `_manifest.csv`.
- [ ] `data/processed/airport_list.csv` (40 ICAO codes with lat/lon).
- [ ] `data/processed/l1_features.parquet`
- [ ] `data/processed/l2_features.parquet`
- [ ] `data/processed/l3_features.parquet`
- [ ] `data/processed/train.parquet` and `data/processed/test.parquet`
- [ ] `data/processed/feature_columns.json`
- [ ] `data/processed/predictions.parquet`

### Models
- [ ] `models/baseline_*.{joblib,parquet}`
- [ ] `models/ridge_{L1,L1L2,L1L2L3}.joblib`
- [ ] `models/lgbm_{L1,L1L2,L1L2L3}.joblib`
- [ ] `models/lgbm_cls_{L1,L1L2,L1L2L3}.joblib` (optional but recommended)
- [ ] `models/cv_scores.csv`

### Reports
- [ ] `reports/tables/headline_metrics.csv` — the master 10-row table
- [ ] `reports/tables/metrics_by_airport.csv`
- [ ] `reports/tables/metrics_by_season.csv`
- [ ] `reports/tables/metrics_by_severity.csv`
- [ ] `reports/tables/shap_per_airport.csv`
- [ ] `reports/figures/headline_mae_bar.png`
- [ ] `reports/figures/calibration_curve.png`
- [ ] `reports/figures/shap_global_bar.png`
- [ ] `reports/figures/shap_global_beeswarm.png`
- [ ] `reports/figures/case_study_{1,2,3}/` (3 sub-folders, each with 3 figures + caption)

### Code
- [ ] Every script in `src/` runs from a clean checkout via `python -m src.<name>`.
- [ ] `README.md` lists the run order and a one-liner per script.
- [ ] `pyproject.toml` (or `requirements.txt` + lock) pins all versions.

### Headline result you should be able to state in 1 sentence
> "On the 2025 hold-out, our LightGBM L1+L2+L3 model achieved MAE = X.XX minutes / R² = 0.YY at the airport-day level, beating the naive 7-day-mean baseline by Z%, with weather adding A% of that gain and network features adding a further B%."

If you can fill in those numbers from `headline_metrics.csv`, the project is done.

---

## Estimated total effort

| Phase | Effort |
|------|------|
| 0 — setup | ½ day |
| 1 — download | 1–2 days |
| 2 — airport list | ½ day |
| 3 — L1 features | 1 day |
| 4 — L2 features | 1 day |
| 5 — L3 features | 2 days |
| 6 — master dataset | ½ day |
| 7 — modelling | 2–3 days |
| 8 — evaluation | 1 day |
| 9 — SHAP | 1 day |
| 10 — case studies | ½–1 day |
| 11 — wrap-up | ½ day |
| **Total** | **~11–14 working days** |

Build the pipeline end-to-end on a tiny subset (5 airports, 2 months) **before** scaling up — that catches 80% of the bugs in 10% of the runtime.

---

## Top risks & how to defuse them

1. **OPDI download size or unavailability.** Mitigation: build & validate L1+L2 first; L3 is additive. If OPDI breaks, you still have a publishable L1+L2 model.
2. **Look-ahead leakage in lag/rolling features.** The single most likely correctness bug. Verify by hand on Phase 3 *before* running models. If LightGBM's L1 R² is suspiciously high (>0.9), you almost certainly have leakage.
3. **Weather station gaps.** Drop airports above 20% missing; document drops.
4. **Network feature alignment.** Off-by-one days are easy. Test the upstream-exposure formula on 5 airports by hand.
5. **CV vs test mismatch.** Always verify that test-set MAE is in the ballpark of CV MAE. A large gap signals temporal drift or leakage.
6. **Compute budget.** If LightGBM training is slow, reduce `n_estimators`, raise `min_child_samples`, sample 50% of rows during CV.
