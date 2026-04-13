"""Download EUROCONTROL Airport Traffic and Airport Arrival ATFM Delay CSV files.

Idempotent: files already on disk are skipped. Uses streaming + tqdm progress bars.

Sources (ANS Performance / PRU public CSV index):
  * Airport Traffic: modern yearly CSVs, one file per year (2016+).
      URL:  https://www.eurocontrol.int/performance/data/download/csv/airport_traffic_YYYY.csv
  * Airport Arrival ATFM Delay: legacy bzip2'd CSVs, one file per year (2014+).
      URL:  https://www.eurocontrol.int/performance/data/download/csv/apt_dly_YYYY.csv.bz2

The download window is 2022 through the year of TEST_END, inclusive. Both datasets
extend beyond our window; the downstream L1 build filters to TRAIN_START..TEST_END.

Quirks worth knowing (recorded in data/raw/SOURCES.md):
  * Traffic CSVs are UTF-8. Delay legacy CSVs mix encodings across years (2022-2024
    UTF-8, 2025-2026 Latin-1). The L1 reader must try both.
  * Delay FLT_DATE strings are ISO-8601 Zulu ('2022-01-01T00:00:00Z'); parse with
    `pd.to_datetime(..., utc=True).dt.tz_localize(None)`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import requests
from tqdm import tqdm

from src.config import DATA_RAW, TEST_END, TRAIN_START

EUROCONTROL_DIR = DATA_RAW / "eurocontrol"
BASE_URL = "https://www.eurocontrol.int/performance/data/download/csv"


def years_in_window() -> list[int]:
    """Return every year between TRAIN_START and TEST_END inclusive."""
    return list(range(TRAIN_START.year, TEST_END.year + 1))


def file_plan() -> list[tuple[str, str]]:
    """Return (filename, url) pairs for every file we need."""
    plan: list[tuple[str, str]] = []
    for year in years_in_window():
        plan.append((f"airport_traffic_{year}.csv", f"{BASE_URL}/airport_traffic_{year}.csv"))
        plan.append((f"apt_dly_{year}.csv.bz2", f"{BASE_URL}/apt_dly_{year}.csv.bz2"))
    return plan


def download_file(url: str, target: Path, chunk_size: int = 1 << 16) -> None:
    """Stream `url` to `target`. Atomic via `.part` rename."""
    tmp = target.with_suffix(target.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0)) or None
        with open(tmp, "wb") as fh, tqdm(
            total=total, unit="B", unit_scale=True, desc=target.name, leave=False
        ) as bar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                fh.write(chunk)
                bar.update(len(chunk))
    tmp.rename(target)


def main() -> int:
    EUROCONTROL_DIR.mkdir(parents=True, exist_ok=True)
    plan = file_plan()
    print(f"EUROCONTROL window: {TRAIN_START.year} .. {TEST_END.year}  ({len(plan)} files)")

    for filename, url in plan:
        target = EUROCONTROL_DIR / filename
        if target.exists() and target.stat().st_size > 0:
            print(f"[skip] {filename} ({target.stat().st_size / 1e6:.2f} MB)")
            continue
        print(f"[get ] {filename} <- {url}")
        download_file(url, target)
        print(f"[ok  ] {filename} ({target.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
