"""Download OPDI v0.0.2 monthly flight list Parquet files.

Covers TRAIN_START..TEST_END (currently 2022-01 .. 2026-01 = 49 months).
Idempotent: files already on disk are skipped.
Retries transient failures a handful of times, then aborts so the user can investigate
rather than silently producing a partial dataset.
"""
from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path

import requests
from tqdm import tqdm

from src.config import DATA_RAW, TEST_END, TRAIN_START

OPDI_DIR = DATA_RAW / "opdi"
URL_TEMPLATE = (
    "https://www.eurocontrol.int/performance/data/download/"
    "OPDI/v002/flight_list/flight_list_{yyyymm}.parquet"
)
MAX_RETRIES = 3
RETRY_SLEEP_SECONDS = 5


def months_in_window(start: dt.date, end: dt.date) -> list[str]:
    """Return YYYYMM strings for every month from `start` through `end` inclusive."""
    out: list[str] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        out.append(f"{year:04d}{month:02d}")
        month += 1
        if month == 13:
            month = 1
            year += 1
    return out


def download_file(url: str, target: Path, chunk_size: int = 1 << 16) -> None:
    """Stream `url` to `target` atomically via a .part file."""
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


def download_with_retry(url: str, target: Path) -> None:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            download_file(url, target)
            return
        except (requests.RequestException, OSError) as exc:
            if attempt == MAX_RETRIES:
                raise
            print(f"[warn] {target.name} attempt {attempt}/{MAX_RETRIES} failed: {exc}")
            time.sleep(RETRY_SLEEP_SECONDS)


def main() -> int:
    OPDI_DIR.mkdir(parents=True, exist_ok=True)
    months = months_in_window(TRAIN_START, TEST_END)
    print(f"OPDI window: {months[0]} .. {months[-1]}  ({len(months)} months)")

    to_download = []
    for yyyymm in months:
        target = OPDI_DIR / f"flight_list_{yyyymm}.parquet"
        if target.exists() and target.stat().st_size > 0:
            continue
        to_download.append((yyyymm, target))

    if not to_download:
        print("[skip] all months already on disk")
        return 0

    print(f"[plan] {len(to_download)} files to fetch")
    for yyyymm, target in to_download:
        url = URL_TEMPLATE.format(yyyymm=yyyymm)
        print(f"[get ] {target.name}")
        download_with_retry(url, target)
        size_mb = target.stat().st_size / 1e6
        print(f"[ok  ] {target.name} ({size_mb:.1f} MB)")

    print(f"[done] {len(to_download)} files downloaded, {len(months)} total on disk")
    return 0


if __name__ == "__main__":
    sys.exit(main())
