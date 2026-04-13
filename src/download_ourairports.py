"""Download the OurAirports global airports reference CSV.

One file, ~15 MB, CC0 public domain. Mirrored on GitHub Pages so the URL is stable
and the file rarely changes. Used in Phase 2.1 to join IATA codes, airport names,
ISO country codes and lat/lon onto the top-40 airports picked from EUROCONTROL
traffic data.

Source: https://davidmegginson.github.io/ourairports-data/airports.csv
Saved to: data/raw/ourairports/airports.csv

Idempotent: a non-empty file already on disk is skipped. Re-run freely.
"""
from __future__ import annotations

import sys
from pathlib import Path

import requests
from tqdm import tqdm

from src.config import DATA_RAW

OURAIRPORTS_DIR = DATA_RAW / "ourairports"
URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"
FILENAME = "airports.csv"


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


def main() -> int:
    OURAIRPORTS_DIR.mkdir(parents=True, exist_ok=True)
    target = OURAIRPORTS_DIR / FILENAME

    if target.exists() and target.stat().st_size > 0:
        print(f"[skip] {target.name} ({target.stat().st_size / 1e6:.2f} MB)")
        return 0

    print(f"[get ] {target.name} <- {URL}")
    download_file(URL, target)
    print(f"[ok  ] {target.name} ({target.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
