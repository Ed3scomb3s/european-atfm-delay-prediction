"""Download daily weather per airport from Meteostat.

Deferred until Phase 4: this script depends on `data/processed/airport_list.csv`
which is produced by Phase 2.1. Per PROJECT_PLAN.md §1.3, only the stub lives here
during Phase 1; the implementation is filled in when L2 features are built.

When implemented, it will:
  * read airport_list.csv (ICAO, lat, lon)
  * for each airport, call Daily(Point(lat, lon), TRAIN_START, TEST_END).fetch()
  * save to data/raw/meteostat/{ICAO}.parquet (idempotent: skip existing)
"""
from __future__ import annotations


def main() -> int:
    raise NotImplementedError(
        "src.download_weather is a Phase 1 stub. Implement in Phase 4 once "
        "data/processed/airport_list.csv exists."
    )


if __name__ == "__main__":
    raise SystemExit(main())
