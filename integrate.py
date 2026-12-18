"""
integrate.py — Phase 2 Integration & Data Quality
Programming for Data Science 

Author: Aya Al-sughair
Student ID: 202410175

What this script does
---------------------
1. Loads the Phase 1 cleaned air-quality dataset
   (./Data/cleaned_air_quality_final.csv).
2. Loads the raw Open-Meteo JSON files (one per station), flattens the
   nested `daily` dict into a tidy DataFrame, and tags each row with its
   Station name.
3. Optionally loads a web-scraped enrichment CSV if it exists.
4. Left-merges everything onto the Phase 1 dataset on ["Station", "date"]
   with validate="m:1" (never loses Phase 1 rows, guarantees uniqueness).
5. Computes before/after data-quality statistics:
   rows, columns, missing values, missing %, duplicate rows, duplicate keys,
   and dtypes.
6. Builds the data-source documentation table.
7. Saves:
   - ./Data/final_enriched_dataset.csv
   - ./Data/final_enriched_dataset.json
   - ./Data/data_quality_before_after.csv
   - ./Data/data_sources.csv

Run:
    python integrate.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_DIR = Path("./Data")

PHASE1_PATH = DATA_DIR / "cleaned_air_quality_final.csv"

WEATHER_JSON_FILES: dict[str, Path] = {
    "Aqaba_city_station":         DATA_DIR / "weather_raw_station_aqaba_city_station.json",
    "greater_amman municipality": DATA_DIR / "weather_raw_station_greater_amman_municipality.json",
    "al-zmeileh":                 DATA_DIR / "weather_raw_station_al-zmeileh.json",
}

SCRAPED_PATH = DATA_DIR / "scraped_enrichment.csv"

OUT_FINAL_CSV  = DATA_DIR / "final_enriched_dataset.csv"
OUT_FINAL_JSON = DATA_DIR / "final_enriched_dataset.json"
OUT_QUALITY    = DATA_DIR / "data_quality_before_after.csv"
OUT_SOURCES    = DATA_DIR / "data_sources.csv"

MERGE_KEYS = ["Station", "date"]
ACCESS_DATE = date.today().isoformat()

WEATHER_RENAME: dict[str, str] = {
    "time":                        "date",
    "temperature_2m_max":          "temp_max_c",
    "temperature_2m_min":          "temp_min_c",
    "temperature_2m_mean":         "temp_mean_c",
    "relative_humidity_2m_mean":   "humidity_mean_pct",
    "precipitation_sum":           "precip_mm",
    "wind_speed_10m_max":          "wind_max_kmh",
    "wind_direction_10m_dominant": "wind_dir_deg",
}

WEATHER_COLUMNS = list(WEATHER_RENAME.values())

# ---------------------------------------------------------------------------
# Data-source documentation table (Deliverable 5)
# ---------------------------------------------------------------------------

DATA_SOURCES: list[dict[str, str]] = [
    {
        "source_name": "Air Quality — Aqaba City Station",
        "url": "https://www.aqms.gov.jo/",
        "source_type": "CSV (Phase 1 raw)",
        "date_accessed": ACCESS_DATE,
        "fields_used": "date, pm10, o3, no2, so2, co, pm25",
        "notes": "Ministry of Environment / AQMS portal",
    },
    {
        "source_name": "Air Quality — Greater Amman Municipality",
        "url": "https://www.aqms.gov.jo/",
        "source_type": "CSV (Phase 1 raw)",
        "date_accessed": ACCESS_DATE,
        "fields_used": "date, pm10, o3, no2, so2, co, pm25",
        "notes": "Same portal, Amman station",
    },
    {
        "source_name": "Air Quality — Al-Zmeileh",
        "url": "https://www.aqms.gov.jo/",
        "source_type": "CSV (Phase 1 raw)",
        "date_accessed": ACCESS_DATE,
        "fields_used": "date, pm10, o3, no2, so2, co, pm25",
        "notes": "Same portal, Al-Zmeileh station",
    },
    {
        "source_name": "Open-Meteo Historical Weather Archive — Aqaba",
        "url": "https://archive-api.open-meteo.com/v1/archive",
        "source_type": "JSON API (no key required)",
        "date_accessed": ACCESS_DATE,
        "fields_used": (
            "temperature_2m_max, temperature_2m_min, temperature_2m_mean, "
            "relative_humidity_2m_mean, precipitation_sum, "
            "wind_speed_10m_max, wind_direction_10m_dominant"
        ),
        "notes": "Daily historical weather for Aqaba station coordinates",
    },
    {
        "source_name": "Open-Meteo Historical Weather Archive — Greater Amman Municipality",
        "url": "https://archive-api.open-meteo.com/v1/archive",
        "source_type": "JSON API (no key required)",
        "date_accessed": ACCESS_DATE,
        "fields_used": (
            "temperature_2m_max, temperature_2m_min, temperature_2m_mean, "
            "relative_humidity_2m_mean, precipitation_sum, "
            "wind_speed_10m_max, wind_direction_10m_dominant"
        ),
        "notes": "Daily historical weather for Amman station coordinates",
    },
    {
        "source_name": "Open-Meteo Historical Weather Archive — Al-Zmeileh",
        "url": "https://archive-api.open-meteo.com/v1/archive",
        "source_type": "JSON API (no key required)",
        "date_accessed": ACCESS_DATE,
        "fields_used": (
            "temperature_2m_max, temperature_2m_min, temperature_2m_mean, "
            "relative_humidity_2m_mean, precipitation_sum, "
            "wind_speed_10m_max, wind_direction_10m_dominant"
        ),
        "notes": "Daily historical weather for Al-Zmeileh station coordinates",
    },
    {
        "source_name": "Web-scraped enrichment",
        "url": "https://example.com/scraped-page",
        "source_type": "HTML (BeautifulSoup/Scrapy)",
        "date_accessed": ACCESS_DATE,
        "fields_used": "<fill in the scraped fields>",
        "notes": "Respects robots.txt + rate limit (see scraper.py)",
    },
]


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_phase1(path: Path) -> pd.DataFrame:
    """
    Load the Phase 1 cleaned dataset and normalise the date column.

    Author: Aya Al-sughair
    Student ID: 202410175

    Reads cleaned_air_quality_final.csv (output of Phase 1) and ensures
    the `date` column is parsed as datetime.
    """
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def flatten_weather_json(raw: dict[str, Any], station: str) -> pd.DataFrame:
    """
    Flatten one Open-Meteo response into a tidy DataFrame.

    Author: Aya Al-sughair
    Student ID: 202410175

    The API returns:
        raw["daily"] = {
            "time": [...],
            "temperature_2m_max": [...],
            ...
        }
    All lists are parallel (same length, same order), so we can build
    the frame with a simple dict comprehension. We also verify the
    parallel-list invariant and raise if it is violated.

    Parameters
    ----------
    raw : dict
        The JSON response from Open-Meteo Archive API.
    station : str
        Station name to tag every row with (must match the Phase 1
        Station column exactly).

    Returns
    -------
    pd.DataFrame
        Tidy frame with columns: Station, date, temp_max_c, temp_min_c,
        temp_mean_c, humidity_mean_pct, precip_mm, wind_max_kmh,
        wind_dir_deg.
    """
    daily = raw["daily"]

    lengths = {k: len(v) for k, v in daily.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Inconsistent daily list lengths for {station}: {lengths}")

    df = pd.DataFrame(daily)
    df = df.rename(columns=WEATHER_RENAME)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["Station"] = station

    keep = ["Station", "date"] + [c for c in WEATHER_COLUMNS if c != "date"]
    return df[keep]


def load_weather_frame(files: dict[str, Path]) -> pd.DataFrame:
    """
    Load all per-station JSON files and stack them into one frame.

    Author: Aya Al-sughair
    Student ID: 202410175

    Iterates over WEATHER_JSON_FILES, reads each JSON, flattens it via
    flatten_weather_json(), and concatenates all station frames
    vertically. Missing files are skipped with a warning.
    """
    frames: list[pd.DataFrame] = []
    for station, path in files.items():
        if not path.exists():
            print(f"[warn] missing weather JSON: {path} — skipping {station}")
            continue
        with path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        frames.append(flatten_weather_json(raw, station))
        print(f"[ok] loaded {station}: {frames[-1].shape}")

    if not frames:
        raise FileNotFoundError(
            "No weather JSON files found. Check WEATHER_JSON_FILES paths."
        )

    return pd.concat(frames, ignore_index=True)


def load_scraped(path: Path) -> pd.DataFrame | None:
    """
    Load the scraped enrichment if it exists; otherwise return None.

    Author: Aya Al-sughair
    Student ID: 202410175

    Keeping this optional lets the pipeline run even while the scraper
    is still being built. When scraped_enrichment.csv appears in ./Data/,
    it will be picked up automatically on the next run.
    """
    if not path.exists():
        print(f"[warn] scraped file not found at {path} — skipping scrape merge")
        return None
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Quality stats + merge
# ---------------------------------------------------------------------------

def quality_stats(df: pd.DataFrame, label: str) -> dict[str, Any]:
    """
    Compute the before/after quality metrics required by the rubric.

    Author: Aya Al-sughair
    Student ID: 202410175

    Returns a dict with:
        stage            : human-readable label ("before" / "after")
        rows             : number of rows
        columns          : number of columns
        missing_values   : total count of NaN cells
        missing_pct      : mean missing fraction across all cells (%)
        duplicate_rows   : fully duplicated rows
        duplicate_keys   : duplicated (Station, date) pairs
        dtypes           : JSON string of {column: dtype}
    """
    return {
        "stage":            label,
        "rows":             len(df),
        "columns":          df.shape[1],
        "missing_values":   int(df.isna().sum().sum()),
        "missing_pct":      round(float(df.isna().mean().mean() * 100), 2),
        "duplicate_rows":   int(df.duplicated().sum()),
        "duplicate_keys":   int(
            df.duplicated(subset=MERGE_KEYS).sum()
            if all(k in df.columns for k in MERGE_KEYS)
            else -1
        ),
        "dtypes":           json.dumps({c: str(t) for c, t in df.dtypes.items()}),
    }


def merge_enrichments(
    phase1: pd.DataFrame,
    weather: pd.DataFrame,
    scraped: pd.DataFrame | None,
) -> pd.DataFrame:
    """
    Left-join the weather and scraped frames onto the Phase 1 dataset.

    Author: Aya Al-sughair
    Student ID: 202410175

    Left join guarantees we never lose Phase 1 rows.
    validate='m:1' guarantees the right-hand key is unique.
    Overlapping non-key columns from the scraped frame are dropped
    before merging to avoid duplicate column names.
    """
    merged = phase1.merge(
        weather,
        on=MERGE_KEYS,
        how="left",
        validate="m:1",
        suffixes=("", "_weather"),
    )

    if scraped is not None:
        overlap = (set(scraped.columns) & set(merged.columns)) - set(MERGE_KEYS)
        scraped = scraped.drop(columns=list(overlap), errors="ignore")
        merged = merged.merge(
            scraped,
            on=MERGE_KEYS,
            how="left",
            validate="m:1",
            suffixes=("", "_scraped"),
        )

    return merged


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Orchestrate the full Phase 2 integration pipeline.

    Author: Aya Al-sughair
    Student ID: 202410175

    Steps:
        1. Load Phase 1 dataset.
        2. Load all weather JSON files and flatten them.
        3. Optionally load the scraped enrichment.
        4. Compute 'before' quality stats.
        5. Merge everything with left join + validate='m:1'.
        6. Compute 'after' quality stats.
        7. Save data-quality table, source-documentation table,
           and final dataset (CSV + JSON).
        8. Run sanity asserts (row count preserved, no duplicate keys).
    """
    print("=" * 70)
    print("Phase 2 - Integration & Data Quality")
    print("=" * 70)

    # 1. Load
    phase1  = load_phase1(PHASE1_PATH)
    weather = load_weather_frame(WEATHER_JSON_FILES)
    scraped = load_scraped(SCRAPED_PATH)

    print(f"\nPhase 1 shape : {phase1.shape}")
    print(f"Weather shape : {weather.shape}")
    print(f"Scraped shape : {scraped.shape if scraped is not None else 'N/A'}")

    # 2. Before stats (Phase 1 baseline)
    before = quality_stats(phase1, "before (Phase 1 cleaned)")

    # 3. Merge
    final = merge_enrichments(phase1, weather, scraped)

    # 4. After stats
    after = quality_stats(final, "after (Phase 1 + API + scrape)")

    # 5. Data-quality table (Deliverable 4)
    quality_df = pd.DataFrame([before, after])
    quality_df.to_csv(OUT_QUALITY, index=False)
    print("\n--- Data-quality before/after ---")
    print(quality_df.to_string(index=False))

    # 6. Data-source documentation table (Deliverable 5)
    sources_df = pd.DataFrame(DATA_SOURCES)
    sources_df.to_csv(OUT_SOURCES, index=False)
    print(f"\nData-source table written to {OUT_SOURCES}")

    # 7. Save final dataset
    final.to_csv(OUT_FINAL_CSV, index=False)
    final.to_json(OUT_FINAL_JSON, orient="records", date_format="iso")
    print(f"\nFinal dataset saved: {OUT_FINAL_CSV}  shape={final.shape}")
    print(f"JSON copy saved    : {OUT_FINAL_JSON}")

    # 8. Sanity checks
    assert len(final) == len(phase1), "Row count changed — check merge keys!"
    assert final.duplicated(subset=MERGE_KEYS).sum() == 0, "Duplicate keys after merge!"

    new_cols = sorted(set(final.columns) - set(phase1.columns))
    print("\n[DONE] Integration complete.")
    print(f"  New columns added ({len(new_cols)}): {new_cols}")


if __name__ == "__main__":
    main()