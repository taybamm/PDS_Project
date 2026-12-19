"""
weather_pipeline.py - Fetch daily weather from Open-Meteo and merge it with
the Phase 1 cleaned air quality dataset.

Raya Abu Zayyad-202410776
"""


from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd

from api_client import OPEN_METEO_ARCHIVE, APIFetchError, fetch_json

DATA_DIR = Path("./Data")
CLEANED_PATH = DATA_DIR / "cleaned_air_quality_final.csv"
OUTPUT_PATH = DATA_DIR / "weather_enriched.csv"

STATIONS: list[tuple[str, float, float]] = [
    ("Aqaba_city_station", 29.5320, 35.0060),
    ("greater_amman municipality", 31.9539, 35.9106),
    ("al-zmeileh", 31.9490, 35.8690),
]

DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "wind_direction_10m_dominant",
]

RENAME = {
    "time": "date",
    "temperature_2m_max": "temp_max_c",
    "temperature_2m_min": "temp_min_c",
    "temperature_2m_mean": "temp_mean_c",
    "relative_humidity_2m_mean": "humidity_mean_pct",
    "precipitation_sum": "precip_mm",
    "wind_speed_10m_max": "wind_max_kmh",
    "wind_direction_10m_dominant": "wind_dir_deg",
}


def normalize_daily_block(payload: dict, station: str) -> pd.DataFrame:
    if "daily" not in payload:
        raise ValueError(f"Payload for {station} has no 'daily' block")

    df = pd.DataFrame(payload["daily"])

    keep = ["time"] + [v for v in DAILY_VARS if v in df.columns]
    df = df[keep]
    df = df.rename(columns=RENAME)
    df["Station"] = station
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    for c in [c for c in df.columns if c not in ("date", "Station")]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def fetch_station_weather(
    station: str, lat: float, lon: float, start_date: str, end_date: str
) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(DAILY_VARS),
        "timezone": "auto",
    }

    try:
        payload = fetch_json(OPEN_METEO_ARCHIVE, params)
    except APIFetchError as exc:
        print(f"[ERROR] {station}: {exc}")
        return pd.DataFrame()

    raw_path = DATA_DIR / f"weather_raw_station_{station.replace(' ', '_')}.json"
    raw_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return normalize_daily_block(payload, station)


def build_weather_frame(
    stations: Iterable[tuple[str, float, float]], start_date: str, end_date: str
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for name, lat, lon in stations:
        print(f"Fetching {name} ...")
        frames.append(fetch_station_weather(name, lat, lon, start_date, end_date))

    frames = [f for f in frames if not f.empty]
    if not frames:
        raise RuntimeError("All station fetches failed; nothing to merge.")

    weather = pd.concat(frames, ignore_index=True)
    weather = weather.drop_duplicates(subset=["Station", "date"])
    return weather.sort_values(["Station", "date"]).reset_index(drop=True)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    air = pd.read_csv(CLEANED_PATH)
    air["date"] = pd.to_datetime(air["date"])

    start = air["date"].min().strftime("%Y-%m-%d")
    end = air["date"].max().strftime("%Y-%m-%d")

    archive_limit = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
    if end > archive_limit:
        end = archive_limit
        print(f"Capped end date to archive limit: {end}")

    print(f"Weather range: {start} -> {end}")

    weather = build_weather_frame(STATIONS, start, end)
    print(f"Weather frame shape: {weather.shape}")
    print(weather.head())
    print("Missing per column:\n", weather.isna().sum())

    merged = air.merge(weather, on=["Station", "date"], how="left", validate="m:1")

    merged.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved enriched dataset -> {OUTPUT_PATH}  shape={merged.shape}")
    new_cols = [c for c in merged.columns if c not in air.columns]
    print("New columns:", new_cols)
    print("Coverage of weather cols:\n", merged[new_cols].notna().mean().round(3))


if __name__ == "__main__":
    main()
