"""Build a weather feature file from Open-Meteo's historical forecast archive.

This is the matching weather source for models that will use Open-Meteo
Forecast API weather at inference time. The existing ERA5 dataset is preserved.
"""

from __future__ import annotations

import argparse
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

import download_city_pollution_weather as downloader
import train_temporal_models as temporal


ARCHIVE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
KEYS = ["city", "datetime_local"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=temporal.DEFAULT_INPUT)
    parser.add_argument(
        "--output", type=Path,
        default=temporal.PROJECT_DIR / "Data" / "morocco_city_pollution_weather_forecast.csv",
    )
    parser.add_argument("--chunk-days", type=int, default=90)
    parser.add_argument("--pause", type=float, default=0.5)
    return parser.parse_args()


def date_chunks(start: date, end: date, days: int):
    current = start
    while current <= end:
        chunk_end = min(end, current + timedelta(days=days - 1))
        yield current, chunk_end
        current = chunk_end + timedelta(days=1)


def fetch_city(city: str, lat: float, lon: float, start: date, end: date,
               weather: list[str], chunk_days: int, pause: float) -> pd.DataFrame:
    records = []
    chunks = list(date_chunks(start, end, chunk_days))
    for number, (chunk_start, chunk_end) in enumerate(chunks, start=1):
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": chunk_start.isoformat(),
            "end_date": chunk_end.isoformat(),
            "hourly": ",".join(weather),
            "timezone": "UTC",
            "timeformat": "iso8601",
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh",
            "precipitation_unit": "mm",
        }
        payload = downloader.get_json(downloader.url_for(ARCHIVE_URL, params))
        hourly = payload.get("hourly", {})
        if not hourly.get("time"):
            raise RuntimeError(f"Historical forecast API returned no hours for {city} {chunk_start}..{chunk_end}.")
        block = pd.DataFrame({"datetime_local": pd.to_datetime(hourly["time"], utc=True).tz_localize(None)})
        block.insert(0, "city", city)
        for column in weather:
            values = hourly.get(column)
            if values is None or len(values) != len(block):
                raise RuntimeError(f"API response is missing or misaligned for {city}: {column}.")
            block[column] = values
        records.append(block)
        print(f"{city}: downloaded {number}/{len(chunks)} ({chunk_start}..{chunk_end})", flush=True)
        if pause > 0 and number < len(chunks):
            time.sleep(pause)
    return pd.concat(records, ignore_index=True)


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")
    if args.chunk_days < 1:
        raise ValueError("--chunk-days must be at least 1")
    if args.pause < 0:
        raise ValueError("--pause must be zero or greater")

    raw = pd.read_csv(args.input, low_memory=False)
    required = {"city", "datetime_local"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Input CSV is missing columns: {', '.join(missing)}")
    raw["datetime_local"] = pd.to_datetime(raw["datetime_local"], errors="coerce", utc=True).dt.tz_localize(None)
    raw = raw.dropna(subset=["city", "datetime_local"])
    start = raw["datetime_local"].min().date()
    end = raw["datetime_local"].max().date()
    weather = [column for column in temporal.WEATHER_FEATURES if column in raw.columns]
    if not weather:
        raise ValueError("No supported weather columns found in the input CSV.")

    city_frames = []
    cities = sorted(raw["city"].astype(str).unique())
    for city in cities:
        if city not in downloader.CITIES:
            raise ValueError(f"No coordinates configured for city '{city}'.")
        latitude, longitude = downloader.CITIES[city]
        city_frames.append(fetch_city(city, latitude, longitude, start, end, weather,
                                      args.chunk_days, args.pause))
    archive = pd.concat(city_frames, ignore_index=True)
    archive = archive.drop_duplicates(KEYS, keep="last").sort_values(KEYS)

    # Replace ERA5 columns entirely in this derived file. Missing archive values
    # must remain missing rather than silently mixing forecast and ERA5 sources.
    base = raw.drop(columns=[*weather], errors="ignore")
    result = base.merge(archive, on=KEYS, how="left", validate="one_to_one")
    result = result.sort_values(KEYS).reset_index(drop=True)
    missing_by_column = result[weather].isna().sum().to_dict()
    print(f"Rows: {len(result):,}; forecast-archive missing values: {missing_by_column}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved forecast-weather training CSV: {args.output}")


if __name__ == "__main__":
    main()
