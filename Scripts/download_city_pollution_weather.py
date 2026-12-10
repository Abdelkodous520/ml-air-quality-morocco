"""Download recent hourly weather and modeled air quality for four Moroccan cities.

Source: Open-Meteo Air Quality API (CAMS) and Historical Weather API (ERA5).
Run from any directory with Python 3.10+: python download_city_pollution_weather.py

By default the last 92 days are downloaded (the limit of the `past_days` parameter).
To build a longer history, give a start date (CAMS Global is listed from 2022-08):
    python download_city_pollution_weather.py --start-date 2023-01-01
New rows are merged into the existing CSV, so older history is never lost.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "Data" / "morocco_city_pollution_weather_hourly.csv"
PAST_DAYS = 92
WEATHER_DELAY_DAYS = 5  # ERA5 archive is not immediate; recent hours may lack weather.
CAMS_GLOBAL_FIRST_DAY = date(2022, 8, 1)  # start of the CAMS Global archive according to Open-Meteo docs
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
TIMEZONE = "Africa/Casablanca"

CITIES = {
    "Casablanca": (33.5731, -7.5898),
    "Marrakech": (31.6295, -7.9811),
    "Fes": (34.0331, -5.0003),
    "Tangier": (35.7595, -5.8340),
}

WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "shortwave_radiation",
]
POLLUTION_VARS = ["pm2_5", "pm10", "nitrogen_dioxide", "ozone", "sulphur_dioxide"]


def get_json(url: str, retries: int = 3) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "MoroccoPollutionWeatherDataset/1.0"})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.load(response)
            break
        except urllib.error.HTTPError as error:
            # Retry only rate limiting (429) and server errors (5xx); other errors are real problems.
            if error.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise
            time.sleep(5 * 3 ** attempt)
        except urllib.error.URLError:
            if attempt == retries:
                raise
            time.sleep(5 * 3 ** attempt)
    if payload.get("error"):
        raise RuntimeError(payload.get("reason", "API returned an error"))
    return payload


def url_for(base: str, params: dict) -> str:
    return f"{base}?{urllib.parse.urlencode(params)}"


def is_blank(value) -> bool:
    return value is None or str(value).strip() == ""


def merge_rows(existing_rows: list[dict], new_rows: list[dict], columns: list[str]):
    """Merge new readings, preserving filled weather values."""
    by_key: dict[tuple[str, str], dict] = {}
    existing_keys = set()
    for row in existing_rows:
        normalized = {column: row.get(column, "") for column in columns}
        key = (normalized["city"], normalized["datetime_local"])
        by_key[key] = normalized
        existing_keys.add(key)

    new_by_key: dict[tuple[str, str], dict] = {}
    for row in new_rows:
        normalized = {column: row.get(column, "") for column in columns}
        key = (normalized["city"], normalized["datetime_local"])
        new_by_key[key] = normalized

    kept = len(existing_keys - set(new_by_key))
    added = 0
    updated = 0
    for key, row in new_by_key.items():
        if key in by_key:
            previous = by_key[key]
            for column in WEATHER_VARS:
                if column in columns and is_blank(row[column]) and not is_blank(previous.get(column, "")):
                    row[column] = previous[column]
            by_key[key] = row
            updated += 1
        else:
            by_key[key] = row
            added += 1

    merged = list(by_key.values())
    merged.sort(key=lambda row: (row["city"], row["datetime_local"]))
    return merged, kept, added, updated


def build_rows(city: str, lat: float, lon: float, aq_hourly: dict, weather_hourly: dict) -> list[dict]:
    """Turn one air-quality response and one weather response into CSV rows."""
    weather_by_time = {
        timestamp: {key: values[i] for key, values in weather_hourly.items() if key != "time"}
        for i, timestamp in enumerate(weather_hourly["time"])
    }
    rows = []
    for i, timestamp in enumerate(aq_hourly["time"]):
        try:
            dt = datetime.fromisoformat(timestamp)
        except ValueError:
            dt = datetime.strptime(timestamp, "%Y-%m-%dT%H:%M")
        weather_values = weather_by_time.get(timestamp, {})
        row = {
            "city": city,
            "latitude": lat,
            "longitude": lon,
            "datetime_local": timestamp,
            "date": dt.date().isoformat(),
            "hour": dt.hour,
            "day_of_week": dt.weekday(),
            "month": dt.month,
            "pm2_5_ug_m3": aq_hourly["pm2_5"][i],
            "pm10_ug_m3": aq_hourly["pm10"][i],
            "no2_ug_m3": aq_hourly["nitrogen_dioxide"][i],
            "ozone_ug_m3": aq_hourly["ozone"][i],
            "so2_ug_m3": aq_hourly["sulphur_dioxide"][i],
        }
        row.update(weather_values)
        rows.append(row)
    return rows


def fetch_city_range(city: str, lat: float, lon: float, start: date, end: date,
                     weather_end: date, chunk_days: int, pause: float) -> list[dict]:
    """Download an explicit date range in chunks (start_date/end_date instead of past_days)."""
    rows: list[dict] = []
    current = start
    while current <= end:
        chunk_end = min(current + timedelta(days=chunk_days - 1), end)
        print(f"  {city}: {current} -> {chunk_end}")
        aq = get_json(url_for(AIR_QUALITY_URL, {
            "latitude": lat, "longitude": lon,
            "hourly": ",".join(POLLUTION_VARS),
            "start_date": current.isoformat(), "end_date": chunk_end.isoformat(),
            "timezone": TIMEZONE, "domains": "cams_global",
        }))
        weather_hourly = {"time": []}
        if current <= weather_end:
            weather_hourly = get_json(url_for(WEATHER_ARCHIVE_URL, {
                "latitude": lat, "longitude": lon,
                "start_date": current.isoformat(), "end_date": min(chunk_end, weather_end).isoformat(),
                "hourly": ",".join(WEATHER_VARS), "timezone": TIMEZONE,
            }))["hourly"]
        rows += build_rows(city, lat, lon, aq["hourly"], weather_hourly)
        current = chunk_end + timedelta(days=1)
        if current <= end:
            time.sleep(pause)
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start-date", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD",
                   help="Download from this day to yesterday using start_date/end_date. "
                        "Default: the last 92 days (past_days).")
    p.add_argument("--chunk-days", type=int, default=90,
                   help="Days per request when --start-date is used (default: 90)")
    p.add_argument("--pause", type=float, default=0.5,
                   help="Seconds to wait between requests when --start-date is used (default: 0.5)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    today = date.today()
    aq_end = today - timedelta(days=1)
    weather_end = min(aq_end, today - timedelta(days=WEATHER_DELAY_DAYS))
    if args.start_date is None:
        aq_start = today - timedelta(days=PAST_DAYS)
    else:
        aq_start = args.start_date
        if aq_start > aq_end:
            raise ValueError(f"--start-date must be before today ({today}).")
        if args.chunk_days < 1:
            raise ValueError("--chunk-days must be at least 1.")
        if aq_start < CAMS_GLOBAL_FIRST_DAY:
            print(f"Warning: CAMS Global is listed from {CAMS_GLOBAL_FIRST_DAY}; earlier dates may return empty values.")
    weather_start = aq_start
    rows: list[dict] = []

    for city, (lat, lon) in CITIES.items():
        if args.start_date is not None:
            rows += fetch_city_range(city, lat, lon, aq_start, aq_end, weather_end, args.chunk_days, args.pause)
            continue
        aq = get_json(url_for(AIR_QUALITY_URL, {
            "latitude": lat, "longitude": lon,
            "hourly": ",".join(POLLUTION_VARS),
            "past_days": PAST_DAYS, "forecast_days": 0,
            "timezone": TIMEZONE, "domains": "cams_global",
        }))
        weather = get_json(url_for(WEATHER_ARCHIVE_URL, {
            "latitude": lat, "longitude": lon,
            "start_date": weather_start.isoformat(), "end_date": weather_end.isoformat(),
            "hourly": ",".join(WEATHER_VARS), "timezone": TIMEZONE,
        }))
        rows += build_rows(city, lat, lon, aq["hourly"], weather["hourly"])

    if not rows:
        raise RuntimeError("No hourly rows returned by the APIs")
    columns = list(rows[0])

    existing_rows = []
    if OUTPUT.exists():
        with OUTPUT.open("r", newline="", encoding="utf-8-sig") as stream:
            existing_rows = list(csv.DictReader(stream))
    rows, kept, added, updated = merge_rows(existing_rows, rows, columns)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Rows kept: {kept:,}; added: {added:,}; updated: {updated:,}")
    print(f"Saved {len(rows):,} rows to {OUTPUT}")
    print(f"Pollution window: {aq_start} through {aq_end} (hourly timestamps are UTC; the column is named datetime_local)")
    print(f"Weather window: {weather_start} through {weather_end}; recent hours may be blank")


if __name__ == "__main__":
    main()