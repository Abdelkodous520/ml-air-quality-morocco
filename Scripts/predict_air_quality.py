"""Create +1 h, +6 h and +24 h PM2.5 forecasts from the saved final bundle."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

import train_temporal_models as temporal
import download_city_pollution_weather as downloader


DEFAULT_BUNDLE = temporal.PROJECT_DIR / "Data" / "final_models" / "selected_temporal_models.joblib"
DEFAULT_OUTPUT = temporal.PROJECT_DIR / "Data" / "air_quality_forecasts.csv"
FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=temporal.DEFAULT_INPUT)
    parser.add_argument("--model-file", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def fetch_weather_at(city: str, when: pd.Timestamp, columns: list[str]) -> dict[str, float]:
    """Fetch current/forecast-model weather at the requested UTC hour."""
    if city not in downloader.CITIES:
        raise ValueError(f"No coordinates configured for city '{city}'.")
    latitude, longitude = downloader.CITIES[city]
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(columns),
        "timezone": "UTC",
        "timeformat": "iso8601",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
        "past_days": 2,
        "forecast_days": 1,
    }
    payload = downloader.get_json(downloader.url_for(FORECAST_API_URL, params))
    hourly = payload.get("hourly", {})
    times = pd.to_datetime(hourly.get("time", []), utc=True).tz_localize(None)
    requested = pd.Timestamp(when)
    if requested.tzinfo is not None:
        requested = requested.tz_localize(None)
    matches = np.flatnonzero(times == requested)
    if len(matches) != 1:
        raise RuntimeError(
            f"Forecast API did not return {requested} UTC for {city}. "
            "Refresh the pollution CSV and retry when the hour is within the API window."
        )
    i = int(matches[0])
    weather = {}
    for column in columns:
        values = hourly.get(column)
        value = values[i] if values is not None and i < len(values) else None
        if value is None or pd.isna(value):
            raise RuntimeError(f"Forecast API returned no {column} for {city} at {requested} UTC.")
        weather[column] = float(value)
    return weather


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")
    if not args.model_file.exists():
        raise FileNotFoundError(
            f"Model bundle not found: {args.model_file}. Run Scripts/train_final_models.py first."
        )

    bundle = joblib.load(args.model_file)
    target, group, datetime_col = bundle["target"], bundle["group"], bundle["datetime"]
    raw = pd.read_csv(args.input, low_memory=False)
    required = {target, group, datetime_col, *bundle["weather_columns"]}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {', '.join(missing)}")

    weather_columns = list(bundle["weather_columns"])
    numeric_cols = list(dict.fromkeys([target] + weather_columns + list(bundle["extra_features"])))
    prep_args = SimpleNamespace(group=group, datetime=datetime_col, target=target)
    data = temporal.prepare_hourly(raw, prep_args, numeric_cols)

    origins: dict[str, tuple[int, pd.Timestamp, float]] = {}
    for city, city_data in data.groupby(group, sort=True):
        candidates = city_data.dropna(subset=[target])
        if candidates.empty:
            print(f"Warning: skipped {city}; no PM2.5 value is available.")
            continue
        origin = candidates.iloc[-1]
        weather = fetch_weather_at(str(city), origin[datetime_col], weather_columns)
        for column, value in weather.items():
            data.at[origin.name, column] = value
        origins[str(city)] = (int(origin.name), pd.Timestamp(origin[datetime_col]), 0.0)

    data, features, _city_cols, _future_cols = temporal.build_base_features(
        data, prep_args, bundle["extra_features"]
    )

    predictions: list[dict] = []
    for city, (origin_index, origin_time, input_age) in origins.items():
        if city not in set(data[group].astype(str)):
            continue
        origin = data.loc[origin_index]

        for horizon_key, entry in bundle["models"].items():
            expected = entry["feature_columns"]
            absent = [name for name in expected if name not in features]
            forbidden_missing = [name for name in absent if not name.startswith(f"{group}_")]
            if forbidden_missing:
                raise ValueError(
                    "Input features differ from training; missing: " + ", ".join(forbidden_missing)
                )
            x = origin.reindex(expected).to_frame().T
            for name in absent:
                x[name] = 0
            # A mixed pandas row (numeric features plus timestamp/city fields)
            # becomes object dtype when transposed; estimators require numeric columns.
            x = x[expected].apply(pd.to_numeric, errors="coerce").astype(float)
            prediction = float(entry["estimator"].predict(x)[0])
            horizon = int(horizon_key)
            predictions.append({
                group: city,
                "input_time": origin_time,
                "forecast_time": origin_time + pd.Timedelta(hours=horizon),
                "input_age_hours": input_age,
                "horizon_h": horizon,
                "model": entry["model_name"],
                "training_weather_source": bundle.get("weather_source", "unknown"),
                "inference_weather_source": "Open-Meteo Forecast API",
                "predicted_pm2_5_ug_m3": max(0.0, prediction),
            })

    if not predictions:
        raise RuntimeError("No forecasts could be produced; check that the CSV has complete weather rows.")
    result = pd.DataFrame(predictions).sort_values([group, "horizon_h"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(f"Saved forecasts: {args.output}")
    print("Weather at input_time came from the Open-Meteo Forecast API (UTC hourly values).")


if __name__ == "__main__":
    main()
