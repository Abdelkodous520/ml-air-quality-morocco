"""Train the selected production models on all available historical examples.

Selection from the long walk-forward evaluation:
  +1 hour: RandomForest
  +6 hours: XGBoost
  +24 hours: LinearRegression

The resulting Joblib bundle is consumed by predict_air_quality.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import joblib
import pandas as pd
import sklearn

import train_temporal_models as temporal


DEFAULT_OUTPUT_DIR = temporal.PROJECT_DIR / "Data" / "final_models"
DEFAULT_BUNDLE = DEFAULT_OUTPUT_DIR / "selected_temporal_models.joblib"
DEFAULT_SELECTION_FILE = temporal.PROJECT_DIR / "Data" / "temporal_forecast_weather_results" / "temporal_v2_comparison.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=temporal.DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--selection-file", type=Path, default=DEFAULT_SELECTION_FILE,
                        help="Walk-forward comparison CSV; best pooled MAE model is selected per horizon when present.")
    parser.add_argument("--target", default="pm2_5_ug_m3")
    parser.add_argument("--group", default="city")
    parser.add_argument("--datetime", default="datetime_local")
    parser.add_argument("--extra-features", nargs="*", default=[])
    parser.add_argument(
        "--weather-source", choices=["historical_era5", "forecast_archive"], default=None,
        help="Record the weather source used for training metadata; inferred from the input filename if omitted.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")

    raw = pd.read_csv(args.input, low_memory=False)
    weather_source = args.weather_source or (
        "forecast_archive" if "forecast" in args.input.stem.lower() else "historical_era5"
    )
    extras = temporal.detect_extra_features(raw.columns, args.target, args.extra_features)
    weather = [c for c in temporal.WEATHER_FEATURES if c in raw.columns]
    if not weather:
        raise ValueError("No supported weather columns found; the selected models were evaluated with weather.")
    numeric_cols = list(dict.fromkeys([args.target] + weather + extras))
    prep_args = SimpleNamespace(
        group=args.group,
        datetime=args.datetime,
        target=args.target,
        future_weather=False,
        require_weather=True,
    )

    data = temporal.prepare_hourly(raw, prep_args, numeric_cols)
    data, features, _city_cols, future_cols = temporal.build_base_features(data, prep_args, extras)
    available = temporal.build_models(args.seed)
    selected_models = {1: "RandomForest", 6: "XGBoost", 24: "LinearRegression"}
    selection_source = "previous long-CSV walk-forward comparison"
    if args.selection_file.exists():
        comparison = pd.read_csv(args.selection_file)
        pooled = comparison[(comparison["fold"].astype(str) == "all") & (comparison["model"] != "Persistence")]
        for horizon in selected_models:
            rows = pooled[pooled["horizon_h"] == horizon]
            if rows.empty:
                raise ValueError(f"Selection file has no pooled rows for horizon +{horizon}h: {args.selection_file}")
            selected_models[horizon] = str(rows.sort_values("MAE").iloc[0]["model"])
        selection_source = str(args.selection_file)
    print(f"Final model selection: {selected_models} (source: {selection_source})")
    missing_models = sorted(set(selected_models.values()) - set(available))
    if missing_models:
        raise RuntimeError(
            f"Selected model(s) unavailable: {', '.join(missing_models)}. "
            "Install project dependencies with python -m pip install -r requirements.txt."
        )

    fitted: dict[str, dict] = {}
    for horizon, model_name in selected_models.items():
        dataset, feature_cols = temporal.make_horizon_dataset(
            data, features, future_cols, horizon, prep_args
        )
        train = dataset.dropna(subset=[args.target])
        if train.empty:
            raise RuntimeError(f"No complete training rows for horizon +{horizon}h.")

        estimator = temporal.build_models(args.seed)[model_name]
        estimator.fit(train[feature_cols], train["y_target"])
        fitted[str(horizon)] = {
            "horizon_h": horizon,
            "model_name": model_name,
            "estimator": estimator,
            "feature_columns": feature_cols,
            "training_rows": int(len(train)),
            "training_start": str(train[args.datetime].min()),
            "training_end": str(train[args.datetime].max()),
        }
        print(
            f"+{horizon}h: {model_name}, {len(train):,} training rows, "
            f"origins {train[args.datetime].min()} -> {train[args.datetime].max()}",
            flush=True,
        )

    bundle = {
        "format_version": 1,
        "target": args.target,
        "group": args.group,
        "datetime": args.datetime,
        "weather_columns": weather,
        "extra_features": extras,
        "require_weather": True,
        "weather_source": weather_source,
        "selection_source": selection_source,
        "selection": selected_models,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "models": fitted,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output, compress=3)
    print(f"Saved final model bundle: {args.output}")


if __name__ == "__main__":
    main()
