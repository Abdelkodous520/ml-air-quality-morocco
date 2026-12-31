"""Chargement validé et mis en cache des CSV produits par Scripts/."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

DATA = Path(os.environ.get("AQ_DATA_DIR") or Path(__file__).resolve().parents[2] / "Data")
FOLDERS = {"Standard": "temporal_long_results", "LOCO": "temporal_long_loco"}
MODELS = ["Persistence", "LinearRegression", "RandomForest", "XGBoost"]
SCORES = ["MAE", "RMSE", "R2"]
# Coordonnées de Scripts/download_city_pollution_weather.py
COORDS = {"Casablanca": (33.5731, -7.5898), "Marrakech": (31.6295, -7.9811),
          "Fes": (34.0331, -5.0003), "Tangier": (35.7595, -5.8340)}
REQUIRED = {
    "predictions": ["city", "datetime_local", "horizon_h", "fold", "y_true", "threshold", *MODELS],
    "comparison": ["horizon_h", "fold", "model", *SCORES, "f1_exceed"],
    "by_group": ["horizon_h", "city", "model", *SCORES],
    "loco": ["horizon_h", "held_out", "variant", "model", *SCORES],
    "forecasts": ["city", "input_time", "forecast_time", "horizon_h", "model",
                  "predicted_pm2_5_ug_m3"],
    "lstm": ["horizon_h", "model", *SCORES],
}


class DataError(Exception):
    """Fichier absent, vide, illisible ou incomplet (message destiné à l'utilisateur)."""


@st.cache_data(show_spinner="Chargement des données…")
def _read(path: str, mtime: float, kind: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataError(f"Fichier vide ou illisible : {path}") from exc
    missing = [c for c in REQUIRED[kind] if c not in df.columns]
    if missing:
        raise DataError(f"Colonnes manquantes dans {path} : {', '.join(missing)}")
    if df.empty:
        raise DataError(f"Le fichier ne contient aucune ligne : {path}")
    if "fold" in df:
        df["fold"] = df["fold"].astype(str)
    if kind == "predictions":
        df["datetime_local"] = pd.to_datetime(df["datetime_local"], errors="coerce")
        if df["datetime_local"].isna().any():
            raise DataError(f"Dates invalides dans la colonne datetime_local : {path}")
        # datetime_local = instant d'émission ; y_true est observé h heures après
        df["target_time"] = df["datetime_local"] + pd.to_timedelta(df["horizon_h"], unit="h")
    return df


def _load_path(path: Path, kind: str) -> pd.DataFrame:
    if not path.is_file():
        raise DataError(f"Fichier absent : {path}")
    return _read(str(path), path.stat().st_mtime, kind)


def load(mode: str, name: str) -> pd.DataFrame:
    return _load_path(DATA / FOLDERS[mode] / f"temporal_v2_{name}.csv", name)


def load_lstm() -> pd.DataFrame | None:
    path = DATA / "temporal_lstm_comparison.csv"
    return _load_path(path, "lstm") if path.is_file() else None


def load_forecasts() -> pd.DataFrame | None:
    """Prévisions écrites par Scripts/predict_air_quality.py, si le fichier existe."""
    path = DATA / "air_quality_forecasts.csv"
    if not path.is_file():
        return None
    df = _load_path(path, "forecasts")
    return df.assign(input_time=pd.to_datetime(df.input_time), forecast_time=pd.to_datetime(df.forecast_time))


def modes_identical(name: str) -> bool:
    """Vrai si les CSV `name` des deux modes contiennent les mêmes valeurs."""
    try:
        a, b = load("Standard", name), load("LOCO", name)
    except DataError:
        return False
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    num = a.select_dtypes("number").columns
    other = a.columns.difference(num)
    return bool(np.allclose(a[num], b[num], equal_nan=True) and a[other].equals(b[other]))


def metrics(y, p) -> dict:
    ok = ~(np.isnan(y) | np.isnan(p))
    y, p = np.asarray(y)[ok], np.asarray(p)[ok]
    if not len(y):
        return dict.fromkeys(SCORES, np.nan)
    e = p - y
    var = float(((y - y.mean()) ** 2).sum())
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "R2": 1 - float((e ** 2).sum()) / var if var else np.nan}
