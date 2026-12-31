"""Pont vers Scripts/ : lecture des prévisions et régénération à la demande."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from utils import data_loader as dl

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "Data" / "final_models" / "selected_temporal_models.joblib"
HOURLY = ROOT / "Data" / "morocco_city_pollution_weather_hourly.csv"
COLUMNS = ["city", "input_time", "forecast_time", "horizon_h", "model", "predicted_pm2_5_ug_m3"]


def output_path() -> Path:
    return dl.DATA / "air_quality_forecasts.csv"


def load() -> pd.DataFrame | None:
    path = output_path()
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
        missing = [c for c in COLUMNS if c not in df.columns]
        if missing:
            raise dl.DataError(f"Colonnes manquantes dans {path} : {', '.join(missing)}")
        for c in ("input_time", "forecast_time"):
            df[c] = pd.to_datetime(df[c])
    except (ValueError, UnicodeDecodeError) as exc:  # inclut EmptyDataError et ParserError
        raise dl.DataError(f"Fichier vide ou illisible : {path}") from exc
    if df.empty:
        raise dl.DataError(f"Le fichier ne contient aucune prévision : {path}")
    return df


def can_refresh() -> bool:
    # Le script de téléchargement écrit toujours dans <projet>/Data.
    return BUNDLE.is_file() and dl.DATA.resolve() == (ROOT / "Data").resolve()


def refresh() -> None:
    """Télécharge les données récentes puis relance predict_air_quality.py."""
    steps = [["download_city_pollution_weather.py"],
             ["predict_air_quality.py", "--input", str(HOURLY)]]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for script, *args in steps:
        try:
            done = subprocess.run([sys.executable, str(ROOT / "Scripts" / script), *args], env=env,
                                  capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=600)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{script} a dépassé 10 minutes.") from exc
        if done.returncode:
            lines = (done.stderr or done.stdout).strip().splitlines()
            raise RuntimeError(f"{script} a échoué : {lines[-1] if lines else 'erreur inconnue'}")
