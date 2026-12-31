"""Exécute le vrai script de prévision quand le modèle et les données existent."""
import subprocess
import sys

import streamlit as st

from utils import data_loader as dl

ROOT = dl.DATA.parent
BUNDLE = dl.DATA / "final_models" / "selected_temporal_models.joblib"
INPUT = dl.DATA / "morocco_city_pollution_weather_hourly.csv"
OUTPUT = dl.DATA / "air_quality_forecasts.csv"


def available() -> bool:
    return BUNDLE.is_file() and INPUT.is_file()


@st.cache_data(ttl=1800, show_spinner=False)
def run(bundle_mtime: float, input_mtime: float):
    """Un calcul pour toutes les villes et tous les horizons, réutilisé 30 minutes."""
    done = subprocess.run(
        [sys.executable, str(ROOT / "Scripts" / "predict_air_quality.py"), "--input", str(INPUT),
         "--model-file", str(BUNDLE), "--output", str(OUTPUT)],
        capture_output=True, text=True, timeout=180)
    if done.returncode:
        raise RuntimeError((done.stderr.strip().splitlines() or ["échec du script"])[-1])
    return dl.load_forecasts()
