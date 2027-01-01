"""Prévision en direct : données récentes Open-Meteo, puis modèles du bundle.

Rien n'est écrit sur le disque : le CSV d'entraînement reste intact.
La préparation des variables réutilise les fonctions de Scripts/ (aucun algorithme modifié).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "Scripts"))

import download_city_pollution_weather as downloader  # noqa: E402
import train_temporal_models as temporal  # noqa: E402

BUNDLE = ROOT / "Data" / "final_models" / "selected_temporal_models.joblib"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HISTORY_DAYS = 10  # les modèles regardent jusqu'à 168 h (7 jours) en arrière


@st.cache_resource(show_spinner="Chargement des modèles…")
def load_bundle(mtime: float) -> dict:
    return joblib.load(BUNDLE)


def current_hour(utc_offset_seconds: int) -> pd.Timestamp:
    """Heure pleine actuelle, dans le fuseau des horodatages renvoyés par l'API."""
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    return (now + pd.Timedelta(seconds=utc_offset_seconds)).floor("h")


@st.cache_data(ttl=600, show_spinner="Téléchargement des données récentes…")
def fetch_recent() -> tuple[pd.DataFrame, int]:
    """Pollution (CAMS) et météo récentes des 4 villes, jusqu'à l'heure actuelle."""
    rows, offset = [], 0
    for city, (lat, lon) in downloader.CITIES.items():
        # Même fuseau que le script de téléchargement des données d'entraînement
        place = {"latitude": lat, "longitude": lon, "timezone": downloader.TIMEZONE}
        air = downloader.get_json(downloader.url_for(downloader.AIR_QUALITY_URL, {
            **place, "hourly": ",".join(downloader.POLLUTION_VARS), "domains": "cams_global",
            "past_days": HISTORY_DAYS, "forecast_days": 1}), retries=1)
        weather = downloader.get_json(downloader.url_for(FORECAST_URL, {
            **place, "hourly": ",".join(downloader.WEATHER_VARS),
            "past_days": HISTORY_DAYS, "forecast_days": 1}), retries=1)
        offset = int(air.get("utc_offset_seconds", 0))
        rows += downloader.build_rows(city, lat, lon, air["hourly"], weather["hourly"])
    data = pd.DataFrame(rows)
    # L'API renvoie aussi les heures à venir de la journée : on les retire.
    data = data[pd.to_datetime(data["datetime_local"]) <= current_hour(offset)]
    return data, offset


def predict(bundle: dict, raw: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par ville et horizon, à partir de la dernière heure disponible."""
    target, group, time_col = bundle["target"], bundle["group"], bundle["datetime"]
    weather = list(bundle["weather_columns"])
    extras = list(bundle["extra_features"])
    args = SimpleNamespace(group=group, datetime=time_col, target=target)
    data = temporal.prepare_hourly(raw, args, list(dict.fromkeys([target, *weather, *extras])))
    data, features, _, _ = temporal.build_base_features(data, args, extras)

    out = []
    for city, rows in data.groupby(group, sort=True):
        # Dernière heure où le PM2.5 et toute la météo sont connus
        ready = rows.dropna(subset=[target, *weather])
        if ready.empty:
            continue
        origin = ready.iloc[-1]
        for horizon, entry in bundle["models"].items():
            expected = entry["feature_columns"]
            absent = [c for c in expected if c not in features]
            unknown = [c for c in absent if not c.startswith(f"{group}_")]
            if unknown:
                raise ValueError("Variables absentes des données récentes : " + ", ".join(unknown))
            x = origin.reindex(expected).to_frame().T
            x[absent] = 0
            x = x[expected].apply(pd.to_numeric, errors="coerce").astype(float)
            value = max(0.0, float(entry["estimator"].predict(x)[0]))
            out.append({"city": city, "horizon_h": int(horizon), "model": entry["model_name"],
                        "input_time": origin[time_col],
                        "forecast_time": origin[time_col] + pd.Timedelta(hours=int(horizon)),
                        "current_pm2_5": float(origin[target]),
                        "predicted_pm2_5_ug_m3": value})
    return pd.DataFrame(out).sort_values(["city", "horizon_h"]) if out else pd.DataFrame()
