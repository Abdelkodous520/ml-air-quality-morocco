"""Prévisions produites par Scripts/predict_air_quality.py."""
import subprocess
import sys

import streamlit as st

from utils import data_loader as dl, theme


def render(city: str) -> None:
    st.subheader("Prévisions récentes")
    bundle = dl.DATA / "final_models" / "selected_temporal_models.joblib"
    if bundle.is_file() and st.button("Actualiser les prévisions", type="primary", icon=":material/refresh:"):
        try:
            with st.spinner("Météo récente et calcul des modèles…"):
                done = subprocess.run([sys.executable, str(dl.DATA.parent / "Scripts" / "predict_air_quality.py")],
                                      capture_output=True, text=True, timeout=240)
            if done.returncode:
                st.error("Échec : " + (done.stderr.strip().splitlines() or ["erreur inconnue"])[-1])
            else:
                st.toast("Prévisions actualisées", icon=":material/check_circle:")
        except subprocess.TimeoutExpired:
            st.error("Le calcul a dépassé 4 minutes.")
    data = dl.load_forecasts()
    rows = None if data is None else data[data.city == city].sort_values("horizon_h")
    if rows is None or rows.empty:
        return st.info("Aucune prévision générée. Lancez `train_final_models.py` puis `predict_air_quality.py`.")
    for col, r in zip(st.columns(len(rows)), rows.itertuples()):
        col.metric(f"+{r.horizon_h} h · {theme.NAMES.get(r.model, r.model)}",
                   f"{r.predicted_pm2_5_ug_m3:.1f} µg/m³", border=True)
        col.caption(f"Pour le {r.forecast_time:%d/%m/%Y %H:%M} UTC")
    first = rows.iloc[0]
    age = first.get("input_age_hours", 0)
    st.caption(f"Données d’entrée : {first.input_time:%d/%m/%Y %H:%M} UTC · retard signalé : {age:.0f} h · "
               "PM2.5 estimé par CAMS.")
    if age > 0:
        st.warning("Les données d’entrée sont en retard : ces prévisions peuvent être dépassées.")
