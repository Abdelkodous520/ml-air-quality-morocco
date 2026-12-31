import numpy as np
import pandas as pd
import streamlit as st

from components import ui
from utils import data_loader as dl, theme


def hero(label: str, value: float, detail: str) -> None:
    st.markdown(f'<div class="hero"><small>{label}</small><b>{value:.1f}</b> <span>µg/m³ de PM2.5</span>'
                f'<small>{detail}</small></div>', unsafe_allow_html=True)


def render() -> None:
    ui.title("Prediction", "Choisissez une ville et un horizon.")
    preds = dl.load("Standard", "predictions")
    a, b = st.columns(2)
    city = a.selectbox("Ville", sorted(preds.city.unique()))
    with b:
        h = ui.horizon_picker("pred_h")
    live = dl.load_forecasts()
    if live is not None:
        row = live[(live.city == city) & (live.horizon_h == h)]
        if not row.empty:
            r = row.iloc[-1]
            hero(f"Prévision générée · {r.model}", r.predicted_pm2_5_ug_m3,
                 f"Pour le {r.forecast_time:%d/%m/%Y à %H:%M} UTC, à partir des données du "
                 f"{r.input_time:%d/%m à %H:%M} UTC.")
            st.caption("Fichier Data/air_quality_forecasts.csv. Vérifiez la date avant de l’utiliser.")
            st.subheader("Vérification sur le test historique")
    if live is None:
        st.info("**Rejeu historique** : prédictions réelles des modèles sur la période de test, "
                "pas une prévision pour aujourd’hui.", icon=":material/history:")

    d = preds[(preds.city == city) & (preds.horizon_h == h)].sort_values("target_time")
    best = ui.scores(h).iloc[0].model
    models = [m for m in ui.scores(h).model if m in d]
    x, y = st.columns(2)
    model = x.selectbox("Modèle", models, format_func=lambda m: theme.NAMES[m] + (" · recommandé" if m == best else ""),
                        key=f"model_{h}")
    times = d.target_time.dt
    day = y.date_input("Date visée", times.date.max(), times.date.min(), times.date.max())
    day_rows = d[times.date == day]
    if day_rows.empty:
        return st.warning("Aucune donnée à cette date.")
    hour = st.select_slider("Heure visée", list(day_rows.target_time), value=day_rows.target_time.iloc[-1],
                            format_func=lambda t: f"{t:%H:%M}", key=f"hour_{city}_{h}_{day}") \
        if len(day_rows) > 1 else day_rows.target_time.iloc[0]
    r = day_rows[day_rows.target_time == hour].iloc[0]
    value = float(r[model])
    # Fourchette empirique : quantiles des erreurs (observé - prédit) du même modèle, ville et horizon
    q_low, q_high = np.nanquantile(d.y_true - d[model], [0.05, 0.95])

    left, right = st.columns([3, 2])
    with left:
        hero(f"{theme.NAMES[model]} · {city} · +{h} h", value,
             f"Fourchette indicative 90 % : {max(value + q_low, 0):.1f} – {max(value + q_high, 0):.1f} µg/m³")
    with right:
        st.metric("Valeur CAMS constatée", f"{r.y_true:.1f} µg/m³", border=True,
                  help="Valeur modélisée de référence, non mesurée par une station.")
        st.metric("Écart de la prédiction", f"{value - r.y_true:+.1f} µg/m³", border=True)
    st.caption("La fourchette provient des erreurs passées sur le test : ce n’est pas un intervalle garanti.")

    window = d[d.target_time.between(hour - pd.Timedelta(hours=72), hour)]
    s = window.drop_duplicates("target_time").set_index("target_time")[["y_true", model]].asfreq("h")
    fig = ui.lines(s.rename(columns={"y_true": "Observé"}))
    fig.add_scatter(x=[hour], y=[value], mode="markers", showlegend=False, hoverinfo="skip",
                    marker=dict(size=11, color=theme.SERIES[model]))
    ui.chart(fig, "72 heures jusqu’à l’instant choisi", "forecast")
