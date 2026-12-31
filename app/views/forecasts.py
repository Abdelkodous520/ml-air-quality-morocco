from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from components import states
from utils import charts, forecasting
from utils import data_loader as dl
from utils.context import Context

SETUP = ("Créez d'abord le modèle final avec `python Scripts/train_final_models.py` "
         "(voir le README, « Prévisions dans le tableau de bord »).")


def refresh_button() -> None:
    if not forecasting.can_refresh():
        st.caption(f"Actualisation indisponible : modèle final absent. {SETUP}")
        return
    st.caption("L'actualisation appelle Open-Meteo et ajoute les données récentes au CSV horaire.")
    if st.button("Actualiser les prévisions", type="primary"):
        try:
            with st.spinner("Téléchargement des données puis calcul des prévisions…"):
                forecasting.refresh()
        except (RuntimeError, OSError) as exc:
            st.error(f"{exc}\n\nLes prévisions affichées n'ont pas été actualisées.")
        else:
            st.success("Prévisions actualisées.")


def render(ctx: Context) -> None:
    st.caption("Dernier calcul du modèle final. Seul le filtre « Ville » s'applique à cette page.")
    refresh_button()
    try:
        df = forecasting.load()
    except dl.DataError as exc:
        return st.error(str(exc))
    if df is None:
        return states.empty("Actualisez les prévisions, ou lancez "
                            "`python Scripts/predict_air_quality.py`.", "Aucune prévision enregistrée")
    if ctx.filters.city != "Toutes":
        df = df[df.city == ctx.filters.city]
    if df.empty:
        return states.empty("Choisissez une autre ville.", "Aucune prévision pour cette ville")

    # Les scripts traitent les horodatages comme de l'UTC.
    now = pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)
    df = df.sort_values(["city", "horizon_h"]).assign(
        status=lambda d: (d.forecast_time > now).map({True: "À venir", False: "Échéance passée"}))
    upcoming = int((df.status == "À venir").sum())
    if not upcoming:
        states.warn("Toutes les échéances sont passées : ces prévisions ne décrivent plus l'avenir.")
    elif upcoming < len(df):
        states.warn(f"{len(df) - upcoming} échéance(s) sur {len(df)} sont déjà passées.")
    st.caption(f"Données d'entrée les plus anciennes : {df.input_time.min():%d/%m/%Y %H:%M} (UTC).")

    plot = df.assign(model=df.horizon_h.map(lambda h: f"+{h} h"))
    fig = charts.bars(plot, "city", "predicted_pm2_5_ug_m3")
    fig.update_traces(hovertemplate="%{x}<br>%{y:.1f} µg/m³")
    fig.update_yaxes(title="PM2.5 prévu (µg/m³)")
    fig.update_layout(legend_title_text="")
    states.chart(fig, "PM2.5 prévu par ville et par horizon",
                 "Modèle retenu pour chaque horizon. Échéances passées comprises.", "forecast")
    table = df[["city", "horizon_h", "forecast_time", "status", "predicted_pm2_5_ug_m3",
                "model", "input_time"]]
    table.columns = ["Ville", "Horizon (h)", "Échéance (UTC)", "État", "PM2.5 (µg/m³)",
                     "Modèle", "Données d'entrée (UTC)"]
    st.dataframe(table.style.format({"PM2.5 (µg/m³)": "{:.1f}"}), hide_index=True, width="stretch")
    st.download_button("Exporter les prévisions (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                       "previsions_pm25.csv", "text/csv")
