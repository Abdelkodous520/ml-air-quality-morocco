"""Prévisions en direct : +1 h, +6 h et +24 h à partir de l'heure actuelle."""
import streamlit as st

from utils import realtime, theme


@st.fragment(run_every="5min")  # la section se met à jour seule tant que la page est ouverte
def render(city: str = "Toutes") -> None:
    st.subheader("Prévisions en direct")
    if not realtime.BUNDLE.is_file():
        return st.info("Modèle final absent. Lancez `py Scripts\\train_final_models.py --input "
                       "Data\\morocco_city_pollution_weather_hourly.csv`.")
    if st.button("Actualiser maintenant", icon=":material/refresh:", key="live_refresh"):
        realtime.fetch_recent.clear()
    try:
        bundle = realtime.load_bundle(realtime.BUNDLE.stat().st_mtime)
    except Exception as exc:  # modèle créé avec d'autres versions des bibliothèques
        return st.error(f"Impossible de lire le modèle ({type(exc).__name__} : {exc}). "
                        "Réentraînez-le sur ce PC avec `train_final_models.py`.")
    try:
        raw, offset = realtime.fetch_recent()
        result = realtime.predict(bundle, raw)
    except Exception as exc:  # réseau, réponse de l'API ou données incomplètes
        return st.error(f"Prévision impossible : {exc}. Vérifiez la connexion Internet puis réessayez.")
    if result.empty:
        return st.warning("Les données récentes sont incomplètes : aucune prévision.")

    now = realtime.current_hour(offset)
    zone = f"UTC{offset / 3600:+g}"
    shown = result if city == "Toutes" else result[result.city == city]
    for name, rows in shown.groupby("city"):
        first = rows.iloc[0]
        st.markdown(f"**{name}** · à {first.input_time:%H:%M} : {first.current_pm2_5:.1f} µg/m³")
        for col, r in zip(st.columns(len(rows)), rows.itertuples()):
            col.metric(f"+{r.horizon_h} h · {r.forecast_time:%d/%m à %H:%M}",
                       f"{r.predicted_pm2_5_ug_m3:.1f} µg/m³",
                       help=f"Modèle : {theme.NAMES.get(r.model, r.model)}", border=True)
    if shown.input_time.min() < now:
        st.warning(f"Données en retard : la dernière heure complète est "
                   f"{shown.input_time.min():%d/%m %H:%M} au lieu de {now:%H:%M}.")
    st.caption(f"Heure du Maroc selon l’API ({zone}). Vérification automatique toutes les 5 minutes, "
               "nouvelles données au plus toutes les 10 minutes. Les valeurs « actuelles » sont des "
               "estimations CAMS, pas des mesures de station.")
    st.download_button("Exporter ces prévisions (CSV)", shown.to_csv(index=False).encode("utf-8-sig"),
                       "previsions_en_direct.csv", "text/csv", key="live_csv")
