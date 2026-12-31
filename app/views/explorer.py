import plotly.express as px
import streamlit as st

from components import ui
from utils import data_loader as dl, theme


def render() -> None:
    ui.title("Explorer", "Comparez observations et prédictions.")
    preds = dl.load("Standard", "predictions")
    a, b, c = st.columns([2, 2, 2])
    city = a.selectbox("Ville", sorted(preds.city.unique()))
    lo, hi = preds.target_time.min().date(), preds.target_time.max().date()
    dates = b.date_input("Période", (lo, hi), lo, hi)
    with c:
        h = ui.horizon_picker("exp_h")
    if len(dates) != 2:
        return st.info("Choisissez la date de fin.")
    sel = preds[(preds.horizon_h == h) & preds.target_time.dt.date.between(*dates)]
    d = sel[sel.city == city].drop_duplicates("target_time").sort_values("target_time")
    if d.empty:
        return st.warning("Aucune donnée pour ces filtres.")
    best = ui.scores(h).iloc[0].model
    models = [m for m in dl.MODELS if m in d]
    model = st.selectbox("Modèle comparé", models, index=models.index(best),
                         format_func=lambda m: theme.NAMES[m], key=f"exp_model_{h}")
    s = d.set_index("target_time")[["y_true", model]].asfreq("h").rename(columns={"y_true": "Observé"})
    ui.chart(ui.lines(s), f"{city} : observé et prédit", "series",
             "« Observé » désigne la valeur modélisée Open-Meteo / CAMS.")
    air = sel.groupby("city", as_index=False).y_true.mean().sort_values("y_true")
    fig = px.bar(air, x="y_true", y="city", orientation="h", text_auto=".1f",
                 labels={"y_true": "PM2.5 moyen (µg/m³)", "city": ""})
    fig.update_layout(height=250, hovermode="closest")
    ui.chart(fig, "Comparaison entre les villes", "cities", "Sur la période choisie.")
    st.download_button("Exporter la sélection (CSV)", d.to_csv(index=False).encode("utf-8-sig"),
                       f"{city}_h{h}.csv", "text/csv", icon=":material/download:")
