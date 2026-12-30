import pandas as pd
import streamlit as st

from components import states
from utils import charts, data_loader as dl
from utils.context import Context


def render(ctx: Context) -> None:
    f = ctx.filters
    city = f.city if f.city != "Toutes" else st.selectbox("Ville à afficher",
                                                          sorted(ctx.preds.city.unique()))
    d = ctx.selection[ctx.selection.city == city].sort_values("target_time")
    if d.empty:
        return states.empty()
    states.table(pd.DataFrame([{"model": m, **dl.metrics(d.y_true, d[m])} for m in f.models]), best=True)
    st.caption("Métriques recalculées sur la ville et la période affichées.")
    # réindexation horaire : les trous restent visibles
    s = (d.drop_duplicates("target_time").set_index("target_time")[["y_true", *f.models]]
         .asfreq("h").rename(columns={"y_true": "Observé"}))
    states.chart(charts.timeseries(s, "PM2.5 (µg/m³)", slider=True), f"{city} : observé et prédit",
                 "Faites glisser le curseur pour zoomer ; cliquez la légende pour masquer.", "series")
    res = s[f.models].sub(s["Observé"], axis=0)
    states.chart(charts.timeseries(res, "Résidu (µg/m³)"), "Résidus dans le temps",
                 "Prédiction moins observation : positif = surestimation.", "residuals")
    long = res.melt(var_name="model", value_name="residual").dropna()
    states.chart(charts.histogram(long), "Distribution des erreurs",
                 "Une distribution étroite et centrée sur 0 est préférable.", "hist")
