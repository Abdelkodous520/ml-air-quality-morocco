import pandas as pd
import streamlit as st

from components import states
from utils import charts, data_loader as dl
from utils.context import Context

VARIANTS = {"reference": "référence", "with_history": "avec historique", "no_history": "sans historique"}


def heat(df, index, metric, title, note, key):
    if df.empty:
        st.markdown(f"**{title}**")
        return states.empty()
    pivot = df.pivot_table(index=index, columns="model", values=metric)
    states.chart(charts.heatmap(pivot, metric), title, note, key)


def render(ctx: Context) -> None:
    f = ctx.filters
    metric = st.selectbox("Métrique", ["RMSE", "MAE", "R2"], format_func=lambda m: charts.LABELS[m])
    title = "Généralisation à une ville exclue (LOCO)"
    try:
        loco = dl.load("LOCO", "loco")
        loco = loco[loco.horizon_h == f.horizon]
        if f.city != "Toutes":
            loco = loco[loco.held_out == f.city]
        loco = loco.assign(model=loco.model + " (" + loco.variant.map(VARIANTS).fillna(loco.variant) + ")")
        heat(loco, "held_out", metric, title,
             "Référence = persistance. Le filtre « Modèles » ne s'applique pas à ce tableau.", "h_loco")
    except dl.DataError as exc:
        states.data_error(exc)

    groups = ctx.by_group if f.city == "Toutes" else ctx.by_group[ctx.by_group.city == f.city]
    heat(groups, "city", metric, f"Performance par ville ({f.mode})",
         "Validation walk-forward, villes connues à l'entraînement.", "h_city")

    d = ctx.selection.assign(month=ctx.selection.target_time.dt.strftime("%Y-%m"))
    monthly = pd.DataFrame([{"month": k, "model": m, **dl.metrics(g.y_true, g[m])}
                            for k, g in d.groupby("month") for m in f.models])
    heat(monthly, "month", metric, "Performance par mois",
         "Calculée sur les prédictions filtrées (walk-forward).", "h_month")
