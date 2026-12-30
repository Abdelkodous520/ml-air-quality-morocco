import pandas as pd
import streamlit as st

from components import states
from components.headers import section
from utils import charts, data_loader as dl
from utils.context import Context


def render(ctx: Context) -> None:
    comp = ctx.comparison
    if comp.empty:
        return states.empty()
    states.table(comp.drop(columns=["fold", "horizon_h"]).sort_values("RMSE"), best=True)
    st.caption("Métriques globales des CSV ; les filtres ville et période ne s'y appliquent pas. "
               "Meilleure valeur surlignée.")
    for col, m in zip(st.columns(3), dl.SCORES):
        with col:
            states.chart(charts.bars(comp, "model", m, "model"), charts.LABELS[m],
                         "Plus haut = mieux" if m == "R2" else "Plus bas = mieux", f"cmp_{m}")
    states.chart(charts.radar(comp), "Profil relatif des modèles",
                 "1 = meilleur sur l'axe. MAE/RMSE : minimum / valeur ; R²/F1 : valeur / maximum.", "radar")
    lstm_section(ctx)


def lstm_section(ctx: Context) -> None:
    section("LSTM")
    try:
        lstm = dl.load_lstm()
    except dl.DataError as exc:
        return states.data_error(exc)
    if lstm is None:
        return states.empty("Lancez `python Scripts/compare_lstm.py` (PyTorch requis) pour le produire.",
                            "Aucun résultat LSTM trouvé")
    lstm = lstm[lstm.horizon_h == ctx.filters.horizon]
    if lstm.empty:
        return states.empty("Choisissez un autre horizon.", "Pas de résultat LSTM pour cet horizon")
    agg = lstm.groupby("model", as_index=False)[dl.SCORES].mean()
    states.table(agg, best=True)
    st.caption("Moyenne des plis. Comparaison indicative : les échantillons du LSTM diffèrent.")
    extra = agg[agg.model.str.contains("LSTM", case=False)]
    both = pd.concat([ctx.comparison[["model", *dl.SCORES]], extra])
    for col, m in zip(st.columns(3), dl.SCORES):
        with col:
            states.chart(charts.bars(both, "model", m, "model"), f"{m} avec LSTM",
                         charts.LABELS[m], f"lstm_{m}")
