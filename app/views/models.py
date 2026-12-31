import pandas as pd
import plotly.express as px
import streamlit as st

from components import ui
from utils import data_loader as dl, theme
from views import method


def render() -> None:
    ui.title("Models", "Comparer les modèles et comprendre leur apprentissage.")
    results, how = st.tabs(["Résultats", "Comment le modèle apprend"])
    with results:
        comparison()
    with how:
        method.render()


def comparison() -> None:
    h = ui.horizon_picker("models_h")
    c = ui.scores(h)
    best = c.iloc[0]
    gain = best.get("MAE_skill_vs_persistence")
    why = f"RMSE le plus bas ({best.RMSE:.2f} µg/m³)"
    if best.model != "Persistence" and pd.notna(gain):
        why += f", MAE inférieure de {gain:.1%} à la persistance (répéter la dernière valeur)"
    st.success(f"**{theme.NAMES[best.model]}** est le meilleur à +{h} h : {why}.", icon=":material/trophy:")
    if h == 24:
        st.warning(f"À +24 h, la précision reste limitée (R² = {best.R2:.2f}).", icon=":material/warning:")
    table = pd.DataFrame({"Modèle": c.model.map(theme.NAMES), "Type": c.model.map(theme.TYPES),
                          "RMSE": c.RMSE, "MAE": c.MAE, "R²": c.R2})
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "RMSE": st.column_config.NumberColumn(format="%.3f", help="Erreur, grosses erreurs pénalisées. Plus bas = mieux."),
        "MAE": st.column_config.NumberColumn(format="%.3f", help="Erreur absolue moyenne. Plus bas = mieux."),
        "R²": st.column_config.NumberColumn(format="%.3f", help="Part de variation expliquée. Proche de 1 = mieux.")})
    fig = px.bar(c.assign(name=c.model.map(theme.NAMES)), x="name", y="RMSE", text_auto=".2f",
                 labels={"name": "", "RMSE": "RMSE (µg/m³)"})
    fig.update_traces(marker_color=[theme.BLUE if m == best.model else "#3E645D" for m in c.model])
    fig.update_layout(height=300)
    ui.chart(fig, "Comparaison de l’erreur (plus bas = mieux)", "rmse")

    with st.expander("Généralisation à une ville jamais vue (LOCO)"):
        loco = dl.load("LOCO", "loco")
        loco = loco[loco.horizon_h == h]
        st.caption("La ville indiquée est exclue de l’entraînement, sauf dans la variante de référence.")
        st.dataframe(loco[["held_out", "variant", "model", "RMSE", "MAE", "R2"]].rename(columns={
            "held_out": "Ville testée", "variant": "Variante", "model": "Modèle", "R2": "R²"}),
            hide_index=True, width="stretch")
    lstm = dl.load_lstm()
    if lstm is not None:
        with st.expander("Comparaison avec le LSTM"):
            st.caption("Moyenne des plis ; indicatif, les échantillons du LSTM diffèrent.")
            st.dataframe(lstm[lstm.horizon_h == h].groupby("model", as_index=False)[dl.SCORES].mean(),
                         hide_index=True, width="stretch")
