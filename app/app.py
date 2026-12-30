"""Orchestrateur : configuration, style, filtres globaux et appel des vues."""
from pathlib import Path

import streamlit as st

from components import headers, sidebar, states
from utils import data_loader as dl, theme
from utils.context import Context
from views import explorer, loco_groups, models, overview, predictions

PAGES = {"Vue d'ensemble": overview.render, "Modèles & LSTM": models.render,
         "Prédictions vs réalité": predictions.render, "LOCO & groupes": loco_groups.render,
         "Données & export": explorer.render}

st.set_page_config(page_title="Air Quality Morocco", page_icon=":material/air:", layout="wide")
theme.register_plotly_template()
css = (Path(__file__).parent / "assets" / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>@import url('{theme.FONT_URL}');{theme.css_variables()}{css}</style>",
            unsafe_allow_html=True)

try:
    f = sidebar.render(list(PAGES))
    preds = dl.load(f.mode, "predictions")
    comp = dl.load(f.mode, "comparison")
    groups = dl.load(f.mode, "by_group")
except dl.DataError as exc:
    states.data_error(exc)
    st.stop()

headers.page_header(f.page, f.horizon, f.mode)
if f.mode == "LOCO" and all(map(dl.modes_identical, ("predictions", "comparison", "by_group"))):
    states.warn("Les prédictions, comparaisons et résultats par ville du dossier LOCO sont identiques "
                "à ceux du mode Standard. La généralisation à une ville exclue se lit dans "
                "« LOCO & groupes ».")
if not f.models:
    states.warn("Sélectionnez au moins un modèle dans la barre latérale.")
    st.stop()

selection = preds[(preds.horizon_h == f.horizon) & preds.target_time.dt.date.between(f.start, f.end)]
if f.city != "Toutes":
    selection = selection[selection.city == f.city]

PAGES[f.page](Context(
    filters=f, preds=preds, selection=selection,
    comparison=comp[(comp.horizon_h == f.horizon) & (comp.fold == "all") & comp.model.isin(f.models)],
    by_group=groups[(groups.horizon_h == f.horizon) & groups.model.isin(f.models)],
))
