"""Configuration, style et navigation."""
from pathlib import Path

import streamlit as st

from utils import data_loader as dl, theme
from views import explorer, models, overview, prediction

st.set_page_config(page_title="Air Quality Morocco", page_icon=":material/air:", layout="wide")
theme.register_plotly_template()
css = (Path(__file__).parent / "assets" / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

pages = [
    st.Page(overview.render, title="Vue d’ensemble", icon=":material/dashboard:", default=True),
    st.Page(models.render, title="Modèles & Évaluation", icon=":material/deployed_code:", url_path="models"),
    st.Page(prediction.render, title="Prédictions vs Réalité", icon=":material/show_chart:", url_path="prediction"),
    st.Page(explorer.render, title="Données & Export", icon=":material/download:", url_path="explorer"),
]
page = st.navigation(pages, position="hidden")
LOGO = ('<svg width="72" height="72" viewBox="0 0 72 72" fill="none" stroke="#E9B949" stroke-width="2">'
        '<rect x="14" y="14" width="44" height="44"/><rect x="14" y="14" width="44" height="44" '
        'transform="rotate(45 36 36)"/><path d="M22 31h20a5 5 0 1 0-5-5M22 39h27a5 5 0 1 1-5 5"/></svg>')
with st.sidebar:
    st.markdown(f'<div class="brand">{LOGO}<br>AIR QUALITY MOROCCO<small>ML Forecasting · PM2.5</small></div>',
                unsafe_allow_html=True)
    for p in pages:
        st.page_link(p)
try:
    page.run()
except dl.DataError as exc:
    st.error(f"{exc}\n\nVérifiez le dossier `Data/`.")
st.caption("PM2.5 **estimé par CAMS** (Open-Meteo), non mesuré par des stations. Pas un avis sanitaire.")
