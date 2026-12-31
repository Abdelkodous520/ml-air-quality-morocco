"""Configuration, style et navigation."""
from pathlib import Path

import streamlit as st

from utils import data_loader as dl, theme
from views import explorer, models, overview, prediction

st.set_page_config(page_title="Air Quality Morocco", page_icon=":material/air:", layout="wide")
theme.register_plotly_template()
css = (Path(__file__).parent / "assets" / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

page = st.navigation([
    st.Page(overview.render, title="Overview", icon=":material/dashboard:", default=True),
    st.Page(prediction.render, title="Prediction", icon=":material/online_prediction:", url_path="prediction"),
    st.Page(models.render, title="Models", icon=":material/model_training:", url_path="models"),
    st.Page(explorer.render, title="Explorer", icon=":material/travel_explore:", url_path="explorer"),
], position="top")
try:
    page.run()
except dl.DataError as exc:
    st.error(f"{exc}\n\nVérifiez le dossier `Data/` (ou la variable `AQ_DATA_DIR`).")
st.caption("PM2.5 : données **modélisées** Open-Meteo / CAMS, et non des mesures de stations au sol. "
           "Ne constitue pas un avis sanitaire.")
