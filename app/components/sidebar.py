import streamlit as st

from utils import data_loader as dl
from utils.context import Filters


def render(pages: list[str]) -> Filters:
    with st.sidebar:
        st.markdown('<div class="brand">Air Quality Morocco<span>PM2.5 · 4 villes</span></div>',
                    unsafe_allow_html=True)
        page = st.radio("Navigation", pages, key="page")

        st.markdown('<div class="group">Évaluation</div>', unsafe_allow_html=True)
        mode = st.segmented_control("Mode d'évaluation", list(dl.FOLDERS), default="Standard",
                                    key="mode") or "Standard"  # clic sur le choix actif = aucune valeur
        help_text = ("Walk-forward, villes connues à l'entraînement." if mode == "Standard"
                     else "Jeu du dossier LOCO ; la ville exclue est détaillée dans « LOCO & groupes ».")
        st.markdown(f'<div class="mode"><b>Mode actif : {mode}</b>{help_text}</div>',
                    unsafe_allow_html=True)
        preds = dl.load(mode, "predictions")

        st.markdown('<div class="group">Filtres</div>', unsafe_allow_html=True)
        horizon = st.selectbox("Horizon", sorted(preds.horizon_h.unique().tolist()),
                               format_func=lambda h: f"+{h} h")
        city = st.selectbox("Ville", ["Toutes", *sorted(preds.city.unique())])
        models = st.multiselect("Modèles", dl.MODELS, default=dl.MODELS)
        lo, hi = preds.target_time.min().date(), preds.target_time.max().date()
        dates = st.date_input("Période (prédictions)", (lo, hi), lo, hi)

    start, end = (dates[0], dates[-1]) if dates else (lo, hi)
    return Filters(page, mode, horizon, city, models, start, end)
