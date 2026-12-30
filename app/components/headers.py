from html import escape

import streamlit as st


def page_header(title: str, horizon: int, mode: str) -> None:
    st.markdown(
        f'<header class="page-head"><h1>{escape(title)}</h1><p>'
        f'<span class="badge badge-accent">Évaluation {escape(mode)}</span>'
        f'<span class="badge">Horizon +{horizon} h</span>'
        "PM2.5 modélisé CAMS (pas de mesures de stations)</p></header>",
        unsafe_allow_html=True)


def section(title: str, note: str = "") -> None:
    st.subheader(title, anchor=False)
    if note:
        st.caption(note)
