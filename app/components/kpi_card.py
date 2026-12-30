from dataclasses import dataclass
from html import escape

import streamlit as st


@dataclass
class Kpi:
    label: str
    value: str
    badge: str
    tone: str = "neutral"  # neutral | good | warn | bad


def kpi_row(cards: list[Kpi]) -> None:
    html = "".join(
        f'<div class="kpi"><div class="kpi-label">{escape(c.label)}</div>'
        f'<div class="kpi-value">{escape(c.value)}</div>'
        f'<span class="badge badge-{c.tone}">{escape(c.badge)}</span></div>' for c in cards)
    st.markdown(f'<div class="kpi-grid">{html}</div>', unsafe_allow_html=True)
