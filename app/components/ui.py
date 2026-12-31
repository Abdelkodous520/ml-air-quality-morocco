"""Éléments partagés par les quatre pages."""
import plotly.graph_objects as go
import streamlit as st

from utils import data_loader as dl, theme


def title(text: str, subtitle: str) -> None:
    st.markdown(f'<div class="banner"><h1>{text}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def chart(fig, heading: str, key: str, note: str = "") -> None:
    with st.container(border=True, key=f"card_{key}"):
        st.markdown(f"**{heading}**")
        if note:
            st.caption(note)
        st.plotly_chart(fig, width="stretch", theme=None, key=f"plot_{key}",
                        config={"displaylogo": False, "scrollZoom": False,
                                "modeBarButtonsToRemove": ["select2d", "lasso2d"]})


def lines(wide, height: int = 320):
    """Une courbe par colonne ; les trous horaires restent visibles."""
    fig = go.Figure()
    for name in wide.columns:
        fig.add_scatter(x=wide.index, y=wide[name], name=theme.NAMES.get(name, name), mode="lines",
                        line=dict(color=theme.SERIES.get(name, theme.BLUE), width=1.8),
                        hovertemplate="%{y:.1f} µg/m³")
    if len(wide.columns) == 1:  # courbe unique : aire légère
        fig.update_traces(fill="tozeroy", fillcolor="rgba(37,99,235,.10)")
    fig.update_layout(height=height, showlegend=len(wide.columns) > 1)
    fig.update_yaxes(title="PM2.5 (µg/m³)")
    return fig


def scores(horizon: int):
    """Scores globaux du test, du meilleur au moins bon (RMSE)."""
    c = dl.load("Standard", "comparison")
    return c[(c.horizon_h == horizon) & (c.fold == "all")].sort_values("RMSE")


def horizon_picker(key: str) -> int:
    values = sorted(int(h) for h in dl.load("Standard", "comparison").horizon_h.unique())
    return st.segmented_control("Horizon", values, default=values[0], required=True,
                                format_func=lambda h: f"+{h} h", key=key)
