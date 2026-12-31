import plotly.express as px
import streamlit as st

from components import ui
from utils import data_loader as dl, theme


def render() -> None:
    ui.title("Air Quality Morocco",
             "Prévision du PM2.5 par Machine Learning à Casablanca, Marrakech, Fès et Tanger.")
    preds = dl.load("Standard", "predictions")
    obs = preds[preds.horizon_h == preds.horizon_h.min()].drop_duplicates(["city", "target_time"])
    best = ui.scores(1).iloc[0]
    a, b, c = st.columns(3)
    a.metric("Meilleur modèle à +1 h", theme.NAMES[best.model], border=True,
             help="RMSE le plus bas. Le meilleur modèle varie selon l’horizon : voir Models.")
    b.metric("PM2.5 moyen", f"{obs.y_true.mean():.1f} µg/m³", border=True,
             help="4 villes, sur la période de test.")
    c.metric("Période de test", f"{obs.target_time.min():%m/%Y} – {obs.target_time.max():%m/%Y}", border=True)

    air = obs.groupby("city", as_index=False).y_true.mean()
    air["lat"] = air.city.map(lambda x: dl.COORDS[x][0])
    air["lon"] = air.city.map(lambda x: dl.COORDS[x][1])
    fig = px.scatter_map(air, lat="lat", lon="lon", color="y_true", size="y_true", size_max=26,
                         hover_name="city", zoom=4.3, map_style="carto-positron",
                         hover_data={"lat": False, "lon": False, "y_true": ":.1f"},
                         labels={"y_true": "µg/m³"}, color_continuous_scale=["#93C5FD", theme.BLUE])
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=0, b=0), hovermode="closest")
    left, right = st.columns(2)
    with left:
        ui.chart(fig, "Villes marocaines", "map", "Moyenne PM2.5 ; échelle relative, pas un seuil sanitaire.")
    with right:
        daily = obs.groupby(obs.target_time.dt.date).y_true.mean().to_frame("Moyenne 4 villes")
        ui.chart(ui.lines(daily, 340), "Évolution de la pollution", "trend", "Moyenne quotidienne.")
