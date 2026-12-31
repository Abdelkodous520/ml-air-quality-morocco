"""Couleurs (inspirées des tokens Astryx) et template Plotly."""
import plotly.graph_objects as go
import plotly.io as pio

BLUE, GREEN, ORANGE, RED = "#1E40AF", "#15803D", "#C2410C", "#B91C1C"
TEXT, MUTED, BORDER = "#0F172A", "#64748B", "#E2E8F0"
SERIES = {"Observé": TEXT, "XGBoost": BLUE, "LinearRegression": "#0891B2",
          "RandomForest": "#7C3AED", "Persistence": "#94A3B8", "LSTM": "#BE185D"}
NAMES = {"XGBoost": "XGBoost", "LinearRegression": "Régression linéaire",
         "RandomForest": "Random Forest", "Persistence": "Persistance", "LSTM": "LSTM"}
TYPES = {"XGBoost": "Gradient boosting", "LinearRegression": "Modèle linéaire",
         "RandomForest": "Ensemble d’arbres", "Persistence": "Référence naïve"}


def register_plotly_template() -> None:
    pio.templates["aq"] = go.layout.Template(layout=dict(
        font=dict(color=TEXT, size=13), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[BLUE], xaxis=dict(showgrid=False, zeroline=False, automargin=True),
        yaxis=dict(gridcolor=BORDER, zeroline=False, automargin=True),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text=""),
        margin=dict(l=4, r=4, t=30, b=4), hovermode="x unified"))
    pio.templates.default = "aq"
