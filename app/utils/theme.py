"""Couleurs (inspirées des tokens Astryx) et template Plotly."""
import plotly.graph_objects as go
import plotly.io as pio

BLUE, GREEN, ORANGE, RED = "#2DD4A7", "#2DD4A7", "#E9B949", "#F87171"
TEXT, MUTED, BORDER = "#EAF4F0", "#9DB8B1", "#24453F"
SERIES = {
    "Observé": "#FFFFFF",           # blanc
    "XGBoost": "#3B82F6",           # bleu
    "RandomForest": "#F97316",      # orange
    "LinearRegression": "#22C55E",  # vert
    "Persistence": "#EF4444",       # rouge
    "LSTM": "#D946EF",              # magenta
}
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
