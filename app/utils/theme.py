"""Source unique de vérité : couleurs, polices, échelles et template Plotly.

`.streamlit/config.toml` recopie ces valeurs (TOML ne peut pas importer Python) ;
`tests/test_app.py` vérifie la synchronisation. `style.css` ne contient que des
variables CSS, générées par `css_variables()`.
"""
import plotly.graph_objects as go
import plotly.io as pio

COLORS = {
    "canvas": "#F8FAFC", "surface": "#FFFFFF", "sidebar": "#F1F5F9", "border": "#E2E8F0",
    "text": "#0F172A", "text_2": "#475569", "text_3": "#64748B",
    "accent": "#0F766E", "accent_hover": "#115E59", "accent_soft": "#CCFBF1",
    # Sémantique : "*" = repère graphique, "*_text" = texte AA sur fond "*_bg"
    "good": "#059669", "good_text": "#047857", "good_bg": "#ECFDF5",
    "warn": "#D97706", "warn_text": "#B45309", "warn_bg": "#FFFBEB",
    "bad": "#DC2626", "bad_text": "#B91C1C", "bad_bg": "#FEF2F2",
}

SERIES = {
    "Observé": "#0F172A", "XGBoost": "#0D9488", "LinearRegression": "#2563EB",
    "RandomForest": "#6366F1", "Persistence": "#64748B", "LSTM": "#BE185D",
    "XGBoost standard": "#0D9488", "XGBoost LOCO avec historique": "#2563EB",
    "XGBoost LOCO sans historique": "#DC2626",
}
DASHES = {"Persistence": "dash", "LinearRegression": "dot"}  # lisible sans la couleur

SCALE_ERROR = [[0, "#F0FDFA"], [0.5, "#FDE68A"], [1, "#F87171"]]   # faible = bon
SCALE_SCORE = [[0, "#FCA5A5"], [0.5, "#F8FAFC"], [1, "#5EEAD4"]]   # élevé = bon
SCALE_AIR = [[0, COLORS["good"]], [0.5, COLORS["warn"]], [1, COLORS["bad"]]]

FONT_UI = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"
FONT_NUM = "'JetBrains Mono', ui-monospace, Menlo, monospace"
FONT_URL = ("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700"
            "&family=JetBrains+Mono:wght@400;600&display=swap")


def css_variables() -> str:
    tokens = {k.replace("_", "-"): v for k, v in COLORS.items()}
    tokens.update({"font-ui": FONT_UI, "font-num": FONT_NUM})
    return ":root{" + "".join(f"--{k}:{v};" for k, v in tokens.items()) + "}"


def register_plotly_template() -> None:
    axis = dict(linecolor=COLORS["border"], zeroline=False, ticks="",
                tickfont=dict(color=COLORS["text_2"]), title_font=dict(color=COLORS["text_2"]),
                automargin=True)
    pio.templates["aq"] = go.layout.Template(layout=dict(
        font=dict(family=FONT_UI, color=COLORS["text"], size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[SERIES[k] for k in ("XGBoost", "LinearRegression", "RandomForest", "Persistence", "LSTM")],
        xaxis={**axis, "showgrid": False},
        yaxis={**axis, "showgrid": True, "gridcolor": COLORS["border"], "gridwidth": 1},
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
        margin=dict(l=8, r=8, t=36, b=8),
        hoverlabel=dict(bgcolor=COLORS["surface"], bordercolor=COLORS["border"],
                        font=dict(family=FONT_UI, color=COLORS["text"])),
        polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(gridcolor=COLORS["border"]),
                   angularaxis=dict(gridcolor=COLORS["border"])),
    ))
    pio.templates.default = "aq"
