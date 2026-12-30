"""Figures Plotly. Le style vient du template « aq » défini dans theme.py."""
import plotly.express as px
import plotly.graph_objects as go

from utils import theme

LABELS = {"MAE": "MAE (µg/m³)", "RMSE": "RMSE (µg/m³)", "R2": "R² (sans unité)",
          "city": "Ville", "model": "Modèle", "PM2.5": "PM2.5 (µg/m³)",
          "target_time": "Heure visée", "held_out": "Ville exclue", "month": "Mois"}


def bars(df, x, y, color="model"):
    fig = px.bar(df, x=x, y=y, color=color, barmode="group" if color != x else "relative",
                 labels=LABELS, color_discrete_map=theme.SERIES)
    fig.update_xaxes(type="category", title=None)
    fig.update_traces(hovertemplate="%{x}<br>" + LABELS.get(y, y) + " : %{y:.3f}")
    if color == x:  # la couleur répète l'axe : légende inutile
        fig.update_layout(showlegend=False)
    return fig


def city_map(air):
    fig = px.scatter_map(air, lat="lat", lon="lon", size="PM2.5", color="PM2.5", hover_name="city",
                         hover_data={"lat": False, "lon": False, "PM2.5": ":.1f"}, labels=LABELS,
                         color_continuous_scale=theme.SCALE_AIR, zoom=4.4, size_max=30,
                         map_style="carto-positron")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), coloraxis_colorbar_title="µg/m³")
    return fig


def timeseries(wide, y_title, slider=False):
    """`wide` : index horaire, une colonne par série. Les trous restent visibles."""
    fig = go.Figure()
    for name in wide.columns:
        fig.add_scatter(x=wide.index, y=wide[name], name=name, mode="lines",
                        line=dict(color=theme.SERIES.get(name), width=2.2 if name == "Observé" else 1.4,
                                  dash=theme.DASHES.get(name, "solid")),
                        hovertemplate="%{y:.2f} µg/m³")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="Heure visée", rangeslider_visible=slider)
    fig.update_yaxes(title=y_title)
    return fig


def histogram(residuals):
    fig = px.histogram(residuals, x="residual", color="model", barmode="overlay", nbins=80,
                       opacity=0.55, color_discrete_map=theme.SERIES,
                       labels={"residual": "Résidu (µg/m³)", "model": "Modèle"})
    fig.update_yaxes(title="Nombre d'heures")
    return fig


def heatmap(pivot, metric):
    fig = px.imshow(pivot, text_auto=".2f", aspect="auto",
                    color_continuous_scale=theme.SCALE_SCORE if metric == "R2" else theme.SCALE_ERROR,
                    labels={"color": LABELS[metric], "x": "Modèle", "y": ""})
    fig.update_traces(xgap=2, ygap=2)
    fig.update_yaxes(showgrid=False, type="category")
    return fig


def radar(df):
    """Score relatif : 1 = meilleur modèle affiché sur la métrique."""
    axes = ["MAE", "RMSE", "R2", "f1_exceed"]
    names = ["MAE", "RMSE", "R²", "F1 dépassement"]
    fig = go.Figure()
    for _, row in df.iterrows():
        s = [df[m].min() / row[m] if m in ("MAE", "RMSE") else max(row[m], 0) / df[m].max() for m in axes]
        fig.add_scatterpolar(r=s + s[:1], theta=names + names[:1], name=row["model"],
                             line=dict(color=theme.SERIES.get(row["model"]),
                                       dash=theme.DASHES.get(row["model"], "solid")),
                             hovertemplate="%{theta} : %{r:.3f}")
    fig.update_layout(margin=dict(l=60, r=60, t=90, b=30))
    return fig
