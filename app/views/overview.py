import numpy as np
import plotly.graph_objects as go
import streamlit as st

from components import ui
from utils import data_loader as dl, theme
from views import live


def card(label: str, value: str, extra: str, cls: str = "") -> str:
    return f'<div class="kpi {cls}"><small>{label}</small><b>{value}</b>{extra}</div>'


def spark(values) -> str:
    v = np.asarray(values, float)
    y = 40 - 36 * (v - v.min()) / (np.ptp(v) or 1)
    pts = " ".join(f"{i * 100 / (len(v) - 1):.0f},{p:.0f}" for i, p in enumerate(y))
    return f'<svg width="100" height="42"><polyline points="{pts}" fill="none" stroke="#2DD4A7" stroke-width="2"/></svg>'


def render() -> None:
    preds = dl.load("Standard", "predictions")
    with st.sidebar:
        st.markdown("**Contrôles rapides**")
        h = ui.horizon_picker("o_h")
        cities = sorted(preds.city.unique())
        city = st.selectbox("Ville", ["Toutes", *cities], key="o_city")
        comp = ui.scores(h).sort_values("MAE")
        best = comp.iloc[0].model
        model = st.selectbox("Modèle", list(comp.model), format_func=lambda m: theme.NAMES[m], key=f"o_model_{h}")
        lo, hi = preds.target_time.min().date(), preds.target_time.max().date()
        dates = st.date_input("Période du graphique", (max(lo, hi.replace(day=1)), hi), lo, hi, key="o_dates")

    ui.title("Qualité de l’air au Maroc — Prévisions PM2.5", "Tableau de bord · Vue d’ensemble")
    live.render(city)
    st.subheader("Évaluation sur le test historique")
    st.markdown(f'<span class="tag gold">Évaluation Walk-Forward</span><span class="tag">Horizon +{h} h</span>'
                '<span class="tag">PM2.5 (µg/m³)</span>', unsafe_allow_html=True)

    table = comp
    if city != "Toutes":
        g = dl.load("Standard", "by_group")
        table = g[(g.horizon_h == h) & (g.city == city)].sort_values("MAE")
    m = table[table.model == model].iloc[0]
    ref = table[table.model == "Persistence"].MAE.iloc[0]
    data = preds[(preds.horizon_h == h) & (preds.city == (city if city != "Toutes" else cities[0]))]
    data = data.drop_duplicates("target_time").set_index("target_time").sort_index()
    trend = data.y_true.resample("D").mean().dropna().tail(14)
    r2 = max(float(m.R2), 0) * 100
    name = theme.NAMES[model]
    html = [
        card("Meilleur modèle (MAE)" if model == table.iloc[0].model else "Modèle sélectionné", name,
             f'<span class="tag">{(m.MAE / ref - 1):+.1%} MAE vs persistance</span>{spark(trend)}',
             "best" if model == table.iloc[0].model else ""),
        card("Erreur RMSE", f"{m.RMSE:.2f} µg/m³", "Plus bas = mieux"),
        card("Erreur MAE", f"{m.MAE:.2f} µg/m³", "Plus bas = mieux"),
        card("R²", f"{m.R2:.3f}", f'<div class="ring" style="background:conic-gradient(#2DD4A7 {r2}%,#24453F 0)">'
             f'<i>{r2:.0f}%</i></div>'),
    ]
    for col, block in zip(st.columns(4), html):
        col.markdown(block, unsafe_allow_html=True)

    air = preds[preds.horizon_h == h].groupby("city", as_index=False).y_true.mean()
    air = air[air.city.isin(dl.COORDS)]
    fig = go.Figure(go.Scattermap(
        lat=[dl.COORDS[c][0] for c in air.city], lon=[dl.COORDS[c][1] for c in air.city],
        mode="markers+text", text=[f"{c} · {v:.1f}" for c, v in zip(air.city, air.y_true)],
        textposition="middle right", textfont=dict(color="#EAF4F0"), hoverinfo="text",
        marker=dict(size=[24 if c == city else 16 for c in air.city], color=air.y_true,
                    colorscale=[[0, "#2DD4A7"], [1, "#E9B949"]])))
    fig.update_layout(height=330, margin=dict(l=0, r=0, t=0, b=0), hovermode="closest",
                      map=dict(style="carto-darkmatter", center=dict(lat=33.3, lon=-6.3), zoom=4.6))
    left, right = st.columns([3, 2])
    with left:
        ui.chart(fig, "Carte & PM2.5 moyen par ville (µg/m³, période de test)", "map")
    top = table.MAE.max()
    rows = "".join(
        f'<div class="row"><span>{theme.NAMES[r.model]}{" <span class=\'tag best\'>MEILLEUR</span>" if i == 0 else ""}'
        f'</span><b>{r.MAE:.2f} µg/m³</b></div><div class="track"><div style="width:{r.MAE / top:.0%};'
        f'background:{theme.SERIES[r.model]}"></div></div>' for i, r in enumerate(table.itertuples()))
    with right, st.container(border=True, key="card_perf"):
        st.markdown(f"**Performance des modèles (+{h} h) · MAE**{rows}", unsafe_allow_html=True)
        st.caption("Barre courte = erreur plus faible.")

    if len(dates) != 2:
        return st.info("Choisissez la date de fin.")
    d = data[(data.index.date >= dates[0]) & (data.index.date <= dates[1])].asfreq("h")
    if d.empty:
        return st.warning("Aucune donnée sur cette période.")
    shown = city if city != "Toutes" else cities[0]
    q_low, q_high = np.nanquantile(data.y_true - data[model], [0.05, 0.95])
    fig = go.Figure()
    fig.add_scatter(x=d.index, y=(d[model] + q_high).clip(lower=0), line=dict(width=0), showlegend=False,
                    hoverinfo="skip")
    fig.add_scatter(x=d.index, y=(d[model] + q_low).clip(lower=0), line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(45,212,167,.14)", name="Fourchette 90 %", hoverinfo="skip")
    for col, label, dash in [(model, name, "solid"), ("y_true", "Observé (CAMS)", "solid"),
                             ("Persistence", "Persistance", "dot")]:
        if col == "Persistence" and model == col:
            continue
        key = "Observé" if col == "y_true" else col
        fig.add_scatter(x=d.index, y=d[col], name=label, line=dict(color=theme.SERIES[key], dash=dash, width=2,
                        shape="spline"), hovertemplate="%{y:.1f} µg/m³")
    fig.update_layout(height=360)
    fig.update_xaxes(rangeslider_visible=True, showspikes=True, spikecolor="#9DB8B1", spikethickness=1)
    ui.chart(fig, f"Série temporelle — observé vs prédictions ({shown}, +{h} h)", "series")
    st.download_button("Exporter CSV", d.to_csv().encode("utf-8-sig"), f"{shown}_h{h}.csv", "text/csv",
                       icon=":material/download:")
