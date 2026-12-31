"""La démarche du projet, pas à pas, sur les données réelles du test."""
import pandas as pd
import plotly.express as px
import streamlit as st

from components import ui
from utils import data_loader as dl, theme

STEPS = ["1. Préparer", "2. X et y", "3. Valider", "4. Choisir"]


def render() -> None:
    step = st.segmented_control("Étape", STEPS, default=STEPS[0], required=True, key="step")
    preds = dl.load("Standard", "predictions")

    if step == STEPS[0]:
        st.markdown("""
- Les observations sont **séparées par ville** : le passé de Casablanca ne sert jamais pour Fès.
- Chaque ville est triée et remise sur une **grille horaire** ; une heure absente reste visible.
- Variables : PM2.5 à t, t−1, t−2, t−3, t−6, t−12, t−24, t−48 et t−168 h ; moyenne et écart-type sur 6, 24 et 168 h (heure t incluse).
- S’y ajoutent la météo à l’heure t, le calendrier (sinus et cosinus, week-end, Ramadan) et la ville.""")
    elif step == STEPS[1]:
        a, b = st.columns(2)
        city = a.selectbox("Ville", sorted(preds.city.unique()), key="m_city")
        with b:
            h = ui.horizon_picker("m_h")
        d = preds[(preds.city == city) & (preds.horizon_h == h)].drop_duplicates("datetime_local")
        d = d.set_index("datetime_local").sort_index().asfreq("h")
        table = pd.DataFrame({"PM2.5 à t": d.Persistence, "à t−1 h": d.Persistence.shift(1),
                              "Moyenne 6 h": d.Persistence.rolling(6).mean(),
                              f"Cible y : à t+{h} h": d.y_true}).dropna()
        day = st.date_input("Jour de t", table.index.max().date(), table.index.min().date(),
                            table.index.max().date(), key="m_day")
        times = list(table[table.index.date == day].index)
        if not times:
            return st.warning("Aucune donnée ce jour-là.")
        t = st.select_slider("Heure de départ t (UTC)", times, format_func=lambda x: f"{x:%H:%M}",
                             key=f"m_t_{city}_{h}_{day}") if len(times) > 1 else times[0]
        row = table.loc[t]
        x, y, z = st.columns(3)
        x.metric("Entrée connue à t", f"{row.iloc[0]:.1f} µg/m³", border=True)
        y.metric(f"Cible à t+{h} h", f"{row.iloc[3]:.1f} µg/m³", border=True,
                 help="Réponse attendue pendant l’apprentissage, jamais donnée en entrée.")
        z.metric("Erreur de la persistance", f"{abs(row.iloc[3] - row.iloc[0]):.1f} µg/m³", border=True,
                 help="La persistance suppose que le PM2.5 ne change pas jusqu’à t+h.")
        s = d.Persistence.loc[t - pd.Timedelta(hours=24):t].to_frame("Observé")
        fig = ui.lines(s, 280)
        fig.add_scatter(x=[t + pd.Timedelta(hours=h)], y=[row.iloc[3]], mode="markers",
                        name="Cible y", marker=dict(size=13, color="#C2410C", symbol="diamond"))
        fig.update_layout(showlegend=True)
        ui.chart(fig, "Ce que le modèle voit, et ce qu’il doit prévoir", "xy")
        st.markdown("**5 lignes consécutives** (quelques colonnes de X, puis y)")
        out = table.loc[:t].tail(5).round(1)
        out.index = out.index.strftime("%d/%m %H:%M")
        st.dataframe(out.rename_axis("Heure t"), width="stretch")
    elif step == STEPS[2]:
        h = ui.horizon_picker("v_h")
        d = preds[preds.horizon_h == h]
        st.markdown("Trois **plis** successifs : on apprend sur le passé, on teste sur le bloc suivant, "
                    "puis la période d’apprentissage s’agrandit. Un pli n’est pas un modèle différent.")
        blocks = d.groupby("fold").agg(debut=("datetime_local", "min"), fin=("datetime_local", "max"),
                                       n=("y_true", "size")).reset_index()
        for col, r in zip(st.columns(len(blocks)), blocks.itertuples()):
            col.metric(f"Test du pli {r.fold}", f"{r.n:,}".replace(",", " "), border=True,
                       help="Nombre de prédictions testées.")
            col.caption(f"{r.debut:%d/%m/%Y} → {r.fin:%d/%m/%Y}")
        rows = [{"Pli": f"Pli {f}", "Modèle": theme.NAMES[m], "MAE": (g[m] - g.y_true).abs().mean()}
                for f, g in d.groupby("fold") for m in dl.MODELS]
        fig = px.bar(pd.DataFrame(rows), x="Pli", y="MAE", color="Modèle", barmode="group",
                     color_discrete_map={theme.NAMES[k]: v for k, v in theme.SERIES.items() if k in theme.NAMES})
        fig.update_layout(height=300)
        ui.chart(fig, "MAE par pli (µg/m³, plus bas = mieux)", "folds",
                 "Le score global « all » est recalculé sur toutes les prédictions réunies.")
    else:
        rows = []
        for h in sorted(preds.horizon_h.unique()):
            best = ui.scores(h).sort_values("MAE").iloc[0]
            rows.append({"Horizon": f"+{h} h", "Modèle retenu": theme.NAMES[best.model],
                         "MAE (µg/m³)": round(float(best.MAE), 3)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown("Les modèles retenus sont réentraînés sur tout l’historique, enregistrés dans un "
                    "**bundle**, puis utilisés avec la météo récente à l’heure t (page Prediction).\n\n"
                    "**Limite :** la cible est le PM2.5 estimé par CAMS, pas encore validé par des stations.")
