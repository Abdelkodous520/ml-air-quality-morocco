import pandas as pd
import streamlit as st

from components import states
from components.kpi_card import Kpi, kpi_row
from utils import charts, data_loader as dl, theme
from utils.context import Context


def render(ctx: Context) -> None:
    f, comp = ctx.filters, ctx.comparison
    if comp.empty:
        return states.empty()
    best = comp.loc[comp.RMSE.idxmin()]
    skill = best.get("MAE_skill_vs_persistence")
    if pd.isna(skill) or best.model == "Persistence":
        badge, tone = "Référence : persistance", "neutral"
    else:
        badge = f"MAE {abs(skill):.1%} {'sous' if skill >= 0 else 'au-dessus de'} la persistance"
        tone = "good" if skill >= 0 else "bad"
    kpi_row([
        Kpi("Meilleur modèle (RMSE)", best.model, f"parmi {len(comp)} modèle(s)"),
        Kpi("RMSE (µg/m³)", f"{best.RMSE:.2f}", "Plus bas = mieux"),
        Kpi("MAE (µg/m³)", f"{best.MAE:.2f}", badge, tone),
        Kpi("R²", f"{best.R2:.3f}", "1 = ajustement parfait"),
        Kpi("Villes analysées", str(ctx.preds.city.nunique()), "Maroc"),
        Kpi("Lignes de prédictions", f"{len(ctx.preds):,}".replace(",", "\u202f"), "Tous horizons"),
    ])
    st.caption("Indicateurs globaux : toutes les villes, toute la période de test.")
    ranking(ctx)
    loco_gap(ctx)


def ranking(ctx: Context) -> None:
    if ctx.selection.empty:
        return states.empty()
    air = ctx.selection.groupby("city", as_index=False).y_true.mean().rename(columns={"y_true": "PM2.5"})
    located = air[air.city.isin(dl.COORDS)].assign(
        lat=lambda d: d.city.map(lambda c: dl.COORDS[c][0]),
        lon=lambda d: d.city.map(lambda c: dl.COORDS[c][1]))
    left, right = st.columns(2)
    with left:
        states.chart(charts.city_map(located), "PM2.5 moyen par ville",
                     "Échelle relative entre villes (ce n'est pas un seuil sanitaire).", "map")
    with right:
        states.chart(charts.bars(air.sort_values("PM2.5", ascending=False), "city", "PM2.5", "city")
                     .update_traces(marker_color=theme.SERIES["XGBoost"]),
                     "Classement des villes", "PM2.5 moyen sur la période filtrée, en µg/m³.", "rank")


def loco_gap(ctx: Context) -> None:
    h = ctx.filters.horizon
    try:
        std = dl.load("Standard", "by_group")
        loco = dl.load("LOCO", "loco")
    except dl.DataError as exc:
        return states.data_error(exc)
    std = std[(std.horizon_h == h) & (std.model == "XGBoost")][["city", "RMSE"]].assign(
        model="XGBoost standard")
    out = loco[(loco.horizon_h == h) & (loco.variant != "reference")].rename(columns={"held_out": "city"})
    out = out.assign(model=out.model + " LOCO " + out.variant.map(
        {"with_history": "avec historique", "no_history": "sans historique"}))
    data = pd.concat([std, out[["city", "RMSE", "model"]]])
    if data.empty:
        return states.empty("Aucun résultat LOCO pour cet horizon.")
    states.chart(charts.bars(data, "city", "RMSE"), "XGBoost : standard face au LOCO",
                 "LOCO : la ville testée est exclue de l'entraînement. Plus bas = mieux.", "loco_gap")
