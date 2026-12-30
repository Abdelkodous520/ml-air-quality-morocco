import streamlit as st

from components import states
from utils import data_loader as dl
from utils.context import Context

PAGE_SIZE = 100


def render(ctx: Context) -> None:
    f = ctx.filters
    kind = st.selectbox("Jeu de données", ["Prédictions", "Comparaison", "Par groupe", "LOCO"])
    if kind == "Prédictions":
        data = ctx.selection[["city", "datetime_local", "target_time", "horizon_h", "fold",
                              "y_true", "threshold", *f.models]]
    elif kind == "Comparaison":
        data = ctx.comparison
    elif kind == "Par groupe":
        data = ctx.by_group if f.city == "Toutes" else ctx.by_group[ctx.by_group.city == f.city]
    else:
        try:
            data = dl.load("LOCO", "loco")
        except dl.DataError as exc:
            return states.data_error(exc)
        data = data[data.horizon_h == f.horizon]
        if f.city != "Toutes":
            data = data[data.held_out == f.city]
    if data.empty:
        return states.empty()
    query = st.text_input("Rechercher dans le tableau", placeholder="Ville, modèle, date…")
    if query:
        hit = data.astype(str).apply(lambda c: c.str.contains(query, case=False, regex=False))
        data = data[hit.any(axis=1)]
    if data.empty:
        return states.empty("Modifiez ou effacez le texte recherché.", "Aucune ligne ne correspond")
    pages = (len(data) - 1) // PAGE_SIZE + 1
    n = st.number_input(f"Page (sur {pages})", 1, pages, 1)
    total = f"{len(data):,}".replace(",", "\u202f")
    st.caption(f"{total} lignes, {PAGE_SIZE} par page. Cliquez un en-tête pour trier la page affichée.")
    states.table(data.iloc[(n - 1) * PAGE_SIZE:n * PAGE_SIZE])
    st.download_button("Exporter les données filtrées (CSV)", data.to_csv(index=False).encode("utf-8-sig"),
                       f"{kind.replace(' ', '_')}_{f.mode}_h{f.horizon}.csv", "text/csv", type="primary")
