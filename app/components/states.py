"""États vides, erreurs, avertissements et rendu protégé des graphiques et tableaux."""
from html import escape

import streamlit as st

from utils.theme import COLORS


def empty(message="Élargissez la période, changez de ville ou ajoutez un modèle.",
          title="Aucune donnée pour ces filtres") -> None:
    st.markdown(f'<div class="empty"><strong>{escape(title)}</strong><span>{escape(message)}</span></div>',
                unsafe_allow_html=True)


def data_error(exc: Exception) -> None:
    st.error(f"{exc}\n\nVérifiez le dossier `Data/` (ou la variable `AQ_DATA_DIR`), puis relancez "
             "`python Scripts/train_temporal_models.py` pour régénérer les CSV.")


def warn(message: str) -> None:
    st.warning(message)


def chart(fig, title: str, note: str, key: str) -> None:
    with st.container(border=True, key=f"card_{key}"):
        st.markdown(f"**{title}**")
        st.caption(note)
        st.plotly_chart(fig, width="stretch", theme=None, key=f"plot_{key}",
                        config={"displaylogo": False})


FORMATS = {"MAE": "{:.3f}", "RMSE": "{:.3f}", "R2": "{:.3f}", "precision_exceed": "{:.3f}",
           "recall_exceed": "{:.3f}", "f1_exceed": "{:.3f}", "MAE_skill_vs_persistence": "{:+.1%}",
           "y_true": "{:.1f}", "threshold": "{:.1f}", "Persistence": "{:.2f}",
           "LinearRegression": "{:.2f}", "RandomForest": "{:.2f}", "XGBoost": "{:.2f}",
           "n": "{:.0f}", "n_test": "{:.0f}"}


def table(df, best: bool = False) -> None:
    """Formatage numérique ; `best` surligne la meilleure valeur de chaque métrique."""
    style = df.style.format({c: f for c, f in FORMATS.items() if c in df}, na_rep="—")
    if best and len(df) > 1:
        css = (f"background-color: {COLORS['good_bg']}; color: {COLORS['good_text']}; "
               "font-weight: 600")
        lower = [c for c in ("MAE", "RMSE") if c in df]
        higher = [c for c in ("R2", "f1_exceed") if c in df]
        style = style.highlight_min(lower, props=css).highlight_max(higher, props=css)
    st.dataframe(style, hide_index=True, width="stretch")
