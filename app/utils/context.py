"""Sélection courante, transmise de app.py aux vues."""
from dataclasses import dataclass

import pandas as pd


@dataclass
class Filters:
    page: str
    mode: str
    horizon: int
    city: str          # "Toutes" ou nom de ville
    models: list[str]
    start: object
    end: object


@dataclass
class Context:
    filters: Filters
    preds: pd.DataFrame      # toutes les prédictions du mode
    selection: pd.DataFrame  # horizon + période + ville
    comparison: pd.DataFrame  # horizon + modèles, fold "all"
    by_group: pd.DataFrame    # horizon + modèles
