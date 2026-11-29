# ML Air Quality Morocco

Projet de machine learning pour prévoir la qualité de l'air à Casablanca,
Marrakech, Fès et Tanger à partir de l'historique des polluants et de la
météo. La cible par défaut est le PM2.5.

Les concentrations de pollution utilisées par défaut sont des valeurs
modélisées par l'API Open-Meteo Air Quality (CAMS), et non des mesures de
stations. Les données météo proviennent de l'archive Open-Meteo basée sur la
réanalyse ERA5. Les résultats doivent être interprétés avec cette limite et
validés avec des observations de stations avant toute conclusion réelle.

## Contenu

- `Scripts/download_city_pollution_weather.py` : téléchargement de la fenêtre
  récente de données de pollution et de météo ;
- `Scripts/train_temporal_models.py` : modèles temporels v2,
  validation walk-forward, intervalles d'incertitude et évaluation
  leave-one-city-out facultative ;
- `Scripts/temporal_models_README.md` : documentation détaillée du script v2 ;
- `Scripts/morroco_city_analytics.ipynb` : analyse exploratoire ;
- `Data/README_pollution_weather.md` : description des sources de données.

## Installation

Depuis le dossier `Projet` :

```powershell
python -m pip install -r requirements.txt
```

## Exécution

Le téléchargement peut être lancé depuis le dossier du projet ou depuis un
autre dossier :

```powershell
python Scripts\download_city_pollution_weather.py
```

Par défaut, le script télécharge les 92 derniers jours (limite du paramètre
`past_days` de l'API de qualité de l'air) et **fusionne** les nouvelles lignes
avec le CSV existant `Data/morocco_city_pollution_weather_hourly.csv` : les
anciennes données ne sont jamais perdues. Les doublons sont supprimés sur
`(city, datetime_local)` et une valeur météo déjà renseignée n'est pas écrasée
par une valeur vide (ERA5 a quelques jours de retard).

Pour construire un historique plus long, indiquez une date de départ
(les données CAMS Global sont indiquées disponibles depuis août 2022) :

```powershell
python Scripts\download_city_pollution_weather.py --start-date 2023-01-01
```

Le script télécharge alors par tranches (`--chunk-days`, 90 par défaut) avec une
courte pause entre les requêtes (`--pause`) et réessaie en cas d'erreur 429 ou
5xx. Plus l'historique est long, plus l'entraînement est lent.

Pour entraîner les modèles temporels v2 :

```powershell
python Scripts\train_temporal_models.py
```

Les résultats sont écrits dans `Data/` et comprennent, selon les options
utilisées, `temporal_v2_comparison.csv`, `temporal_v2_by_group.csv`,
`temporal_v2_predictions.csv`, `temporal_v2_uncertainty.csv` et
`temporal_v2_loco.csv`. Ces fichiers CSV sont générés localement et exclus du
dépôt par `.gitignore`.

Le notebook d'analyse exploratoire se trouve dans
`Scripts/morroco_city_analytics.ipynb`.

## Dépôt

Ce projet est destiné au dépôt GitHub
`Abdelkodous520/ml-air-quality-morocco`.