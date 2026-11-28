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

Le script de téléchargement utilise l'API de qualité de l'air, dont la
fenêtre historique est limitée aux 92 derniers jours, puis écrit les données
dans `Data/morocco_city_pollution_weather_hourly.csv`.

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
