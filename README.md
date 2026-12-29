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
- `Scripts/train_final_models.py` : réentraînement des modèles retenus sur
  tout l'historique disponible et sauvegarde d'un bundle local ;
- `Scripts/predict_air_quality.py` : création des prévisions +1 h, +6 h et
  +24 h à partir du bundle ;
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

## Entraîner les modèles retenus et prévoir

Pour que l'entraînement utilise le même type de météo que l'inférence,
construisez d'abord un CSV séparé avec l'archive des prévisions météo
Open-Meteo. Le CSV ERA5 d'origine reste intact :

```powershell
python Scripts\download_forecast_weather_archive.py --input Data\morocco_city_pollution_weather_hourly.csv
```

Ce script récupère les variables météo historiques par tranches. Le résultat
est `Data\morocco_city_pollution_weather_forecast.csv`. Comparez les modèles
sur cette météo, avec les mêmes plis temporels et la météo complète :

```powershell
python Scripts\train_temporal_models.py `
  --input Data\morocco_city_pollution_weather_forecast.csv `
  --require-weather `
  --skip-uncertainty `
  --output-dir Data\temporal_forecast_weather_results
```

Ensuite, réentraînez sur tout l'historique le meilleur modèle global par
horizon (la MAE la plus basse sur les lignes `fold=all` du comparatif) :

```powershell
python Scripts\train_final_models.py `
  --input Data\morocco_city_pollution_weather_forecast.csv `
  --selection-file Data\temporal_forecast_weather_results\temporal_v2_comparison.csv
```

Le bundle est créé dans `Data\final_models\selected_temporal_models.joblib`.
Ce réentraînement utilise les mêmes variables temporelles que l'évaluation,
sans météo future. Il ne recalcule pas les scores de validation : il finalise
les modèles après leur sélection.

Pour calculer les trois horizons, le script prend la dernière ligne avec une
cible PM2.5 pour chaque ville et récupère les variables météo à cette même
heure depuis l'API de prévision météo Open-Meteo :

```powershell
python Scripts\predict_air_quality.py --input Data\morocco_city_pollution_weather_hourly.csv
```

Les prévisions sont enregistrées dans
`Data\air_quality_forecasts.csv`. Chaque ligne indique la ville, l'heure des
données d'entrée, l'heure prévue, l'horizon, le modèle retenu, la source météo
et la prévision PM2.5. La requête météo est faite en UTC pour correspondre aux
horodatages du CSV. Si l'API ne retourne pas l'heure demandée ou une variable
nécessaire, le script s'arrête avec une erreur au lieu d'utiliser silencieusement
une météo ancienne.

L'entraînement de cette variante utilise l'archive historique des prévisions
météo; l'inférence interroge l'API de prévision météo actuelle. Ces deux
endpoints partagent les mêmes variables météo. Open-Meteo documente l'API de
[prévision météo](https://open-meteo.com/en/docs) et son
[archive de prévisions historiques](https://open-meteo.com/en/docs/historical-forecast-api).

Une comparaison contrôlée a été faite sur la même période et les mêmes plis
que le résultat ERA5 du CSV arrêté au 2026-11-28 :

| Horizon | Modèle retenu | MAE avec ERA5 | MAE avec archive de prévisions | Variation |
|---|---|---:|---:|---:|
| +1 h | RandomForest | 0,907 | 0,907 | −0,02 % |
| +6 h | XGBoost | 3,394 | 3,416 | +0,65 % |
| +24 h | Régression linéaire | 4,496 | 4,495 | −0,01 % |

Le classement global reste le même et l'écart de MAE est inférieur à 0,7 %
pour les modèles retenus. Cela vérifie le changement de source sur cette
période, sans garantir les mêmes scores dans toutes les saisons ou sur des
mesures de stations. Les archives d'entraînement assemblent des sorties de
modèles météo qui peuvent changer au fil des années. Les artefacts et sorties
générés sont locaux et exclus du dépôt Git.

Le notebook d'analyse exploratoire se trouve dans
`Scripts/morroco_city_analytics.ipynb`.

## Dépôt

Ce projet est destiné au dépôt GitHub
`Abdelkodous520/ml-air-quality-morocco`.
