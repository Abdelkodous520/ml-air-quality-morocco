# Modèles temporels v2

Le script `train_temporal_models.py` évalue des modèles de prévision de la
qualité de l'air pour Casablanca, Marrakech, Fès et Tanger. La cible par défaut
est `pm2_5_ug_m3` et les horizons par défaut sont `+1 h`, `+6 h` et `+24 h`.

Les concentrations de pollution du jeu de données par défaut sont des valeurs
modélisées par Open-Meteo/CAMS, et non des mesures provenant de stations. Les
résultats doivent donc être interprétés comme une évaluation sur ce produit
modélisé et validés avec des observations de stations avant toute conclusion
réelle.

## Installation et lancement

Depuis le dossier `Projet` :

```powershell
python -m pip install -r requirements.txt
python Scripts\train_temporal_models.py
```

Le fichier d'entrée par défaut est
`Data\morocco_city_pollution_weather_hourly.csv`. Les fichiers de résultats
sont écrits dans `Data\` par défaut.

## Arguments

Les principaux arguments de ligne de commande sont :

- `--input` : CSV d'entrée ;
- `--target` : colonne cible, par défaut `pm2_5_ug_m3` ;
- `--group` : colonne de groupe (ville ou station), par défaut `city` ;
- `--datetime` : colonne temporelle, par défaut `datetime_local` ;
- `--horizons` : un ou plusieurs horizons en heures, par défaut `1 6 24` ;
- `--test-fraction` : fraction temporelle finale réservée au test, par défaut
  `0.2` ;
- `--n-splits` : nombre de plis walk-forward dans la période de test, par
  défaut `3` ;
- `--gap-hours` : écart minimal entre l'entraînement et le test, par défaut
  `24` heures ;
- `--alpha` : taux de non-couverture des intervalles, par défaut `0.2`, soit
  une couverture cible de 80 % ;
- `--threshold` : seuil de dépassement ; par défaut, le 90e percentile de la
  cible d'entraînement est utilisé ;
- `--extra-features` : colonnes numériques supplémentaires à utiliser ;
- `--future-weather` : ajoute la météo à `t+h` comme variable, ce qui simule
  une prévision météo parfaite ;
- `--require-weather` : supprime de l'entraînement et de l'évaluation les lignes
  dont les variables météo sont manquantes (par exemple les derniers jours
  non encore publiés par ERA5). Sans cette option, ces lignes restent dans le
  test et peuvent fausser les scores de certains modèles, notamment XGBoost et
  la régression linéaire ;
- `--drop-features` : retire des variables (test d'ablation), par exemple
  `--drop-features month_sin month_cos is_ramadan` ;
- `--skip-uncertainty` : désactive les intervalles quantiles et conformalisés ;
- `--loco` : active l'évaluation leave-one-city-out ;
- `--seed` : graine aléatoire, par défaut `42` ;
- `--output-dir` : dossier de sortie, par défaut `Data\`.

Exemples :

```powershell
python Scripts\train_temporal_models.py
python Scripts\train_temporal_models.py --target pm10_ug_m3 --horizons 1 24 --loco
python Scripts\train_temporal_models.py --future-weather --n-splits 4
python Scripts\train_temporal_models.py --require-weather --loco
python Scripts\train_temporal_models.py --require-weather --drop-features month_sin month_cos is_ramadan
```

## Préparation et variables

Pour chaque ville ou station, le script :

- convertit la colonne temporelle, arrondit à l'heure et agrège les doublons
  d'un même groupe et d'une même heure par moyenne ;
- reconstruit une grille horaire complète, en laissant les valeurs absentes
  manquantes ;
- crée les retards de la cible à `0`, `1`, `2`, `3`, `6`, `12`, `24`, `48` et
  `168` heures ;
- crée les moyennes et écarts-types glissants sur `6`, `24` et `168` heures ;
- utilise les variables météo disponibles parmi `temperature_2m`,
  `relative_humidity_2m`, `dew_point_2m`, `precipitation`,
  `surface_pressure`, `cloud_cover`, `wind_speed_10m`,
  `wind_direction_10m`, `wind_gusts_10m` et `shortwave_radiation` ;
- encode la direction du vent par sinus et cosinus, et ajoute les encodages
  cycliques de l'heure, du jour de la semaine et du mois ;
- ajoute les indicateurs de week-end et de Ramadan ainsi que des indicateurs
  one-hot pour les groupes ;
- détecte automatiquement les colonnes contenant `dust` ou `aerosol` et peut
  ajouter les colonnes demandées avec `--extra-features`.

La cible est la valeur du groupe à `t+h`. La validation est chronologique :
les fenêtres d'entraînement sont croissantes, les blocs de test sont
successifs et un écart temporel est conservé entre entraînement et test. Le
script compare une référence de persistance, une régression linéaire, une
Random Forest et XGBoost si XGBoost est disponible. Les scores comprennent
MAE, RMSE, R² et des métriques de dépassement de seuil.

## Incertitude

Sauf avec `--skip-uncertainty`, le script ajuste des modèles de régression
quantile pour les quantiles `q10`, `q50` et `q90` par défaut. Le dernier 15 % de
la période d'entraînement est conservé pour calibrer les intervalles par
régression quantile conformalisée (CQR). La correction conformalisée est
calculée à partir des scores de calibration, puis appliquée aux bornes. Les
valeurs et bornes négatives sont ramenées à zéro. Pour les séries trop petites,
les intervalles peuvent être omis faute de données de calibration suffisantes.

## Évaluation leave-one-city-out

Avec `--loco`, chaque ville est tenue à l'écart du jeu d'entraînement puis
évaluée sur sa période de test. Le script compare une variante avec historique
(retards et fenêtres glissantes) et une variante sans historique, en plus de la
référence de persistance. Le modèle utilisé est XGBoost s'il est disponible,
sinon Random Forest.

## Fichiers de sortie

Dans le dossier indiqué par `--output-dir`, le script écrit :

- `temporal_v2_comparison.csv` : scores agrégés par horizon, pli et modèle,
  avec comparaison à la persistance ;
- `temporal_v2_by_group.csv` : scores par ville ou autre groupe et par horizon
  et modèle ;
- `temporal_v2_predictions.csv` : prédictions, valeurs réelles, seuils,
  horizons et plis, y compris la persistance et les modèles entraînés ;
- `temporal_v2_uncertainty.csv` : couverture empirique, largeur moyenne et
  perte pinball des intervalles quantiles bruts et conformalisés, lorsque les
  intervalles ont pu être calculés ;
- `temporal_v2_loco.csv` : résultats leave-one-city-out, uniquement lorsque
  `--loco` est utilisé et qu'au moins une évaluation est possible.

Les fichiers CSV générés sont exclus du dépôt par `.gitignore`.

## Données et mesures de station

Sans `--start-date`, le téléchargeur récupère une fenêtre récente de 92 jours.
Pour télécharger un historique plus long, utilisez `--start-date` comme décrit
dans le README principal. Les données combinent la qualité de l'air modélisée
CAMS avec la météo ERA5. Pour évaluer des mesures de station, fournir un CSV
horaire contenant au minimum la colonne de groupe, la colonne temporelle et la
cible, puis adapter `--group`, `--datetime` et `--target` si nécessaire.

## Expérience LSTM

Un comparatif expérimental indépendant est disponible dans
`Scripts/compare_lstm.py`. Il utilise une fenêtre des 168 heures précédentes
(PM2.5 et météo) et évalue les horizons +1 h, +6 h et +24 h avec les mêmes
plis temporels walk-forward que le script principal. Les fenêtres d'entraînement
se chevauchent presque entièrement; par défaut, le script n'entraîne donc que
sur une origine sur six. Toutes les origines de test sont évaluées.

PyTorch est une dépendance optionnelle pour cette expérience :

```powershell
pip install torch
python Scripts\compare_lstm.py --input Data\morocco_city_pollution_weather_hourly.csv
```

Le résultat est écrit dans `Data/temporal_lstm_comparison.csv`. L'expérience
initiale sur l'historique complet est enregistrée dans ce fichier avec une
fenêtre de 168 h, 5 époques et l'accélération CUDA disponible. Comparez le LSTM
aux modèles du script principal seulement après les avoir évalués sur la même
période de test; le fichier `temporal_v2_comparison.csv` actuellement présent
correspond à une période plus courte.
