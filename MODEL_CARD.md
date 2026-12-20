# Model Card — FloodGuard

## Modèle

Ensemble de trois classifieurs à gradient boosting (LightGBM, XGBoost, CatBoost)
combinés par moyenne pondérée, puis calibrés par régression isotone sur les
prédictions out-of-fold. Le score final est une probabilité de risque
d'inondation à court terme (3 à 7 jours).

## Données

- 20 000 pixels synthétiques générés pour le Bénin (seed 42), 16 features :
  `precip_7d`, `precip_30d`, `precip_anomaly`, `twi`, `slope`, `elevation`,
  `landcover`, `hand_m`, `dist_water_km`, `precip_lag1/3/7/14`,
  `precip_cum3/7/14`.
- Prévalence positive : 12,5 %.
- Les données réelles (Sentinel-1 SAR, CHIRPS, SRTM) ne sont pas encore branchées ;
  les résultats ci-dessous portent sur des données synthétiques.
- Données réelles prévues : masques Sentinel-1 du lot corrigé du 10 novembre 2026
  (`0` = eau permanente, `1` = pixels inondés, nodata = hors plaine inondable > 15 m),
  CHIRPS quotidien, SRTM, série WSE du lac Nokoué (une station, en mètres, pas de 20 min).

## Métriques (validation croisée 5 folds, scores calibrés)

| Métrique | Valeur |
|---|---|
| ROC-AUC | 0,887 |
| PR-AUC | 0,592 |
| F2-score | 0,651 |
| Précision | 0,374 |
| Rappel | 0,798 |
| F1 | 0,510 |
| Exactitude | 0,808 |
| Brier (après calibration) | 0,072 |
| Seuil optimal (F2) | 0,148 |

Par zone : Littoral (AUC 0,795, rappel 0,981), Sud/Ouémé (0,863, 0,862),
Nord/Niger (0,862, 0,609). Les métriques de calibration sont optimistes car
la calibration est ajustée et évaluée sur les mêmes prédictions out-of-fold.

## Utilisation prévue

- Appuyer la décision humaine (autorités communales, agriculteurs) par un score
  de risque et un niveau d'alerte par zone.
- Génération de SMS multilingues (français, anglais, yoruba, fon) avec
  hystérésis, cooldown 12 h et escalade immédiate.

## Métriques (validation croisée 5 folds, scores calibrés)

| Métrique | Valeur |
|---|---|
| ROC-AUC | 0,887 |
| PR-AUC | 0,592 |
| F2-score | 0,651 |
| Précision | 0,374 |
| Rappel | 0,798 |
| F1 | 0,510 |
| Exactitude | 0,808 |
| Brier (après calibration) | 0,072 |
| Seuil optimal (F2) | 0,148 |

Par zone : Littoral (AUC 0,795, rappel 0,981), Sud/Ouémé (0,863, 0,862),
Nord/Niger (0,862, 0,609). Les métriques de calibration sont optimistes car
la calibration est ajustée et évaluée sur les mêmes prédictions out-of-fold.

## Utilisation prévue

- Appuyer la décision humaine (autorités communales, agriculteurs) par un score
  de risque et un niveau d'alerte par zone.
- Génération de SMS multilingues (français, anglais, yoruba, fon) avec
  hystérésis, cooldown 12 h et escalade immédiate.

## Limites et biais

- Données synthétiques : les performances réelles peuvent différer.
- **Hauteurs d'eau des rivières de l'Ouémé non disponibles** (article en préparation) :
  la validation hydrologique reste partielle et repose sur le lac Nokoué uniquement.
- Doublons d'horodatages dans la série WSE du lac Nokoué (à traiter par médiane,
  sans suppression silencieuse).
- Licence de réutilisation des masques Sentinel-1 / CSV Nokoué non confirmée
  auprès de Noémie Ferdinand (LEGOS) : aucune donnée brute committée ni redistribuée.
- Citation obligatoire pour toute publication de résultats :
  DOI `10.1016/j.ejrh.2025.102965`.
- Faible densité d'événements par zone (biais de classes).
- Les traductions SMS (yoruba, fon) sont des brouillons à valider par des
  locuteurs natifs.
- Le modèle ne remplace pas une expertise locale ni une décision officielle.
