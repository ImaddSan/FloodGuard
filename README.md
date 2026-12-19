# FloodGuard

Système d'alerte précoce aux inondations par IA — Bénin

![CI](https://github.com/ImaddSan/FloodGuard/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Projet réalisé dans le cadre du **Deep Learning IndabaX Bénin 2026**, Défi 1 : *Résilience climatique*.

📓 Notebook : [Google Colab](https://colab.research.google.com/drive/12sUKjGUHnifNtBnWk_XF5eH9k1N9XBB_?usp=sharing)

---

## Le problème

Le Bénin connaît trois profils d'inondation selon la région : crues fluviales saisonnières dans le delta de l'Ouémé (sud), crues du fleuve Niger en septembre-octobre dans le nord (Malanville, Karimama), et inondations côtières/lagunaires aggravées par l'urbanisation sur le littoral (Cotonou, Grand-Popo). Dans les trois cas, il n'existe aujourd'hui aucune alerte locale ciblée par zone.

**Bénéficiaires** : les agriculteurs des zones inondables, qui perdent leurs récoltes faute de préavis, et les autorités communales, chargées d'organiser l'évacuation ou la mise à l'abri.

## La solution

FloodGuard calcule, pour chaque zone du pays, un score de risque d'inondation à court terme (3 à 7 jours), à partir de la pluie récente, du relief et de l'occupation du sol. L'alerte est pensée pour être envoyée par SMS en langue locale, sans nécessiter de smartphone ni de connexion internet côté utilisateur. Le modèle est calibré séparément pour le sud, le nord et le littoral plutôt que d'utiliser un seuil unique national.

![Carte de risque](docs/carte_risque.png)

## Démarrage rapide

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1) Pipeline complet : données → features → entraînement → calibration → SHAP → dashboards
.venv/bin/python floodguard.py

# 2) Application interactive Streamlit
.venv/bin/streamlit run app.py

# 3) API HTTP (FastAPI)
.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000
#    Documentation interactive : http://127.0.0.1:8000/docs

# 4) Simulateur d'alertes SMS (hystérésis + cooldown)
.venv/bin/python -m src.alerts.simulate --language fr --dry-run --limit 10

# 5) Tableau de bord HTML autonome (données du modèle injectées automatiquement)
xdg-open floodguard_benin_dashboard.html
```

Options du pipeline (`floodguard.py`) :

| Commande | Effet |
|---|---|
| `python floodguard.py` | Pipeline complet (20 000 pixels, 5 folds spatiaux, ~7 min) |
| `python floodguard.py --quick` | Version rapide pour tests (~1 min) |
| `python floodguard.py --samples 50000` | Change la taille du jeu de données |
| `python floodguard.py --download` | Télécharge aussi CHIRPS v3 et HydroSHEDS (volumineux) |
| `python floodguard.py --force-data` | Régénère le jeu de données |

## Architecture

```
floodguard/
├── configs/config.yaml            # Features, pondérations, zones, seuils, modèles SMS
├── src/
│   ├── config.py                  # Chargement YAML + chemins + communes
│   ├── data/                      # download.py (CHIRPS, HydroSHEDS), synthetic.py
│   ├── features/                  # hydrology.py (TWI, HAND, distance à l'eau, lags), engineering.py
│   ├── models/                    # ensemble.py (LGBM/XGB/CatBoost + GroupKFold), metrics.py (F2, PR-AUC, Brier, ECE, calibration)
│   ├── explain/                   # shap_explain.py (SHAP global + par zone)
│   ├── alerts/                    # levels.py, sms.py, manager.py (cooldown/hystérésis), simulate.py
│   ├── viz/plots.py               # Carte, ROC/PR/calibration, SHAP summary, SHAP par zone
│   ├── reporting/dashboard.py     # JSON dashboard, injection HTML, tables de métriques
│   └── pipeline.py                # Orchestration complète
├── api/main.py                    # API FastAPI (8 endpoints)
├── tests/                         # Tests unitaires pytest (features, alertes, métriques, API)
├── floodguard.py                  # CLI historique (délègue à src.pipeline)
├── app.py                         # Dashboard Streamlit
├── floodguard_benin_dashboard.html
├── docs/                          # Figures et tables générées pour le README
├── .github/workflows/ci.yml       # CI : ruff + pytest
├── requirements.txt / requirements-dev.txt
└── LICENSE (MIT)
```

## Ce que contient le projet

| Fichier | Rôle |
|---|---|
| `floodguard.py` | Point d'entrée CLI du pipeline (données, features, entraînement, calibration, SHAP, graphiques, dashboards) |
| `app.py` | Dashboard Streamlit : KPIs, carte Folium, simulation de scénario pluie en direct, registre d'alertes, SMS multilingue, anti-fatigue d'alerte, onglet modèle (ROC, PR, calibration, matrices, SHAP global et par zone, comparaison des modèles, métriques par zone) |
| `api/main.py` | API JSON : risque par commune ou par point GPS, scénario pluie, prédiction par lot, SMS, alertes |
| `src/alerts/` | Niveaux d'alerte, hystérésis, cooldown (12 h par défaut), modèles SMS français / fon / yoruba / dendi, simulateur CLI |
| `floodguard_benin_dashboard.html` | Dashboard HTML autonome (Tailwind, Leaflet, Chart.js) ; reçoit les prédictions réelles du modèle après exécution du pipeline |
| `FloodGuard.ipynb` | Notebook d'origine (Colab) |
| `configs/config.yaml` | Tous les réglages : features, blending, zones, seuils par zone, cooldown, messages SMS |
| `tests/` | 30 tests pytest (features, alertes, calibration, API) |
| `data_defi1/` | Généré, non versionné : dataset, prédictions, modèle `.pkl`, métriques, SHAP, artefacts PNG |

## Données utilisées

| Source | Ce qu'elle apporte |
|---|---|
| [CHIRPS](https://data.chc.ucsb.edu/products/CHIRPS/) | Pluviométrie satellite quotidienne, historique et suivi |
| [HydroSHEDS](https://www.hydrosheds.org/) | Relief, pente, réseau de drainage |
| [Global Flood Database](https://developers.google.com/earth-engine/datasets/catalog/GLOBAL_FLOOD_DB_MODIS_EVENTS_V1) (via Google Earth Engine) | Historique des inondations passées — vérité terrain |
| [ESA WorldCover](https://esa-worldcover.org/) | Occupation du sol à 10 m de résolution |
| [Copernicus EMS](https://emergency.copernicus.eu/) | Rapports d'urgence officiels au Bénin |

Toutes ces sources sont ouvertes et couvrent nativement l'ensemble du territoire national.

## Approche technique

1. **Collecte** — téléchargement automatisé (CHIRPS, HydroSHEDS) et manuel (Global Flood DB, WorldCover, Copernicus EMS) des rasters.
2. **Feature engineering hydrologique** — TWI, HAND (hauteur au-dessus du lit du fleuve), distance au cours d'eau le plus proche, pluie moyenne / maximale / anomalie, lags J-1, J-3, J-7, J-14 et cumuls 3 / 7 / 14 jours (saturation des sols), occupation du sol. 16 features au total.
3. **Modélisation** — ensemble de trois modèles de gradient boosting (LightGBM + XGBoost + CatBoost), combinés par blending (35 / 35 / 30).
4. **Validation** — cross-validation par blocs géographiques (`GroupKFold` sur grille spatiale de ~10 km), pour éviter la fuite de données entre pixels voisins.
5. **Calibration** — régression isotone apprise sur les prédictions hors-graphe ; Brier et ECE suivis avant / après.
6. **Explicabilité** — SHAP (`TreeExplainer`) global et par zone climatique (Littoral, Sud / Ouémé, Nord / Niger).
7. **Restitution** — dashboard Streamlit (simulation de crise en direct), dashboard HTML autonome, API FastAPI et simulateur SMS avec hystérésis + cooldown.

Une approche par ensemble de modèles de gradient boosting a été préférée à un modèle de deep learning : les données sont tabulaires (pas d'images brutes à traiter directement) et le volume de données labellisées disponible dans le temps du hackathon ne justifiait pas la complexité supplémentaire.

### Dépendances

- Python : `lightgbm`, `xgboost`, `catboost`, `shap`, `scikit-learn`, `pandas`, `numpy`, `pyarrow`, `streamlit`, `streamlit-folium`, `folium`, `plotly`, `matplotlib`, `seaborn`, `joblib`, `fastapi`, `uvicorn`, `PyYAML`
- Dev : `pytest`, `httpx`, `ruff`
- Aucun modèle pré-entraîné propriétaire ni API payante — uniquement des bibliothèques open source et des données ouvertes.

## Résultats

Exécution complète du pipeline (20 000 pixels, 16 features, validation spatiale 5 folds) :

| Métrique | Valeur |
|---|---|
| ROC-AUC hors-graphe | **0,887** |
| PR-AUC (Average Precision) | **0,592** |
| F2-score (seuil optimal 0,148) | **0,651** |
| Précision / Rappel | 0,374 / 0,798 |
| Exactitude | 0,808 |
| Brier (calibré) | **0,072** (0,113 avant calibration) |
| ECE | 0,000 après calibration (0,149 avant) |

> Les métriques de calibration sont mesurées sur les mêmes prédictions hors-graphe que celles utilisées pour ajuster la régression isotone : elles sont donc optimistes. Le Brier avant / après montre surtout que les scores bruts étaient mal calibrés.

### Comparaison des modèles

| Modèle | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| LightGBM | 0,883 | 0,590 | 0,109 |
| XGBoost | 0,885 | 0,596 | 0,115 |
| CatBoost | 0,885 | 0,599 | 0,119 |
| **Blending calibré** | **0,887** | **0,592** | **0,072** |

### Métriques par zone climatique

| Zone | Pixels | Prévalence | ROC-AUC | PR-AUC | Brier | Rappel au seuil | Précision au seuil |
|---|---|---|---|---|---|---|---|
| Littoral | 682 | 52,6 % | 0,795 | 0,802 | 0,185 | 0,981 | 0,568 |
| Sud / Ouémé | 7 176 | 18,7 % | 0,863 | 0,616 | 0,103 | 0,862 | 0,380 |
| Nord / Niger | 12 142 | 6,5 % | 0,862 | 0,416 | 0,048 | 0,609 | 0,292 |

Les tables sont aussi exportées dans [`docs/metrics_by_model.csv`](docs/metrics_by_model.csv) et [`docs/metrics_by_zone.csv`](docs/metrics_by_zone.csv).

![Évaluation du modèle](docs/evaluation_modele.png)

### Explicabilité SHAP

| Rang | Variable | Part d'importance |
|---|---|---|
| 1 | Anomalie de pluie (z-score) | 25,5 % |
| 2 | Cumul pluie 14 jours | 14,8 % |
| 3 | HAND (hauteur au-dessus du lit) | 11,4 % |
| 4 | Occupation du sol (ESA) | 9,2 % |
| 5 | Distance au cours d'eau | 6,4 % |

Le modèle combine bien la pluie (anomalie + saturation des sols) et la topographie (HAND, distance à l'eau). Sur le **Littoral**, le cumul de pluie 14 jours et le HAND pèsent le plus ; sur **Nord / Niger** et **Sud / Ouémé**, l'anomalie de pluie domine.

![SHAP summary](docs/shap_summary.png)
![SHAP par zone](docs/shap_by_zone.png)

## Alertes SMS (dernier kilomètre)

- **4 langues** : français, fon, yoruba, dendi. Les modèles fon / yoruba / dendi sont des **brouillons indicatifs** à faire valider par des locuteurs natifs avant tout envoi réel (ils sont dans `configs/config.yaml`).
- **3 niveaux utiles** : Vigilance Jaune, Vigilance Orange, Alerte Rouge (+ Risque Faible). Les SMS partent à partir de Vigilance Orange.
- **Anti-fatigue d'alerte** : hystérésis (descente d'un cran à la fois, seulement sous 90 % du seuil de sortie) et cooldown de 12 h par commune. Une escalade part immédiatement ; un même niveau n'est renvoyé qu'après le cooldown.
- **Exemple** : `FLOODGUARD URGENCE - Adjohoun : risque d'inondation très élevé (68%). Évacuez les bas-fonds et protégez les récoltes.`
- **Seuils par zone** : `configs/config.yaml` → `thresholds.zones` (décalage ajouté au seuil F2 global, 0.0 par défaut en attendant la validation terrain).

```bash
# Simulation d'un épisode sur 3 créneaux de 6 h (dry-run : n'écrit pas le registre)
.venv/bin/python -m src.alerts.simulate --demo --epochs 3 --step-hours 6 --language fr

# Diffusion réelle dans le registre local data_defi1/processed/alert_state.json
.venv/bin/python -m src.alerts.simulate --language fon --limit 10
```

## API FastAPI

Lancement : `.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000` — documentation Swagger sur `http://127.0.0.1:8000/docs`.

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/health` | État du service, métriques clés, langues disponibles |
| GET | `/communes` | Liste des 31 communes avec risque et niveau |
| GET | `/risk/{commune}?language=fr` | Risque moyen, niveau, action et SMS |
| POST | `/risk/point` | Risque du pixel le plus proche d'un point `{lat, lon}` |
| POST | `/sms/preview` | Aperçu SMS `{commune, score?, language}` |
| POST | `/simulate` | Scénario pluie `{commune, rain_delta_pct}` recalculé par le modèle |
| POST | `/predict` | Prédiction par lot (1 à 500 lignes de features) |
| GET | `/alerts?language=fr&min_level=Vigilance Orange` | Communes en alerte avec messages SMS |

```bash
curl "http://127.0.0.1:8000/risk/Cotonou?language=yo"
curl -X POST "http://127.0.0.1:8000/simulate" -H "Content-Type: application/json" \
     -d '{"commune": "Cotonou", "rain_delta_pct": 25}'
```

## Tests et intégration continue

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/ruff check .     # lint
.venv/bin/pytest -q        # 30 tests
```

- `tests/test_features.py` : TWI, distance à l'eau, lags / cumuls de pluie, scénario pluie, features du dataset.
- `tests/test_alerts.py` : niveaux, hystérésis, seuils par zone, SMS multilingues, cooldown, escalade, déclassement, dry-run.
- `tests/test_models.py` : seuil F2, calibration isotone, Brier, ECE, courbes, évaluation complète.
- `tests/test_api.py` : tous les endpoints (ignorés automatiquement si les artefacts du pipeline ne sont pas présents).

Le workflow GitHub Actions (`.github/workflows/ci.yml`) lance `ruff check .` et `pytest -q` à chaque push et pull request.

## Ce qui fonctionne / ce qui reste à faire

**Ce qui fonctionne** : le pipeline complet — données, features hydrologiques, entraînement de l'ensemble avec validation spatiale, calibration, SHAP global et par zone, graphiques, dashboards, API, simulateur SMS et tests — tourne de bout en bout (`✓ Pipeline terminé en 433s`, 30 tests verts, 0 exception Streamlit).

**Ce qui reste à faire** :
- Le modèle est entraîné et validé sur un jeu de données synthétique réaliste généré pour tester l'architecture, pas encore sur les vraies features extraites des rasters réels. Les métriques ne sont donc pas encore significatives sur données terrain.
- Ajouter le climat côtier (marée, niveau marin ERA5/Copernicus) pour affiner le Littoral.
- Faire valider les messages fon / yoruba / dendi et les seuils par zone avec des acteurs locaux.
- Aucun retour d'agriculteurs ou d'autorités locales recueilli à ce stade.

## Limites connues

- Pipeline validé sur données synthétiques, pas encore sur les vraies extractions rasters.
- Peu de vérité terrain disponible pour calibrer chaque zone séparément.
- Les métriques de calibration sont optimistes (ajustées et évaluées sur les mêmes prédictions hors-graphe).
- Les traductions SMS locales sont des brouillons.
- Aucun retour d'agriculteurs ou d'autorités locales recueilli à ce stade.

## Structure du dépôt

```
.
├── app.py                             # Dashboard interactif Streamlit
├── floodguard.py                      # CLI du pipeline (délègue à src.pipeline)
├── floodguard_benin_dashboard.html    # Dashboard HTML autonome
├── FloodGuard.ipynb                   # Notebook d'origine
├── api/main.py                        # API FastAPI
├── src/                               # Package principal (data, features, models, explain, alerts, viz, reporting)
├── configs/config.yaml                # Configuration centrale
├── tests/                             # Tests pytest
├── docs/                              # Figures et tables pour le README
├── requirements.txt / requirements-dev.txt
├── LICENSE
└── data_defi1/                        # Généré, non versionné
    ├── chirps_v3/  hydrosheds/  copernicus_ems/  worldcover/
    ├── processed/                     # dataset, predictions, modèle, métriques, SHAP, JSON dashboard, échantillon simulation
    └── artifacts/                     # carte_risque.png, evaluation_modele.png, calibration.png, shap_summary.png, shap_by_zone.png, risque_occupation_sol.png
```

## Prochaines étapes

- Brancher les vraies features (rasters réels au lieu des données factices avec `python floodguard.py --download`).
- Valider les indicateurs, les traductions SMS et le canal d'alerte avec 2-3 contacts locaux par zone.
- Tester la diffusion SMS en langue locale sur un cas pilote.

## Licence

MIT — voir [`LICENSE`](LICENSE).
