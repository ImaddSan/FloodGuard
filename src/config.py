# -*- coding: utf-8 -*-
"""Chargement de la configuration (`configs/config.yaml`) et constantes partagées."""

from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = ROOT_DIR / "configs"
CONFIG_PATH = CONFIGS_DIR / "config.yaml"

DEFAULT_CONFIG: dict = {
    "seed": 42,
    "samples": 20000,
    "paths": {
        "base_dir": "data_defi1",
        "html_dashboard": "floodguard_benin_dashboard.html",
        "docs_dir": "docs",
    },
    "blend_weights": {"lgb": 0.35, "xgb": 0.35, "cat": 0.30},
    "features": {
        "numeric": [
            "flow_acc",
            "slope",
            "twi",
            "hand_m",
            "dist_water_km",
            "precip_mean",
            "precip_max",
            "precip_anomaly",
            "precip_lag1",
            "precip_lag3",
            "precip_lag7",
            "precip_lag14",
            "precip_cum3",
            "precip_cum7",
            "precip_cum14",
        ],
        "categorical": ["landcover"],
        "scaled_by_rain_scenario": [
            "precip_mean",
            "precip_max",
            "precip_lag1",
            "precip_lag3",
            "precip_lag7",
            "precip_lag14",
            "precip_cum3",
            "precip_cum7",
            "precip_cum14",
        ],
    },
    "training": {"n_estimators": 250, "quick_n_estimators": 120, "n_splits": 5, "learning_rate": 0.04},
    "zones": {
        "Littoral": ["Littoral", "Atlantique", "Mono"],
        "Sud / Ouémé": ["Ouémé", "Plateau", "Couffo", "Zou", "Collines"],
        "Nord / Niger": ["Alibori", "Borgou", "Atacora", "Donga"],
    },
    "thresholds": {
        "zones": {"Littoral": 0.0, "Sud / Ouémé": 0.0, "Nord / Niger": 0.0},
    },
    "alerts": {
        "levels": ["Risque Faible", "Vigilance Jaune", "Vigilance Orange", "Alerte Rouge"],
        "sms_min_level": "Vigilance Orange",
        "cooldown_hours": 12,
        "hysteresis_margin": 0.9,
        "sms_max_length": 320,
        "default_language": "fr",
        "languages": ["fr"],
        "templates": {
            "fr": {
                "Alerte Rouge": "FLOODGUARD URGENCE - {commune} : risque d'inondation très élevé ({score}%).",
                "Vigilance Orange": "FLOODGUARD ALERTE - {commune} : risque d'inondation élevé ({score}%).",
                "Vigilance Jaune": "FLOODGUARD VIGILANCE - {commune} : risque d'inondation modéré ({score}%).",
                "Risque Faible": "FLOODGUARD - {commune} : risque d'inondation faible ({score}%).",
            }
        },
    },
}


def _deep_update(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


@lru_cache(maxsize=8)
def load_config(path: str | None = None) -> dict:
    """Charge la configuration YAML (fusionnée avec les valeurs par défaut)."""
    cfg_path = Path(path) if path else CONFIG_PATH
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if cfg_path.exists():
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        _deep_update(cfg, data)
    return cfg


def reload_config() -> None:
    load_config.cache_clear()


CONFIG = load_config()

# --- Chemins -------------------------------------------------------------
BASE_DIR = ROOT_DIR / CONFIG["paths"]["base_dir"]
PROCESSED_DIR = BASE_DIR / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DOCS_DIR = ROOT_DIR / CONFIG["paths"]["docs_dir"]

DATA_PATH = PROCESSED_DIR / "dataset_advanced.parquet"
PREDICTIONS_PATH = PROCESSED_DIR / "predictions.parquet"
MODEL_PATH = PROCESSED_DIR / "ensemble_flood_model.pkl"
METRICS_PATH = PROCESSED_DIR / "metrics.json"
SHAP_PATH = PROCESSED_DIR / "shap_importance.json"
SHAP_ZONE_PATH = PROCESSED_DIR / "shap_by_zone.json"
DASHBOARD_JSON = PROCESSED_DIR / "dashboard_data.json"
REAL_DATA_PATH = PROCESSED_DIR / "real_dataset.parquet"
SIM_SAMPLE_PATH = PROCESSED_DIR / "simulation_sample.parquet"
ALERT_STATE_PATH = PROCESSED_DIR / "alert_state.json"
HTML_PATH = ROOT_DIR / CONFIG["paths"]["html_dashboard"]

# --- Features & pondérations ---------------------------------------------
FEATURE_COLS = list(CONFIG["features"]["numeric"])
CAT_FEATURES = list(CONFIG["features"]["categorical"])
RAIN_SCENARIO_COLS = list(CONFIG["features"]["scaled_by_rain_scenario"])
BLEND_WEIGHTS = dict(CONFIG["blend_weights"])
TRAINING_CONFIG = dict(CONFIG["training"])

# --- Zones -----------------------------------------------------------------
ZONE_BY_DEPARTMENT = {dept: zone for zone, depts in CONFIG["zones"].items() for dept in depts}
ALERT_CONFIG = CONFIG["alerts"]

# --- Libellés --------------------------------------------------------------
FEATURE_LABELS = {
    "flow_acc": "Accumulation d'écoulement",
    "slope": "Pente du terrain",
    "twi": "TWI (indice d'humidité)",
    "hand_m": "HAND (hauteur au-dessus du lit)",
    "dist_water_km": "Distance au cours d'eau",
    "precip_mean": "Pluie moyenne (CHIRPS)",
    "precip_max": "Pluie maximale (CHIRPS)",
    "precip_anomaly": "Anomalie de pluie (z-score)",
    "precip_lag1": "Pluie J-1 (CHIRPS)",
    "precip_lag3": "Pluie J-3 (CHIRPS)",
    "precip_lag7": "Pluie J-7 (CHIRPS)",
    "precip_lag14": "Pluie J-14 (CHIRPS)",
    "precip_cum3": "Cumul pluie 3 jours",
    "precip_cum7": "Cumul pluie 7 jours",
    "precip_cum14": "Cumul pluie 14 jours",
    "landcover": "Occupation du sol (ESA)",
}

LANDCOVER_LABELS = {
    "10": "Arbres / Forêt",
    "20": "Arbustes",
    "30": "Prairie",
    "40": "Cultures",
    "50": "Bâti / Urbain",
    "80": "Zones Humides / Eau",
}

# Communes de référence (nom, département, lat, lon, population approx.)
COMMUNES = [
    ("Cotonou", "Littoral", 6.3703, 2.3964, 680000),
    ("Sô-Ava", "Ouémé", 6.4711, 2.4183, 120000),
    ("Porto-Novo", "Ouémé", 6.4969, 2.6289, 270000),
    ("Adjohoun", "Ouémé", 6.6958, 2.4561, 75000),
    ("Grand-Popo", "Mono", 6.2804, 1.8386, 60000),
    ("Athiémé", "Mono", 6.5683, 1.6708, 55000),
    ("Lokossa", "Mono", 6.6387, 1.7167, 105000),
    ("Abomey-Calavi", "Atlantique", 6.4485, 2.3557, 450000),
    ("Ouidah", "Atlantique", 6.3631, 2.0851, 95000),
    ("Allada", "Atlantique", 6.6655, 2.1514, 130000),
    ("Bohicon", "Zou", 7.1782, 2.0667, 175000),
    ("Zagnanado", "Zou", 7.2343, 2.3920, 62000),
    ("Abomey", "Zou", 7.1822, 1.9912, 90000),
    ("Dassa-Zoumé", "Collines", 7.7816, 2.1839, 112000),
    ("Savalou", "Collines", 7.9286, 1.9756, 100000),
    ("Savè", "Collines", 8.0342, 2.4858, 100000),
    ("Parakou", "Borgou", 9.3371, 2.6303, 250000),
    ("Bembèrèkè", "Borgou", 10.2283, 2.6634, 55000),
    ("N'Dali", "Borgou", 9.8611, 2.7189, 55000),
    ("Malanville", "Alibori", 11.8683, 3.3833, 170000),
    ("Kandi", "Alibori", 11.1342, 2.9386, 110000),
    ("Banikoara", "Alibori", 11.2983, 2.4383, 95000),
    ("Natitingou", "Atacora", 10.3042, 1.3796, 104000),
    ("Tanguiéta", "Atacora", 10.6216, 1.2660, 45000),
    ("Djougou", "Donga", 9.7085, 1.6660, 260000),
    ("Ouaké", "Donga", 9.6614, 1.3844, 30000),
    ("Aplahoué", "Couffo", 6.9333, 1.6833, 90000),
    ("Dogbo", "Couffo", 6.8000, 1.7833, 60000),
    ("Sakété", "Plateau", 6.7363, 2.6585, 80000),
    ("Pobè", "Plateau", 6.9803, 2.6644, 70000),
    ("Kétou", "Plateau", 7.3633, 2.6000, 80000),
]

COMMUNE_BY_NAME = {
    name: {"commune": name, "department": dept, "lat": lat, "lon": lon, "population": pop}
    for name, dept, lat, lon, pop in COMMUNES
}
