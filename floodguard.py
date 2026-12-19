# -*- coding: utf-8 -*-
"""FloodGuard Bénin — point d'entrée CLI du pipeline complet.

Le code vit dans le package `src/` (data, features, models, explain, alerts, viz, reporting).
Ce fichier garde la commande historique et ré-exporte les symboles pour compatibilité.

Usage :
    python floodguard.py                 # pipeline complet
    python floodguard.py --quick         # version rapide
    python floodguard.py --download      # télécharge aussi CHIRPS v3 et HydroSHEDS
"""

from __future__ import annotations

import os

# Un seul thread par défaut : évite les conflits OpenMP entre LightGBM / XGBoost / CatBoost.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse

from src.alerts.levels import ACTION_BY_LEVEL, level_for
from src.config import (
    ARTIFACTS_DIR,
    BASE_DIR,
    BLEND_WEIGHTS,
    CAT_FEATURES,
    COMMUNES,
    DASHBOARD_JSON,
    DATA_PATH,
    FEATURE_COLS,
    HTML_PATH,
    LANDCOVER_LABELS,
    METRICS_PATH,
    MODEL_PATH,
    PREDICTIONS_PATH,
    PROCESSED_DIR,
    SHAP_PATH,
    SIM_SAMPLE_PATH,
)
from src.data.synthetic import assign_communes, generate_dataset
from src.explain.shap_explain import compute_shap
from src.features.engineering import _make_feature_frame, make_feature_frame
from src.features.hydrology import compute_twi
from src.models.ensemble import best_f2_threshold, predict_ensemble, train_ensemble
from src.pipeline import load_or_generate_dataset, run_pipeline
from src.reporting.dashboard import build_dashboard_data, update_html_dashboard
from src.viz.plots import make_plots

__all__ = [
    "ACTION_BY_LEVEL",
    "ARTIFACTS_DIR",
    "BASE_DIR",
    "BLEND_WEIGHTS",
    "CAT_FEATURES",
    "COMMUNES",
    "DATA_PATH",
    "DASHBOARD_JSON",
    "FEATURE_COLS",
    "HTML_PATH",
    "LANDCOVER_LABELS",
    "METRICS_PATH",
    "MODEL_PATH",
    "PREDICTIONS_PATH",
    "PROCESSED_DIR",
    "SHAP_PATH",
    "SIM_SAMPLE_PATH",
    "_make_feature_frame",
    "assign_communes",
    "best_f2_threshold",
    "build_dashboard_data",
    "compute_shap",
    "compute_twi",
    "generate_dataset",
    "level_for",
    "load_or_generate_dataset",
    "main",
    "make_feature_frame",
    "make_plots",
    "predict_ensemble",
    "run_pipeline",
    "train_ensemble",
    "update_html_dashboard",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="FloodGuard Bénin — pipeline d'alerte précoce")
    parser.add_argument("--samples", type=int, default=20000, help="Nombre de pixels (défaut 20000)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Entraînement rapide (moins d'itérations)")
    parser.add_argument("--download", action="store_true", help="Télécharge aussi CHIRPS v3 et HydroSHEDS")
    parser.add_argument("--force-data", action="store_true", help="Régénère le dataset synthétique")
    args = parser.parse_args()
    run_pipeline(
        n_samples=args.samples,
        seed=args.seed,
        quick=args.quick,
        do_download=args.download,
        force_data=args.force_data,
    )


if __name__ == "__main__":
    main()
