# -*- coding: utf-8 -*-
"""Orchestration du pipeline complet FloodGuard."""

from __future__ import annotations

import shutil
import time

import pandas as pd

from src.alerts.levels import ACTION_BY_LEVEL, level_for
from src.config import (
    ARTIFACTS_DIR,
    CAT_FEATURES,
    CONFIG,
    DATA_PATH,
    DOCS_DIR,
    FEATURE_COLS,
    HTML_PATH,
    MODEL_PATH,
    PREDICTIONS_PATH,
    PROCESSED_DIR,
    SIM_SAMPLE_PATH,
)
from src.data.download import download_open_data
from src.data.rasters import load_real_dataset, real_dataset_available
from src.data.synthetic import generate_dataset
from src.explain.shap_explain import compute_shap
from src.models.ensemble import predict_ensemble, train_ensemble
from src.reporting.dashboard import build_dashboard_data, export_metrics_tables, update_html_dashboard
from src.viz.plots import make_plots

__all__ = ["copy_docs_artifacts", "ensure_dirs", "load_or_generate_dataset", "run_pipeline"]

DOC_IMAGES = (
    "carte_risque.png",
    "evaluation_modele.png",
    "calibration.png",
    "risque_occupation_sol.png",
    "shap_summary.png",
    "shap_by_zone.png",
)


def ensure_dirs() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def load_or_generate_dataset(
    n_samples: int = 20000, seed: int = 42, force: bool = False
) -> pd.DataFrame:
    """Charge le dataset existant ou le régénère s'il est absent/incomplet.

    Si un jeu de données réel (rasters Sentinel-1/CHIRPS/SRTM) est présent
    dans ``REAL_DATA_PATH`` et que ``force`` est False, il est utilisé en
    priorité. Sinon, repli sur le dataset synthétique.
    """
    ensure_dirs()
    required = FEATURE_COLS + CAT_FEATURES + ["target"]
    if not force and real_dataset_available():
        try:
            df = load_real_dataset()
            missing = [col for col in required if col not in df.columns]
            if not missing:
                print(f"Dataset réel chargé : {len(df):,} pixels, prévalence = {df['target'].mean():.1%}")
                return df
            print(f"Dataset réel incomplet ({', '.join(missing)}) : repli synthétique.")
        except Exception as exc:  # noqa: BLE001
            print(f"Chargement réel impossible ({exc}) : repli synthétique.")
    if DATA_PATH.exists() and not force:
        df = pd.read_parquet(DATA_PATH)
        missing = [col for col in required if col not in df.columns]
        if not missing:
            return df
        print(f"Dataset incomplet ({', '.join(missing)}) : régénération…")
    df = generate_dataset(n_samples=n_samples, seed=seed)
    df.to_parquet(DATA_PATH, index=False)
    print(
        f"Dataset généré : {len(df):,} pixels, {df.shape[1]} colonnes, "
        f"prévalence inondation = {df['target'].mean():.1%}"
    )
    return df


def copy_docs_artifacts() -> list[str]:
    """Copie les figures clés dans `docs/` pour le README."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in DOC_IMAGES:
        src = ARTIFACTS_DIR / name
        if src.exists():
            shutil.copy2(src, DOCS_DIR / name)
            copied.append(name)
    return copied


def run_pipeline(
    n_samples: int | None = None,
    seed: int | None = None,
    quick: bool = False,
    do_download: bool = False,
    force_data: bool = False,
    verbose: bool = True,
) -> dict:
    """Exécute : données → features → entraînement → calibration → SHAP → graphiques → dashboards."""
    t0 = time.time()
    n_samples = int(n_samples or CONFIG["samples"])
    seed = int(CONFIG["seed"] if seed is None else seed)
    ensure_dirs()
    if do_download:
        download_open_data()
    df = load_or_generate_dataset(n_samples=n_samples, seed=seed, force=force_data)
    bundle = train_ensemble(df, quick=quick, seed=seed)

    preds = predict_ensemble(bundle, df)
    df["risk_score"] = preds["blend"].round(5)
    df["risk_score_raw"] = preds["blend_raw"].round(5)
    df["score_lgb"] = preds["lgb"].round(5)
    df["score_xgb"] = preds["xgb"].round(5)
    df["score_cat"] = preds["cat"].round(5)
    threshold = bundle["threshold"]
    df["alert_level"] = [level_for(s, threshold) for s in df["risk_score"]]
    df["action"] = df["alert_level"].map(ACTION_BY_LEVEL)
    df.to_parquet(PREDICTIONS_PATH, index=False)

    # Échantillon compact pour la simulation de scénario en direct dans l'application
    sim_cols = (
        ["lat", "lon", "department", "commune"] + FEATURE_COLS + CAT_FEATURES + ["target", "risk_score"]
    )
    df[sim_cols].sample(n=min(6000, len(df)), random_state=7).reset_index(drop=True).to_parquet(
        SIM_SAMPLE_PATH, index=False
    )

    shap_result = compute_shap(df, bundle)
    metrics = bundle["metrics"]
    export_metrics_tables(metrics)
    make_plots(df, shap_result=shap_result, metrics=metrics)
    data = build_dashboard_data(df, bundle)
    update_html_dashboard(data)
    copy_docs_artifacts()

    if verbose:
        print(f"✓ Pipeline terminé en {time.time() - t0:.1f}s")
        print(f"  Prédictions : {PREDICTIONS_PATH}")
        print(f"  Modèle      : {MODEL_PATH}")
        print(f"  Dashboard   : {HTML_PATH.name} mis à jour")
    return {"predictions": df, "bundle": bundle, "dashboard": data, "shap": shap_result}
