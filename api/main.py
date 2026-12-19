# -*- coding: utf-8 -*-
"""API FastAPI FloodGuard Bénin.

Lancement :
    uvicorn api.main:app --host 127.0.0.1 --port 8000
    # ou : python -m api.main

Endpoints principaux :
    GET  /health                 état du service et du modèle
    GET  /communes               liste des communes avec leur risque
    GET  /risk/{commune}         risque, niveau, action et SMS pour une commune
    POST /risk/point             risque du pixel le plus proche d'un point (lat, lon)
    POST /sms/preview            aperçu SMS multilingue
    POST /simulate               scénario pluie (+X %) pour une commune
    POST /predict                prédiction par lot de features
    GET  /alerts                 communes au-dessus d'un niveau, avec SMS
"""

from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.alerts.levels import (
    ACTION_BY_LEVEL,
    LEVELS,
    level_for,
    level_index,
    threshold_for_zone,
    zone_for_department,
)
from src.alerts.sms import available_languages, render_sms
from src.config import (
    CAT_FEATURES,
    DASHBOARD_JSON,
    FEATURE_COLS,
    METRICS_PATH,
    MODEL_PATH,
    PREDICTIONS_PATH,
    SIM_SAMPLE_PATH,
)
from src.features.engineering import apply_rain_scenario
from src.models.ensemble import predict_ensemble

app = FastAPI(
    title="FloodGuard Bénin API",
    version="2.0.0",
    description=(
        "Scores de risque d'inondation, niveaux d'alerte et messages SMS multilingues. "
        "Projet Deep Learning IndabaX Bénin 2026 — Défi 1 Résilience climatique."
    ),
)

REQUIRED_FEATURES = FEATURE_COLS + CAT_FEATURES


# ---------------------------------------------------------------------------
# Chargement paresseux des artefacts
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_bundle() -> dict:
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def get_dashboard() -> dict:
    import json

    return json.loads(DASHBOARD_JSON.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_predictions() -> pd.DataFrame:
    return pd.read_parquet(PREDICTIONS_PATH)


@lru_cache(maxsize=1)
def get_sim_sample() -> pd.DataFrame:
    return pd.read_parquet(SIM_SAMPLE_PATH)


def _require_artifacts() -> None:
    missing = [
        path.name
        for path in (MODEL_PATH, DASHBOARD_JSON, PREDICTIONS_PATH, METRICS_PATH, SIM_SAMPLE_PATH)
        if not path.exists()
    ]
    if missing:
        raise HTTPException(
            status_code=503,
            detail=f"Artefacts manquants ({', '.join(missing)}) : lance d'abord `python floodguard.py`.",
        )


def _check_language(language: str) -> str:
    langs = available_languages()
    if language not in langs:
        raise HTTPException(status_code=400, detail=f"Langue inconnue : {language}. Disponibles : {langs}")
    return language


def _find_commune(commune: str) -> dict:
    rows = get_dashboard().get("communes", [])
    target = commune.strip().lower()
    for row in rows:
        if row["commune"].lower() == target:
            return row
    raise HTTPException(status_code=404, detail=f"Commune inconnue : {commune}")


def _zone_threshold(department: str) -> tuple[str, float]:
    zone = zone_for_department(department)
    base = float(get_dashboard()["threshold"])
    return zone, threshold_for_zone(zone, base)


# ---------------------------------------------------------------------------
# Schémas
# ---------------------------------------------------------------------------
class PointRequest(BaseModel):
    lat: float = Field(..., ge=6.0, le=12.8)
    lon: float = Field(..., ge=1.4, le=4.0)
    language: str = "fr"


class SmsPreviewRequest(BaseModel):
    commune: str
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    language: str = "fr"


class SimulateRequest(BaseModel):
    commune: str
    rain_delta_pct: float = Field(default=25.0, ge=-50.0, le=150.0)
    language: str = "fr"


class BatchPredictRequest(BaseModel):
    rows: list[dict[str, float | int | str]] = Field(..., min_length=1, max_length=500)
    language: str = "fr"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    artifacts_ok = all(
        path.exists() for path in (MODEL_PATH, DASHBOARD_JSON, PREDICTIONS_PATH, METRICS_PATH, SIM_SAMPLE_PATH)
    )
    payload = {
        "status": "ok" if artifacts_ok else "artifacts_missing",
        "model_loaded": MODEL_PATH.exists(),
        "languages": available_languages(),
        "levels": LEVELS,
    }
    if artifacts_ok:
        metrics = get_bundle()["metrics"]
        payload["generated_at"] = get_dashboard().get("generated_at")
        payload["metrics"] = {
            "roc_auc": round(metrics["roc_auc_oof"], 3),
            "pr_auc": round(metrics["average_precision"], 3),
            "f2_score": round(metrics["f2_score"], 3),
            "brier": round(metrics.get("brier", 0.0), 3),
            "threshold": round(metrics["best_threshold_f2"], 3),
            "samples": metrics["n_samples"],
        }
    return payload


@app.get("/communes")
def list_communes() -> dict:
    _require_artifacts()
    data = get_dashboard()
    base = float(data["threshold"])
    rows = []
    for row in data.get("communes", []):
        thr = threshold_for_zone(row.get("zone"), base)
        rows.append(
            {
                "commune": row["commune"],
                "department": row["department"],
                "zone": row.get("zone"),
                "lat": row["lat"],
                "lon": row["lon"],
                "risk_mean": row["risk_mean"],
                "level": level_for(float(row["risk_mean"]), thr),
            }
        )
    return {"generated_at": data.get("generated_at"), "count": len(rows), "communes": rows}


@app.get("/risk/{commune}")
def risk_by_commune(commune: str, language: str = Query(default="fr")) -> dict:
    _require_artifacts()
    _check_language(language)
    row = _find_commune(commune)
    zone, threshold = _zone_threshold(row["department"])
    score = float(row["risk_mean"])
    level = level_for(score, threshold)
    return {
        "commune": row["commune"],
        "department": row["department"],
        "zone": zone,
        "lat": row["lat"],
        "lon": row["lon"],
        "population": row.get("population"),
        "risk_mean": row["risk_mean"],
        "risk_max": row["risk_max"],
        "alert_share": row["alert_share"],
        "top_factor": row.get("top_factor"),
        "threshold": round(threshold, 4),
        "level": level,
        "action": ACTION_BY_LEVEL[level],
        "sms": {
            "language": language,
            "message": render_sms(row["commune"], score, level, language=language),
        },
        "generated_at": get_dashboard().get("generated_at"),
    }


@app.post("/risk/point")
def risk_at_point(req: PointRequest) -> dict:
    _require_artifacts()
    _check_language(req.language)
    df = get_predictions()
    d2 = (df["lat"].to_numpy() - req.lat) ** 2 + (df["lon"].to_numpy() - req.lon) ** 2
    idx = int(np.argmin(d2))
    if float(d2[idx]) > 0.09:  # ~0.3 degré
        raise HTTPException(status_code=404, detail="Aucun pixel modèle à moins de 0,3° de ce point.")
    row = df.iloc[idx]
    zone, threshold = _zone_threshold(str(row["department"]))
    score = float(row["risk_score"])
    level = level_for(score, threshold)
    return {
        "lat": round(float(row["lat"]), 4),
        "lon": round(float(row["lon"]), 4),
        "commune": str(row["commune"]),
        "department": str(row["department"]),
        "zone": zone,
        "risk_score": round(score, 4),
        "risk_score_raw": round(float(row.get("risk_score_raw", score)), 4),
        "threshold": round(threshold, 4),
        "level": level,
        "action": ACTION_BY_LEVEL[level],
        "sms": {
            "language": req.language,
            "message": render_sms(str(row["commune"]), score, level, language=req.language),
        },
    }


@app.post("/sms/preview")
def sms_preview(req: SmsPreviewRequest) -> dict:
    _require_artifacts()
    _check_language(req.language)
    row = _find_commune(req.commune)
    zone, threshold = _zone_threshold(row["department"])
    score = float(row["risk_mean"] if req.score is None else req.score)
    level = level_for(score, threshold)
    return {
        "commune": row["commune"],
        "department": row["department"],
        "zone": zone,
        "language": req.language,
        "score": round(score, 4),
        "threshold": round(threshold, 4),
        "level": level,
        "action": ACTION_BY_LEVEL[level],
        "message": render_sms(row["commune"], score, level, language=req.language),
        "sms": render_sms(row["commune"], score, level, language=req.language),
    }


@app.post("/simulate")
def simulate(req: SimulateRequest) -> dict:
    _require_artifacts()
    _check_language(req.language)
    row = _find_commune(req.commune)
    sample = get_sim_sample()
    sub = sample[sample["commune"] == row["commune"]]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Aucun pixel de simulation pour {req.commune}.")
    scenario = apply_rain_scenario(sub, req.rain_delta_pct)
    preds = predict_ensemble(get_bundle(), scenario, threads=4)
    score = float(np.mean(preds["blend"]))
    baseline = float(sub["risk_score"].mean())
    zone, threshold = _zone_threshold(row["department"])
    level = level_for(score, threshold)
    return {
        "commune": row["commune"],
        "department": row["department"],
        "zone": zone,
        "rain_delta_pct": req.rain_delta_pct,
        "n_pixels": int(len(sub)),
        "baseline_score": round(baseline, 4),
        "simulated_score": round(score, 4),
        "delta_score": round(score - baseline, 4),
        "threshold": round(threshold, 4),
        "level": level,
        "action": ACTION_BY_LEVEL[level],
        "sms": {
            "language": req.language,
            "message": render_sms(row["commune"], score, level, language=req.language),
        },
    }


@app.post("/predict")
def predict_batch(req: BatchPredictRequest) -> dict:
    _require_artifacts()
    _check_language(req.language)
    rows = pd.DataFrame(req.rows)
    missing = [col for col in REQUIRED_FEATURES if col not in rows.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Colonnes manquantes : {missing}")
    bundle = get_bundle()
    threshold = float(get_dashboard()["threshold"])
    preds = predict_ensemble(bundle, rows[REQUIRED_FEATURES], threads=1)
    results = []
    for raw, calibrated in zip(preds["blend_raw"], preds["blend"]):
        score = float(calibrated)
        results.append(
            {
                "risk": round(score, 4),
                "risk_raw": round(float(raw), 4),
                "level": level_for(score, threshold),
            }
        )
    return {
        "count": len(results),
        "threshold": round(threshold, 4),
        "language": req.language,
        "results": results,
    }


@app.get("/alerts")
def alerts(
    language: str = Query(default="fr"),
    min_level: str = Query(default="Vigilance Orange"),
) -> dict:
    _require_artifacts()
    _check_language(language)
    if min_level not in LEVELS:
        raise HTTPException(status_code=400, detail=f"Niveau inconnu : {min_level}. Disponibles : {LEVELS}")
    data = get_dashboard()
    base = float(data["threshold"])
    min_idx = level_index(min_level)
    items = []
    by_level = {level: 0 for level in LEVELS}
    for row in data.get("communes", []):
        zone, threshold = _zone_threshold(row["department"])
        score = float(row["risk_mean"])
        level = level_for(score, threshold)
        by_level[level] += 1
        if level_index(level) >= min_idx:
            items.append(
                {
                    "commune": row["commune"],
                    "department": row["department"],
                    "zone": zone,
                    "risk_mean": score,
                    "threshold": round(threshold, 4),
                    "level": level,
                    "action": ACTION_BY_LEVEL[level],
                    "message": render_sms(row["commune"], score, level, language=language),
                }
            )
    items.sort(key=lambda item: item["risk_mean"], reverse=True)
    return {
        "generated_at": data.get("generated_at"),
        "language": language,
        "min_level": min_level,
        "threshold_global": round(base, 4),
        "count": len(items),
        "by_level": by_level,
        "alerts": items,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=False)
