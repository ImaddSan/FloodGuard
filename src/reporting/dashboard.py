# -*- coding: utf-8 -*-
"""Données du dashboard (JSON, HTML autonome) et tables de métriques."""

from __future__ import annotations

import json
import time

import pandas as pd

from src.alerts.levels import ACTION_BY_LEVEL, level_for, zone_for_department
from src.config import (
    CAT_FEATURES,
    COMMUNES,
    DASHBOARD_JSON,
    DOCS_DIR,
    FEATURE_COLS,
    FEATURE_LABELS,
    HTML_PATH,
    LANDCOVER_LABELS,
    METRICS_PATH,
    SHAP_PATH,
)


def _commune_top_factor(group: pd.DataFrame, global_share: dict[str, float]) -> str:
    best, best_score = "twi", -1.0
    for feat in FEATURE_COLS + CAT_FEATURES:
        if feat == "landcover":
            score = global_share.get(feat, 0.0) * (1.0 + 0.5 * float((group["landcover"] == "80").mean()))
        else:
            col = group[feat]
            std = float(col.std()) or 1.0
            z = float((col.mean() - group.attrs.get("national_mean", {}).get(feat, col.mean())) / std)
            score = global_share.get(feat, 0.0) * (1.0 + max(z, 0.0))
        if score > best_score:
            best, best_score = feat, score
    return FEATURE_LABELS.get(best, best)


def build_dashboard_data(df: pd.DataFrame, bundle: dict) -> dict:
    """Agrège prédictions et métriques pour le dashboard HTML/Streamlit."""
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    shap_items = json.loads(SHAP_PATH.read_text(encoding="utf-8"))
    threshold = metrics["best_threshold_f2"]
    global_share = {item["feature"]: item["share"] for item in shap_items}

    df = df.copy()
    df["alert_level"] = [level_for(s, threshold) for s in df["risk_score"]]
    populations = {c[0]: c[4] for c in COMMUNES}
    commune_rows = []
    for (commune, dept), g in df.groupby(["commune", "department"]):
        level = level_for(float(g["risk_score"].mean()), threshold)
        commune_rows.append(
            {
                "commune": commune,
                "department": dept,
                "zone": zone_for_department(dept),
                "lat": round(float(g["lat"].mean()), 4),
                "lon": round(float(g["lon"].mean()), 4),
                "risk_mean": round(float(g["risk_score"].mean()), 4),
                "risk_max": round(float(g["risk_score"].max()), 4),
                "alert_share": round(float((g["risk_score"] >= threshold).mean()), 4),
                "twi": round(float(g["twi"].mean()), 1),
                "slope": round(float(g["slope"].mean()), 1),
                "hand_m": round(float(g["hand_m"].mean()), 1) if "hand_m" in g else None,
                "dist_water_km": round(float(g["dist_water_km"].mean()), 1) if "dist_water_km" in g else None,
                "landcover_label": LANDCOVER_LABELS.get(str(g["landcover"].mode().iloc[0]), "Autre"),
                "population": populations.get(commune, 50000),
                "top_factor": _commune_top_factor(g, global_share),
                "level": level,
                "action": ACTION_BY_LEVEL[level],
            }
        )
    commune_rows.sort(key=lambda r: r["risk_mean"], reverse=True)

    dept_rows = []
    for dept, g in df.groupby("department"):
        dept_rows.append(
            {
                "department": dept,
                "zone": zone_for_department(dept),
                "risk_mean": round(float(g["risk_score"].mean()), 4),
                "alert_share": round(float((g["risk_score"] >= threshold).mean()), 4),
                "n_points": int(len(g)),
            }
        )
    dept_rows.sort(key=lambda r: r["risk_mean"], reverse=True)

    sample = df.sample(n=min(1200, len(df)), random_state=42)
    points = [
        {"lat": round(float(r.lat), 3), "lon": round(float(r.lon), 3), "risk": round(float(r.risk_score), 3)}
        for r in sample.itertuples()
    ]

    data = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "threshold": round(threshold, 3),
        "metrics": {
            "roc_auc": round(metrics["roc_auc_oof"], 3),
            "pr_auc": round(metrics.get("average_precision", 0.0), 3),
            "f2_score": round(metrics["f2_score"], 3),
            "best_threshold": round(threshold, 3),
            "accuracy": round(metrics["accuracy"], 3),
            "precision": round(metrics["precision"], 3),
            "recall": round(metrics["recall"], 3),
            "brier": round(metrics.get("brier", 0.0), 3),
            "samples": metrics["n_samples"],
        },
        "shap_importance": [
            {"feature": item["label"], "value": round(item["importance"], 4), "share": round(item["share"], 4)}
            for item in shap_items
        ],
        "communes": commune_rows,
        "departments": dept_rows,
        "zones": metrics.get("zone_metrics", {}),
        "points": points,
    }
    DASHBOARD_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def update_html_dashboard(data: dict) -> None:
    """Injecte les données réelles du modèle dans le tableau de bord HTML autonome."""
    if not HTML_PATH.exists():
        return
    html = HTML_PATH.read_text(encoding="utf-8")
    start = "/*FLOODGUARD_DATA_START*/"
    end = "/*FLOODGUARD_DATA_END*/"
    if start not in html or end not in html:
        return
    payload = "window.FLOODGUARD_DATA = " + json.dumps(data, ensure_ascii=False) + ";"
    before, rest = html.split(start, 1)
    _, after = rest.split(end, 1)
    HTML_PATH.write_text(before + start + "\n        " + payload + "\n        " + end + after, encoding="utf-8")


def export_metrics_tables(metrics: dict | None = None) -> None:
    """Écrit les tableaux comparatifs (par zone, par modèle) dans `docs/`."""
    if metrics is None:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    zones = pd.DataFrame(metrics.get("zone_metrics", {})).T.reset_index()
    if not zones.empty:
        zones = zones.rename(columns={"index": "zone"})
        zones.to_csv(DOCS_DIR / "metrics_by_zone.csv", index=False, float_format="%.3f")
    families = pd.DataFrame(metrics.get("family_metrics", {})).T.reset_index()
    if not families.empty:
        families = families.rename(columns={"index": "modele"})
        families.to_csv(DOCS_DIR / "metrics_by_model.csv", index=False, float_format="%.3f")
