# -*- coding: utf-8 -*-
"""Explicabilité SHAP : importance globale et par zone climatique."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import FEATURE_LABELS, SHAP_PATH, SHAP_ZONE_PATH, ZONE_BY_DEPARTMENT
from src.features.engineering import make_feature_frame


def _shap_matrix(model, sample: pd.DataFrame) -> np.ndarray:
    import shap

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(sample)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return values


def _items_from_values(cols: list[str], mean_abs: np.ndarray) -> list[dict]:
    order = np.argsort(mean_abs)[::-1]
    items = [
        {
            "feature": cols[i],
            "label": FEATURE_LABELS.get(cols[i], cols[i]),
            "importance": float(mean_abs[i]),
        }
        for i in order
    ]
    total = sum(item["importance"] for item in items) or 1.0
    for item in items:
        item["share"] = item["importance"] / total
    return items


def compute_shap(df: pd.DataFrame, bundle: dict, max_samples: int = 2000) -> dict:
    """Calcule SHAP global + par zone et écrit les fichiers JSON."""
    model = bundle["lgb"][0]
    x_cat, _ = make_feature_frame(df)
    n = min(max_samples, len(x_cat))
    sample = x_cat.sample(n=n, random_state=42)
    cols = list(sample.columns)
    try:
        values = _shap_matrix(model, sample)
        mean_abs = np.abs(values).mean(axis=0)
    except Exception as exc:  # noqa: BLE001
        print(f"  [SHAP] repli sur l'importance des modèles : {exc}")
        values = None
        mean_abs = np.asarray(model.feature_importances_, dtype=float)

    items = _items_from_values(cols, mean_abs)
    SHAP_PATH.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    zones_sample = (
        df.loc[sample.index, "department"].map(ZONE_BY_DEPARTMENT).fillna("Autre").to_numpy()
    )
    zone_payload: dict[str, list[dict]] = {}
    if values is not None:
        for zone in sorted(set(zones_sample)):
            mask = zones_sample == zone
            if mask.sum() >= 10 and len(sample) > 0:
                zone_payload[zone] = _items_from_values(cols, np.abs(values[mask]).mean(axis=0))
    else:
        zone_payload = {zone: items for zone in sorted(set(ZONE_BY_DEPARTMENT.values()))}

    if zone_payload:
        SHAP_ZONE_PATH.write_text(
            json.dumps(zone_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return {
        "items": items,
        "zones": zone_payload,
        "values": values,
        "sample": sample,
        "feature_names": cols,
    }
