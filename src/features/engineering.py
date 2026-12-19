# -*- coding: utf-8 -*-
"""Construction des matrices de features et scénario pluie."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CAT_FEATURES, FEATURE_COLS, RAIN_SCENARIO_COLS


def make_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourne (X_cat pour LightGBM/XGBoost, X_str pour CatBoost)."""
    cols = FEATURE_COLS + CAT_FEATURES
    x_cat = df[cols].copy()
    x_cat["landcover"] = x_cat["landcover"].astype("category")
    x_str = df[cols].copy()
    x_str["landcover"] = x_str["landcover"].astype(str)
    return x_cat, x_str


def _make_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Alias historique de `make_feature_frame`."""
    return make_feature_frame(df)


def apply_rain_scenario(df: pd.DataFrame, rain_delta_pct: float) -> pd.DataFrame:
    """Applique un scénario pluie (+X %) aux features de précipitation."""
    x = df.copy()
    factor = 1.0 + rain_delta_pct / 100.0
    for col in RAIN_SCENARIO_COLS:
        if col in x.columns:
            x[col] = x[col] * factor
    x["precip_anomaly"] = x["precip_anomaly"] + rain_delta_pct / 50.0
    return x


def compute_saturation_index(cum14: np.ndarray, scale_mm: float = 200.0) -> np.ndarray:
    """Indice de saturation des sols (0-1) dérivé du cumul de pluie sur 14 jours."""
    return np.clip(np.asarray(cum14, dtype=float) / scale_mm, 0.0, 1.0)
