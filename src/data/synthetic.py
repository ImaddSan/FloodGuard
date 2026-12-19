# -*- coding: utf-8 -*-
"""Jeu de données synthétique réaliste (profils Ouémé, Niger, Littoral)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import COMMUNES
from src.features.hydrology import (
    add_precip_lags,
    compute_twi,
    distance_to_water_km,
    simulate_daily_rain,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def assign_communes(lats: np.ndarray, lons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Associe chaque pixel à la commune la plus proche (département inclus)."""
    names = np.array([c[0] for c in COMMUNES])
    depts = np.array([c[1] for c in COMMUNES])
    clat = np.array([c[2] for c in COMMUNES])
    clon = np.array([c[3] for c in COMMUNES])
    d2 = (lats[:, None] - clat[None, :]) ** 2 + (lons[:, None] - clon[None, :]) ** 2
    idx = np.argmin(d2, axis=1)
    return depts[idx], names[idx]


def generate_dataset(n_samples: int = 20000, seed: int = 42) -> pd.DataFrame:
    """Génère un jeu de données synthétique spatialement cohérent pour le Bénin.

    Les profils d'inondation du README sont reproduits : delta de l'Ouémé (sud),
    crue du fleuve Niger (nord : Malanville, Karimama) et littoral (Cotonou, Grand-Popo).
    """
    rng = np.random.default_rng(seed)
    lats = rng.uniform(6.2, 12.5, n_samples)
    lons = rng.uniform(1.6, 3.8, n_samples)

    # Champs géographiques : zones basses exposées
    coastal = _sigmoid((7.05 - lats) * 2.5)
    oueme = np.exp(-(((lons - 2.42) / 0.30) ** 2 + ((lats - 6.95) / 0.75) ** 2))
    niger = np.exp(-(((lons - 3.35) / 0.22) ** 2 + ((lats - 11.7) / 0.55) ** 2))
    mono = np.exp(-(((lons - 1.72) / 0.14) ** 2 + ((lats - 6.65) / 0.35) ** 2))
    lowland = np.clip(
        0.55 * coastal + 0.90 * oueme + 0.90 * niger + 0.70 * mono + 0.12 * rng.random(n_samples),
        0.0,
        1.0,
    )

    # Relief, drainage, humidité, distance à l'eau, HAND (hauteur au-dessus du drainage)
    slope = np.clip(rng.gamma(2.0, 1.5, n_samples) * (1.0 - 0.75 * lowland) + 0.05, 0.01, 30.0)
    flow_acc = np.clip(rng.lognormal(2.5, 0.9, n_samples) * (1.0 + 6.0 * lowland), 1.0, 50000.0)
    twi = compute_twi(flow_acc, slope) + rng.normal(0.0, 0.6, n_samples)
    dist_water = distance_to_water_km(lats, lons)
    near_water = np.exp(-dist_water / 6.0)
    hand = np.clip(
        rng.gamma(2.5, 10.0, n_samples) * (1.0 - 0.85 * lowland) + 0.8 * dist_water,
        0.0,
        120.0,
    )

    # Occupation du sol (ESA WorldCover simplifié)
    codes = np.array([10, 20, 30, 40, 50, 80])
    base = np.array([0.16, 0.13, 0.15, 0.36, 0.06, 0.14])
    shift = np.array([-0.10, -0.06, -0.06, -0.02, 0.10, 0.14])
    probs = np.clip(base[None, :] + lowland[:, None] * shift[None, :], 1e-4, None)
    probs = probs / probs.sum(axis=1, keepdims=True)
    landcover = codes[(np.cumsum(probs, axis=1) < rng.random((n_samples, 1))).sum(axis=1)]

    # Précipitations (CHIRPS) : gradient sud plus humide, anomalie, lags et cumuls
    climate = 0.40 * coastal + 0.60 * oueme + 0.35 * niger + 0.40 * mono + 0.25 * rng.random(n_samples)
    precip_mean = 4.0 + 18.0 * np.clip(climate, 0.0, 1.0)  # mm/jour
    precip_anomaly = rng.normal(0.0, 1.0, n_samples) + 0.5 * (lowland - 0.5)
    daily = simulate_daily_rain(rng, precip_mean, precip_anomaly)
    lags = add_precip_lags(daily)
    precip_max = np.maximum(
        precip_mean * np.clip(1.6 + 0.5 * precip_anomaly + 0.3 * rng.random(n_samples), 0.6, 4.0),
        daily.max(axis=0),
    )

    # Probabilité latente d'inondation (vérité terrain simulée)
    is_wet = (landcover == 80).astype(float)
    is_urban = (landcover == 50).astype(float)
    is_forest = np.isin(landcover, [10, 20, 30]).astype(float)
    saturation = np.clip((lags["precip_cum14"] - 70.0) / 150.0, -0.5, 1.5)
    logit = (
        -2.15
        + 2.40 * lowland
        + 1.15 * precip_anomaly
        + 0.55 * is_wet
        + 0.25 * is_urban
        - 0.45 * is_forest
        - 0.05 * slope
        + 0.20 * ((twi - 8.0) / 4.0)
        + 0.45 * saturation
        - 0.015 * hand
        + 0.35 * near_water
        + rng.normal(0.0, 0.85, n_samples)
    )
    target = (rng.random(n_samples) < _sigmoid(logit)).astype(np.int8)

    data = {
        "lon": lons,
        "lat": lats,
        "flow_acc": flow_acc,
        "slope": slope,
        "twi": twi,
        "hand_m": hand,
        "dist_water_km": dist_water,
        "landcover": landcover.astype(str),
        "precip_mean": precip_mean,
        "precip_max": precip_max,
        "precip_anomaly": precip_anomaly,
        **lags,
        "target": target,
    }
    df = pd.DataFrame(data)
    df["spatial_block"] = (df["lat"] // 0.1).astype(str) + "_" + (df["lon"] // 0.1).astype(str)
    depts, communes = assign_communes(df["lat"].to_numpy(), df["lon"].to_numpy())
    df["department"] = depts
    df["commune"] = communes
    return df
