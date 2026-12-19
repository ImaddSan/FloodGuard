# -*- coding: utf-8 -*-
"""Transformations hydrologiques : TWI, distance aux cours d'eau, lags de pluie."""

from __future__ import annotations

import numpy as np

# Tracés simplifiés (lat, lon) des principaux cours d'eau et lagunes du Bénin.
RIVER_POLYLINES: dict[str, list[tuple[float, float]]] = {
    "oueme": [(6.35, 2.40), (6.70, 2.46), (7.20, 2.40), (7.80, 2.35), (8.30, 2.45)],
    "niger": [(11.40, 3.30), (11.90, 3.35), (12.40, 3.40)],
    "mono": [(6.30, 1.80), (6.70, 1.70), (7.20, 1.60)],
    "lagune": [(6.35, 1.85), (6.38, 2.10), (6.42, 2.35), (6.48, 2.60)],
}


def compute_twi(flow_acc: np.ndarray, slope_deg: np.ndarray) -> np.ndarray:
    """Topographic Wetness Index : TWI = ln(FlowAcc / tan(Slope))."""
    slope_rad = np.radians(np.maximum(slope_deg, 0.01))
    flow_acc_clean = np.maximum(flow_acc, 1.0)
    twi = np.log(flow_acc_clean / np.tan(slope_rad))
    return np.clip(twi, -5.0, 25.0)


def _segment_distance_km(
    lats: np.ndarray, lons: np.ndarray, a: tuple[float, float], b: tuple[float, float]
) -> np.ndarray:
    """Distance point-segment en km (projection équirectangulaire locale)."""
    lat0 = np.radians((a[0] + b[0]) / 2.0)
    kx = 111.32 * np.cos(lat0)
    ky = 110.57
    px = (lons - a[1]) * kx
    py = (lats - a[0]) * ky
    bx = (b[1] - a[1]) * kx
    by = (b[0] - a[0]) * ky
    denom = bx * bx + by * by
    if denom <= 0:
        return np.hypot(px, py)
    t = np.clip((px * bx + py * by) / denom, 0.0, 1.0)
    return np.hypot(px - t * bx, py - t * by)


def distance_to_water_km(
    lats: np.ndarray,
    lons: np.ndarray,
    polylines: dict[str, list[tuple[float, float]]] | None = None,
) -> np.ndarray:
    """Distance (km) de chaque pixel au cours d'eau / plan d'eau le plus proche."""
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    lines = polylines or RIVER_POLYLINES
    best = np.full(lats.shape, np.inf)
    for points in lines.values():
        for a, b in zip(points[:-1], points[1:]):
            best = np.minimum(best, _segment_distance_km(lats, lons, a, b))
    return best


def simulate_daily_rain(
    rng: np.random.Generator,
    precip_mean: np.ndarray,
    precip_anomaly: np.ndarray,
    n_days: int = 14,
    shape: float = 1.5,
) -> np.ndarray:
    """Série de pluie quotidienne synthétique (mm/j) : (n_days, n_pixels), dernière ligne = J-0."""
    n = len(precip_mean)
    scale = np.maximum(precip_mean, 0.5) * np.clip(1.0 + 0.25 * precip_anomaly, 0.4, 2.0) / shape
    daily = rng.gamma(shape=shape, scale=scale[None, :], size=(n_days, n))
    # Une anomalie positive concentre la pluie sur les jours les plus récents.
    recency = np.linspace(0.6, 1.4, n_days)[:, None]
    boost = np.clip(1.0 + 0.35 * precip_anomaly[None, :] * (recency - 1.0), 0.4, 2.5)
    return daily * boost


def add_precip_lags(daily: np.ndarray) -> dict[str, np.ndarray]:
    """Calcule les lags (J-1, J-3, J-7, J-14) et cumuls (3, 7, 14 jours) depuis une série quotidienne."""
    return {
        "precip_lag1": daily[-1],
        "precip_lag3": daily[-3],
        "precip_lag7": daily[-7],
        "precip_lag14": daily[-14],
        "precip_cum3": daily[-3:].sum(axis=0),
        "precip_cum7": daily[-7:].sum(axis=0),
        "precip_cum14": daily[-14:].sum(axis=0),
    }
