"""Feature engineering hydrologique (TWI, HAND, lags de pluie, scénarios)."""

from src.features.engineering import (
    apply_rain_scenario,
    compute_saturation_index,
    make_feature_frame,
)
from src.features.hydrology import (
    RIVER_POLYLINES,
    add_precip_lags,
    compute_twi,
    distance_to_water_km,
    simulate_daily_rain,
)

__all__ = [
    "RIVER_POLYLINES",
    "add_precip_lags",
    "apply_rain_scenario",
    "compute_saturation_index",
    "compute_twi",
    "distance_to_water_km",
    "make_feature_frame",
    "simulate_daily_rain",
]
