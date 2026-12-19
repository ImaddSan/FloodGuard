# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import pytest

from src.config import CAT_FEATURES, FEATURE_COLS
from src.data.synthetic import generate_dataset
from src.features.engineering import apply_rain_scenario, compute_saturation_index, make_feature_frame
from src.features.hydrology import add_precip_lags, compute_twi, distance_to_water_km, simulate_daily_rain


def test_compute_twi_known_value_and_clipping():
    twi = compute_twi(np.array([100.0, 1.0, 0.0]), np.array([45.0, 90.0, 0.01]))
    assert twi.shape == (3,)
    assert np.isclose(twi[0], np.log(100.0 / np.tan(np.radians(45.0))), atol=1e-2)
    assert np.all(twi >= -5.0)
    assert np.all(twi <= 25.0)


def test_distance_to_water_zero_on_river_and_large_far_away():
    dist = distance_to_water_km(np.array([6.70, 10.0]), np.array([2.46, 2.40]))
    assert dist[0] == pytest.approx(0.0, abs=1e-6)
    assert dist[1] > 50.0


def test_add_precip_lags_consistency():
    daily = np.arange(1, 14 * 3 + 1, dtype=float).reshape(14, 3)
    lags = add_precip_lags(daily)
    assert np.allclose(lags["precip_lag1"], daily[-1])
    assert np.allclose(lags["precip_lag3"], daily[-3])
    assert np.allclose(lags["precip_lag7"], daily[-7])
    assert np.allclose(lags["precip_lag14"], daily[0])
    assert np.allclose(lags["precip_cum3"], daily[-3:].sum(axis=0))
    assert np.allclose(lags["precip_cum7"], daily[-7:].sum(axis=0))
    assert np.allclose(lags["precip_cum14"], daily.sum(axis=0))
    assert np.allclose(lags["precip_cum14"], lags["precip_cum7"] + daily[:-7].sum(axis=0))


def test_simulate_daily_rain_shape_and_non_negative():
    rng = np.random.default_rng(0)
    mean = np.full(50, 8.0)
    anomaly = np.linspace(-1.0, 1.0, 50)
    daily = simulate_daily_rain(rng, mean, anomaly)
    assert daily.shape == (14, 50)
    assert (daily >= 0).all()


def test_make_feature_frame_columns_and_dtypes():
    df = generate_dataset(300, seed=1)
    x_cat, x_str = make_feature_frame(df)
    assert list(x_cat.columns) == FEATURE_COLS + CAT_FEATURES
    assert str(x_cat["landcover"].dtype) == "category"
    assert not isinstance(x_str["landcover"].dtype, pd.CategoricalDtype)


def test_apply_rain_scenario_scales_precip_only():
    df = pd.DataFrame(
        {
            "precip_mean": [10.0],
            "precip_max": [20.0],
            "precip_cum7": [50.0],
            "precip_lag1": [5.0],
            "precip_anomaly": [0.0],
            "slope": [3.0],
        }
    )
    out = apply_rain_scenario(df, 25.0)
    assert out.loc[0, "precip_mean"] == pytest.approx(12.5)
    assert out.loc[0, "precip_max"] == pytest.approx(25.0)
    assert out.loc[0, "precip_cum7"] == pytest.approx(62.5)
    assert out.loc[0, "precip_lag1"] == pytest.approx(6.25)
    assert out.loc[0, "precip_anomaly"] == pytest.approx(0.5)
    assert out.loc[0, "slope"] == pytest.approx(3.0)
    assert df.loc[0, "precip_mean"] == pytest.approx(10.0)


def test_compute_saturation_index_bounds():
    saturation = compute_saturation_index(np.array([-10.0, 100.0, 400.0]))
    assert saturation[0] == 0.0
    assert saturation[2] == 1.0
    assert 0.0 < saturation[1] < 1.0


def test_generated_dataset_has_all_features():
    df = generate_dataset(500, seed=3)
    expected = FEATURE_COLS + CAT_FEATURES + [
        "target",
        "spatial_block",
        "department",
        "commune",
        "lat",
        "lon",
    ]
    for col in expected:
        assert col in df.columns
    assert df["target"].isin([0, 1]).all()
    assert (df["dist_water_km"] >= 0).all()
    assert df["hand_m"].between(0, 120).all()
    assert df["precip_cum14"].ge(df["precip_cum7"]).all()
