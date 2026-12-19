# -*- coding: utf-8 -*-
import numpy as np
import pytest
from sklearn.metrics import brier_score_loss

from src.models.metrics import (
    apply_calibrator,
    best_f2_threshold,
    calibration_curve_points,
    evaluate_scores,
    expected_calibration_error,
    fit_calibrator,
)


def _toy_labels(n: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    scores = rng.random(n)
    y = (rng.random(n) < 0.1 + 0.7 * scores).astype(int)
    return y, scores


def test_best_f2_threshold_returns_valid_values():
    y, scores = _toy_labels()
    threshold, f2 = best_f2_threshold(y, scores)
    assert 0.0 <= threshold <= 1.0
    assert 0.0 < f2 <= 1.0


def test_calibration_reduces_brier_on_overconfident_scores():
    rng = np.random.default_rng(1)
    n = 8000
    y = (rng.random(n) < 0.12).astype(int)
    raw = np.clip(0.45 + rng.normal(0.0, 0.15, n) + 0.10 * y, 0.0, 1.0)
    calibrator = fit_calibrator(y, raw)
    calibrated = apply_calibrator(calibrator, raw)
    assert brier_score_loss(y, calibrated) <= brier_score_loss(y, raw)
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))
    order = np.argsort(raw)
    assert np.all(np.diff(calibrated[order]) >= -1e-9)


def test_apply_calibrator_without_calibrator_clips():
    out = apply_calibrator(None, np.array([-0.5, 0.5, 1.5]))
    assert np.allclose(out, [0.0, 0.5, 1.0])


def test_ece_and_calibration_curve_points():
    y = np.array([0] * 80 + [1] * 20)
    assert expected_calibration_error(y, np.full(100, 0.8)) == pytest.approx(0.6)
    assert expected_calibration_error(y, np.full(100, 0.2)) == pytest.approx(0.0)
    curve = calibration_curve_points(y, np.full(100, 0.2), n_bins=10)
    assert len(curve["prob_pred"]) == len(curve["prob_true"]) == len(curve["count"])
    assert sum(curve["count"]) == 100


def test_evaluate_scores_structure():
    y, scores = _toy_labels()
    out = evaluate_scores(y, scores, 0.4)
    for key in (
        "roc_auc",
        "average_precision",
        "brier",
        "ece",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "confusion_matrix",
        "roc_curve",
        "pr_curve",
    ):
        assert key in out
    assert 0.5 < out["roc_auc"] <= 1.0
    assert len(out["roc_curve"]["fpr"]) <= 250
    assert len(out["pr_curve"]["recall"]) <= 250
    assert sum(sum(row) for row in out["confusion_matrix"]) == len(y)


def test_evaluate_scores_perfect_classifier():
    y = np.array([0, 0, 1, 1])
    out = evaluate_scores(y, np.array([0.1, 0.2, 0.8, 0.9]), 0.4)
    assert out["roc_auc"] == pytest.approx(1.0)
    assert out["brier"] == pytest.approx(0.025)
    assert out["confusion_matrix"] == [[2, 0], [0, 2]]
    assert out["precision"] == pytest.approx(1.0)
    assert out["recall"] == pytest.approx(1.0)
