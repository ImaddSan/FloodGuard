# -*- coding: utf-8 -*-
"""Métriques d'évaluation : seuil F2, AUC-PR, Brier, ECE et calibration."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def _downsample(values: np.ndarray, max_points: int = 200) -> np.ndarray:
    step = max(len(values) // max_points, 1)
    return values[::step]


def best_f2_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Seuil qui maximise le F2-score (le rappel compte 4x plus que la précision)."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    beta2 = 4.0
    denom = beta2 * precision + recall
    f2 = np.where(denom > 0, (1 + beta2) * precision * recall / denom, 0.0)
    idx = int(np.nanargmax(f2[:-1]))  # le dernier point n'a pas de seuil
    return float(thresholds[idx]), float(f2[idx])


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Erreur moyenne de calibration (ECE) : écart moyen entre probabilité prédite et fréquence réelle."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def calibration_curve_points(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict:
    """Points de la courbe de fiabilité (probabilité prédite vs fréquence observée)."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    prob_pred, prob_true, counts = [], [], []
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            prob_pred.append(round(float(p[mask].mean()), 4))
            prob_true.append(round(float(y[mask].mean()), 4))
            counts.append(int(mask.sum()))
    return {"prob_pred": prob_pred, "prob_true": prob_true, "count": counts}


def fit_calibrator(y_true: np.ndarray, scores: np.ndarray) -> IsotonicRegression:
    """Ajuste une régression isotone (calibration des probabilités)."""
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    calibrator.fit(np.asarray(scores, dtype=float), np.asarray(y_true, dtype=int))
    return calibrator


def apply_calibrator(calibrator, scores: np.ndarray) -> np.ndarray:
    """Applique le calibrateur ; sans calibrateur, retourne les scores bruts."""
    scores = np.asarray(scores, dtype=float)
    if calibrator is None:
        return np.clip(scores, 0.0, 1.0)
    return np.clip(calibrator.predict(scores), 0.0, 1.0)


def evaluate_scores(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Toutes les métriques de discrimination, de seuillage et de fiabilité."""
    y = np.asarray(y_true, dtype=int)
    s = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    y_pred = (s >= threshold).astype(int)
    report = classification_report(y, y_pred, output_dict=True, zero_division=0)
    fpr, tpr, _ = roc_curve(y, s)
    precision, recall, _ = precision_recall_curve(y, s)
    return {
        "roc_auc": float(roc_auc_score(y, s)),
        "average_precision": float(average_precision_score(y, s)),
        "accuracy": float((y_pred == y).mean()),
        "precision": float(report["1"]["precision"]),
        "recall": float(report["1"]["recall"]),
        "f1": float(report["1"]["f1-score"]),
        "brier": float(brier_score_loss(y, s)),
        "ece": expected_calibration_error(y, s),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
        "roc_curve": {
            "fpr": _downsample(fpr).round(4).tolist(),
            "tpr": _downsample(tpr).round(4).tolist(),
        },
        "pr_curve": {
            "precision": _downsample(precision).round(4).tolist(),
            "recall": _downsample(recall).round(4).tolist(),
        },
    }
