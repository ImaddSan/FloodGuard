# -*- coding: utf-8 -*-
"""Baseline simple pour le benchmark FloodGuard.

Deux références volontairement naïves :
- ``baseline_threshold`` : règle à seuil unique sur le cumul de pluie 7 jours.
- ``baseline_logistic``  : régression logistique sur le cumul de pluie 7 jours.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def baseline_threshold(scores: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Classe 1 si le score dépasse le seuil, sinon 0."""
    return (np.asarray(scores) >= threshold).astype(int)


def baseline_logistic_fit(x: np.ndarray, y: np.ndarray) -> LogisticRegression:
    """Ajuste une régression logistique univariée sur le cumul de pluie."""
    model = LogisticRegression(max_iter=1000)
    model.fit(np.asarray(x).reshape(-1, 1), np.asarray(y))
    return model


def baseline_logistic_predict(model: LogisticRegression, x: np.ndarray) -> np.ndarray:
    """Renvoie les probabilités prédites par le baseline logistique."""
    return model.predict_proba(np.asarray(x).reshape(-1, 1))[:, 1]
