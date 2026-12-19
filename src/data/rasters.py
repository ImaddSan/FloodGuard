# -*- coding: utf-8 -*-
"""Chargement optionnel d'un jeu de données réel dérivé de rasters.

Le pipeline FloodGuard fonctionne par défaut sur des données synthétiques.
Si un fichier ``data_defi1/processed/real_dataset.parquet`` (ou ``.csv``)
est présent — produit par le notebook Colab d'alignement Sentinel-1/CHIRPS/SRTM —
il est utilisé à la place, sans ré-entraîner sur les rasters bruts.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import REAL_DATA_PATH


def real_dataset_available() -> bool:
    """True si un jeu de données réel est présent sur disque."""
    return REAL_DATA_PATH.exists()


def load_real_dataset(path: Path | None = None) -> pd.DataFrame:
    """Charge le jeu de données réel (parquet ou csv).

    Lève FileNotFoundError si le fichier est absent.
    """
    target = Path(path) if path is not None else REAL_DATA_PATH
    if not target.exists():
        raise FileNotFoundError(f"Jeu de données réel introuvable : {target}")
    if target.suffix.lower() == ".parquet":
        df = pd.read_parquet(target)
    elif target.suffix.lower() == ".csv":
        df = pd.read_csv(target)
    else:
        raise ValueError(f"Format non supporté : {target.suffix}")
    return df
