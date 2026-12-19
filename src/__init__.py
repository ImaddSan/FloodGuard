"""FloodGuard Bénin — package principal (données, features, modèles, alertes)."""

from __future__ import annotations

import os

# Un seul thread par défaut : évite les conflits OpenMP entre LightGBM / XGBoost / CatBoost.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
