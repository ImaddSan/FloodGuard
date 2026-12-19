# -*- coding: utf-8 -*-
"""Ensemble LightGBM + XGBoost + CatBoost avec validation spatiale et calibration."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from src.config import (
    BLEND_WEIGHTS,
    CAT_FEATURES,
    FEATURE_COLS,
    METRICS_PATH,
    MODEL_PATH,
    TRAINING_CONFIG,
    ZONE_BY_DEPARTMENT,
)
from src.features.engineering import make_feature_frame
from src.models.metrics import (
    apply_calibrator,
    best_f2_threshold,
    calibration_curve_points,
    evaluate_scores,
    expected_calibration_error,
    fit_calibrator,
)

__all__ = ["best_f2_threshold", "predict_ensemble", "train_ensemble"]


def predict_ensemble(bundle: dict, df: pd.DataFrame, threads: int = 1) -> dict[str, np.ndarray]:
    """Prédit avec chaque famille (moyenne des folds) et le blend pondéré calibré."""
    x_cat, x_str = make_feature_frame(df)
    p_lgb = np.mean([m.predict_proba(x_cat, n_jobs=threads)[:, 1] for m in bundle["lgb"]], axis=0)
    for model in bundle["xgb"]:
        model.set_params(n_jobs=threads)
    p_xgb = np.mean([m.predict_proba(x_cat)[:, 1] for m in bundle["xgb"]], axis=0)
    p_cat = np.mean([m.predict_proba(x_str)[:, 1] for m in bundle["cat"]], axis=0)
    weights = bundle.get("weights", BLEND_WEIGHTS)
    raw = weights["lgb"] * p_lgb + weights["xgb"] * p_xgb + weights["cat"] * p_cat
    blend = apply_calibrator(bundle.get("calibrator"), raw)
    return {"blend": blend, "blend_raw": raw, "lgb": p_lgb, "xgb": p_xgb, "cat": p_cat}


def _zone_metrics(y: np.ndarray, scores: np.ndarray, zones: np.ndarray, threshold: float) -> dict:
    out: dict = {}
    for zone in sorted(set(zones)):
        mask = zones == zone
        yz, sz = y[mask], scores[mask]
        if mask.sum() < 30 or len(np.unique(yz)) < 2:
            continue
        pred = sz >= threshold
        tp = int((pred & (yz == 1)).sum())
        fp = int((pred & (yz == 0)).sum())
        fn = int((~pred & (yz == 1)).sum())
        out[zone] = {
            "n_pixels": int(mask.sum()),
            "prevalence": float(yz.mean()),
            "roc_auc": float(roc_auc_score(yz, sz)),
            "average_precision": float(average_precision_score(yz, sz)),
            "brier": float(brier_score_loss(yz, sz)),
            "recall_at_threshold": float(tp / max(tp + fn, 1)),
            "precision_at_threshold": float(tp / max(tp + fp, 1)),
        }
    return out


def train_ensemble(df: pd.DataFrame, quick: bool = False, seed: int = 42) -> dict:
    """Entraîne l'ensemble en GroupKFold spatial, calibre les probabilités et sauvegarde le bundle."""
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_curve  # noqa: F401  (garde sklearn importé tôt)
    from xgboost import XGBClassifier

    n_estimators = int(TRAINING_CONFIG["quick_n_estimators"] if quick else TRAINING_CONFIG["n_estimators"])
    n_splits = int(TRAINING_CONFIG["n_splits"])
    learning_rate = float(TRAINING_CONFIG["learning_rate"])

    print(f"--- Entraînement de l'ensemble (GroupKFold spatial, {n_splits} folds) ---", flush=True)
    x_cat, x_str = make_feature_frame(df)
    y = df["target"].to_numpy()
    groups = df["spatial_block"].to_numpy()

    gkf = GroupKFold(n_splits=n_splits)
    oof = {"lgb": np.zeros(len(df)), "xgb": np.zeros(len(df)), "cat": np.zeros(len(df))}
    fold_metrics = []
    lgb_models, xgb_models, cat_models = [], [], []

    for fold, (tr, va) in enumerate(gkf.split(x_cat, y, groups=groups), start=1):
        x_tr, x_va = x_cat.iloc[tr], x_cat.iloc[va]
        xs_tr, xs_va = x_str.iloc[tr], x_str.iloc[va]
        y_tr, y_va = y[tr], y[va]
        scale_pos = max((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1), 1.0)

        m_lgb = LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
        m_lgb.fit(x_tr, y_tr)

        m_xgb = XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.9,
            scale_pos_weight=scale_pos,
            enable_categorical=True,
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
            eval_metric="logloss",
        )
        m_xgb.fit(x_tr, y_tr)

        m_cat = CatBoostClassifier(
            iterations=n_estimators,
            learning_rate=max(learning_rate * 1.5, 0.06),
            depth=6,
            cat_features=CAT_FEATURES,
            auto_class_weights="Balanced",
            verbose=0,
            random_seed=seed,
            thread_count=1,
            allow_writing_files=False,
        )
        m_cat.fit(xs_tr, y_tr)

        p_lgb = m_lgb.predict_proba(x_va)[:, 1]
        p_xgb = m_xgb.predict_proba(x_va)[:, 1]
        p_cat = m_cat.predict_proba(xs_va)[:, 1]
        oof["lgb"][va] = p_lgb
        oof["xgb"][va] = p_xgb
        oof["cat"][va] = p_cat
        fold_pred = (
            BLEND_WEIGHTS["lgb"] * p_lgb + BLEND_WEIGHTS["xgb"] * p_xgb + BLEND_WEIGHTS["cat"] * p_cat
        )
        fold_metrics.append(
            {
                "fold": fold,
                "n_train": int(len(tr)),
                "n_val": int(len(va)),
                "roc_auc": float(roc_auc_score(y_va, fold_pred)),
                "average_precision": float(average_precision_score(y_va, fold_pred)),
                "brier": float(brier_score_loss(y_va, np.clip(fold_pred, 0, 1))),
            }
        )
        print(f"  Fold {fold}/{n_splits} — ROC-AUC spatial : {fold_metrics[-1]['roc_auc']:.4f}", flush=True)

        lgb_models.append(m_lgb)
        xgb_models.append(m_xgb)
        cat_models.append(m_cat)

    raw_oof = (
        BLEND_WEIGHTS["lgb"] * oof["lgb"]
        + BLEND_WEIGHTS["xgb"] * oof["xgb"]
        + BLEND_WEIGHTS["cat"] * oof["cat"]
    )
    calibrator = fit_calibrator(y, raw_oof)
    oof_blend = apply_calibrator(calibrator, raw_oof)
    threshold, f2 = best_f2_threshold(y, oof_blend)
    base = evaluate_scores(y, oof_blend, threshold)

    family_metrics = {}
    for key, label in (("lgb", "LightGBM"), ("xgb", "XGBoost"), ("cat", "CatBoost")):
        scores_family = np.clip(oof[key], 0.0, 1.0)
        family_metrics[label] = {
            "roc_auc": float(roc_auc_score(y, scores_family)),
            "average_precision": float(average_precision_score(y, scores_family)),
            "brier": float(brier_score_loss(y, scores_family)),
        }
    family_metrics["Blending calibré"] = {
        "roc_auc": base["roc_auc"],
        "average_precision": base["average_precision"],
        "brier": base["brier"],
    }

    zones = df["department"].map(ZONE_BY_DEPARTMENT).fillna("Autre").to_numpy()
    metrics = {
        "n_samples": int(len(df)),
        "n_features": len(FEATURE_COLS) + len(CAT_FEATURES),
        "feature_names": FEATURE_COLS + CAT_FEATURES,
        "prevalence": float(y.mean()),
        "roc_auc_oof": base["roc_auc"],
        "average_precision": base["average_precision"],
        "pr_auc": base["average_precision"],
        "best_threshold_f2": threshold,
        "f2_score": f2,
        "accuracy": base["accuracy"],
        "precision": base["precision"],
        "recall": base["recall"],
        "f1": base["f1"],
        "brier": base["brier"],
        "ece": base["ece"],
        "confusion_matrix": base["confusion_matrix"],
        "folds": fold_metrics,
        "roc_curve": base["roc_curve"],
        "pr_curve": base["pr_curve"],
        "blend_weights": BLEND_WEIGHTS,
        "validation": "GroupKFold spatial (blocs ~10 km)",
        "calibration": {
            "method": "IsotonicRegression (apprise sur prédictions hors-graphe)",
            "brier_before": float(brier_score_loss(y, np.clip(raw_oof, 0, 1))),
            "brier_after": float(brier_score_loss(y, oof_blend)),
            "ece_before": expected_calibration_error(y, raw_oof),
            "ece_after": expected_calibration_error(y, oof_blend),
            "curve_before": calibration_curve_points(y, raw_oof),
            "curve_after": calibration_curve_points(y, oof_blend),
        },
        "family_metrics": family_metrics,
        "zone_metrics": _zone_metrics(y, oof_blend, zones, threshold),
    }
    print(
        f"ROC-AUC hors-graphe : {metrics['roc_auc_oof']:.4f} | PR-AUC : {metrics['average_precision']:.4f} "
        f"| Seuil F2 : {threshold:.3f} | F2 : {f2:.4f} | Brier : {metrics['brier']:.4f}"
    )

    bundle = {
        "lgb": lgb_models,
        "xgb": xgb_models,
        "cat": cat_models,
        "features": FEATURE_COLS,
        "cat_features": CAT_FEATURES,
        "weights": BLEND_WEIGHTS,
        "threshold": threshold,
        "calibrator": calibrator,
        "metrics": metrics,
    }
    joblib.dump(bundle, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return bundle
