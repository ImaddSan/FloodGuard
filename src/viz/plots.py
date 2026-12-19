# -*- coding: utf-8 -*-
"""Graphiques du pipeline : carte de risque, évaluation, calibration, SHAP."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import ARTIFACTS_DIR, FEATURE_LABELS, LANDCOVER_LABELS, METRICS_PATH


def _load_metrics(metrics: dict | None = None) -> dict:
    if metrics is not None:
        return metrics
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def plot_risk_map(df: pd.DataFrame) -> Path:
    path = ARTIFACTS_DIR / "carte_risque.png"
    fig, ax = plt.subplots(figsize=(7, 8))
    sc = ax.scatter(df["lon"], df["lat"], c=df["risk_score"], cmap="YlOrRd", s=5, alpha=0.7)
    fig.colorbar(sc, ax=ax, label="Probabilité d'inondation")
    ax.set_title("Carte de risque d'inondation prédite — Bénin")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _plot_calibration_axis(ax, calibration: dict) -> None:
    ax.plot([0, 1], [0, 1], "--", color="navy", lw=1.2, label="Calibration parfaite")
    for key, color, label in (
        ("curve_before", "#94a3b8", f"Avant (Brier {calibration.get('brier_before', 0):.3f})"),
        ("curve_after", "#0e7490", f"Après (Brier {calibration.get('brier_after', 0):.3f})"),
    ):
        curve = calibration.get(key) or {}
        if curve.get("prob_pred"):
            ax.plot(curve["prob_pred"], curve["prob_true"], "o-", color=color, lw=1.8, ms=4, label=label)
    ax.set_title("Courbe de fiabilité (calibration)")
    ax.set_xlabel("Probabilité prédite")
    ax.set_ylabel("Fréquence observée")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)


def plot_evaluation(metrics: dict) -> Path:
    path = ARTIFACTS_DIR / "evaluation_modele.png"
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # ROC
    roc = metrics["roc_curve"]
    axes[0].plot(roc["fpr"], roc["tpr"], color="darkorange", lw=2.2,
                 label=f"Ensemble (AUC = {metrics['roc_auc_oof']:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="navy", lw=1.2)
    axes[0].set_title("Courbe ROC")
    axes[0].set_xlabel("Faux positifs")
    axes[0].set_ylabel("Vrais positifs")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    # Precision-Recall
    pr = metrics.get("pr_curve") or {}
    if pr.get("recall"):
        axes[1].plot(pr["recall"], pr["precision"], color="#0e7490", lw=2.2,
                     label=f"PR-AUC = {metrics.get('average_precision', 0.0):.3f}")
        axes[1].axhline(metrics.get("prevalence", 0.0), ls="--", color="#64748b", lw=1.1,
                        label=f"Prévalence = {metrics.get('prevalence', 0.0):.1%}")
        axes[1].legend(loc="upper right")
    axes[1].set_title("Courbe Précision-Rappel")
    axes[1].set_xlabel("Rappel")
    axes[1].set_ylabel("Précision")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(alpha=0.3)

    # Calibration
    _plot_calibration_axis(axes[2], metrics.get("calibration", {}))

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_calibration(metrics: dict) -> Path:
    path = ARTIFACTS_DIR / "calibration.png"
    calibration = metrics.get("calibration", {})
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _plot_calibration_axis(ax, calibration)
    ax.set_title(
        "Calibration des probabilités (régression isotone)\n"
        f"ECE avant = {calibration.get('ece_before', 0):.3f} → après = {calibration.get('ece_after', 0):.3f}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_landcover_box(df: pd.DataFrame, metrics: dict) -> Path:
    path = ARTIFACTS_DIR / "risque_occupation_sol.png"
    fig, ax = plt.subplots(figsize=(10, 4.5))
    plot_df = df.copy()
    plot_df["Type de sol"] = plot_df["landcover"].map(LANDCOVER_LABELS).fillna("Autre")
    order = [label for code, label in LANDCOVER_LABELS.items() if label in set(plot_df["Type de sol"])]
    sns.boxplot(data=plot_df, x="Type de sol", y="risk_score", hue="Type de sol", order=order,
                palette="Spectral_r", legend=False, ax=ax)
    ax.axhline(metrics["best_threshold_f2"], color="red", linestyle="--", alpha=0.7, label="Seuil d'alerte")
    ax.set_title("Score de risque selon l'occupation du sol")
    ax.set_xlabel("")
    ax.set_ylabel("Score de risque prédit")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_shap_summary(shap_result: dict | None) -> Path | None:
    if not shap_result:
        return None
    path = ARTIFACTS_DIR / "shap_summary.png"
    values = shap_result.get("values")
    sample = shap_result.get("sample")
    cols = shap_result.get("feature_names") or []
    labels = [FEATURE_LABELS.get(c, c) for c in cols]
    fig = None
    try:
        if values is not None and sample is not None:
            import shap

            sample_plot = sample.copy()
            for col in sample_plot.columns:
                if str(sample_plot[col].dtype) == "category":
                    sample_plot[col] = sample_plot[col].cat.codes
            fig = plt.figure(figsize=(9, 6))
            shap.summary_plot(values, sample_plot, feature_names=labels, show=False, max_display=15)
            plt.title("SHAP summary — impact des variables sur le risque prédit", fontsize=11)
            plt.tight_layout()
            fig.savefig(path, dpi=130, bbox_inches="tight")
            plt.close(fig)
            return path
    except Exception as exc:  # noqa: BLE001
        print(f"  [SHAP] summary plot indisponible : {exc}")
        plt.close("all")
    # Repli : graphique en barres de l'importance moyenne
    items = shap_result.get("items", [])
    if not items:
        return None
    fig, ax = plt.subplots(figsize=(8, 5))
    data = sorted(items, key=lambda it: it["importance"])[-15:]
    ax.barh([it["label"] for it in data], [it["importance"] for it in data], color="#0e7490")
    ax.set_title("Importance SHAP moyenne (|valeur|)")
    ax.set_xlabel("Importance moyenne")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_shap_by_zone(shap_result: dict | None) -> Path | None:
    if not shap_result:
        return None
    zones = shap_result.get("zones") or {}
    if not zones:
        return None
    path = ARTIFACTS_DIR / "shap_by_zone.png"
    n = len(zones)
    fig, axes = plt.subplots(1, n, figsize=(5.6 * n, 4.4), squeeze=False)
    for ax, (zone, items) in zip(axes[0], zones.items()):
        top = sorted(items, key=lambda it: it["share"])[-8:]
        ax.barh([it["label"] for it in top], [it["share"] * 100 for it in top], color="#1d4ed8")
        ax.set_title(f"SHAP — {zone}")
        ax.set_xlabel("Part d'importance (%)")
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def make_plots(df: pd.DataFrame, shap_result: dict | None = None, metrics: dict | None = None) -> list[Path]:
    """Génère tous les graphiques du pipeline dans `data_defi1/artifacts`."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = _load_metrics(metrics)
    paths: list[Path] = []
    paths.append(plot_risk_map(df))
    paths.append(plot_evaluation(metrics))
    paths.append(plot_calibration(metrics))
    paths.append(plot_landcover_box(df, metrics))
    shap_summary = plot_shap_summary(shap_result)
    if shap_summary:
        paths.append(shap_summary)
    shap_zones = plot_shap_by_zone(shap_result)
    if shap_zones:
        paths.append(shap_zones)
    return paths
