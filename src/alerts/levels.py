# -*- coding: utf-8 -*-
"""Niveaux d'alerte, seuils par zone et hystérésis anti-oscillation."""

from __future__ import annotations

from src.config import ALERT_CONFIG, CONFIG, ZONE_BY_DEPARTMENT

LEVELS = list(ALERT_CONFIG["levels"])
ESCALATION_BAND = 0.15

ACTION_BY_LEVEL = {
    "Alerte Rouge": "Évacuation préventive des bas-fonds, déploiement Protection Civile, alerte SMS prioritaire.",
    "Vigilance Orange": "Vigilance renforcée, pré-positionnement des motopompes, alerte SMS à la population.",
    "Vigilance Jaune": "Surveillance hydro-météo rapprochée, vérification des drains et des berges.",
    "Risque Faible": "Surveillance standard via rasters CHIRPS et HydroSHEDS.",
}


def level_for(score: float, threshold: float) -> str:
    """Niveau d'alerte brut pour un score et un seuil donnés."""
    if score >= threshold + ESCALATION_BAND:
        return "Alerte Rouge"
    if score >= threshold:
        return "Vigilance Orange"
    if score >= 0.7 * threshold:
        return "Vigilance Jaune"
    return "Risque Faible"


def level_index(level: str | None) -> int:
    """Indice du niveau dans l'échelle (0 = Risque Faible)."""
    if level in LEVELS:
        return LEVELS.index(level)
    return 0


def threshold_for_zone(zone: str | None, base_threshold: float, config: dict | None = None) -> float:
    """Seuil d'alerte d'une zone : seuil global + décalage défini dans config.yaml."""
    cfg = config or CONFIG
    zones_cfg = (cfg.get("thresholds") or {}).get("zones") or {}
    delta = float(zones_cfg.get(zone, 0.0) or 0.0) if zone else 0.0
    return float(max(0.01, min(0.99, base_threshold + delta)))


def zone_for_department(department: str) -> str:
    """Zone climatique d'un département (ou 'Autre')."""
    return ZONE_BY_DEPARTMENT.get(department, "Autre")


def _level_floor(level: str, threshold: float) -> float:
    """Score minimal d'entrée dans un niveau."""
    if level == "Alerte Rouge":
        return threshold + ESCALATION_BAND
    if level == "Vigilance Orange":
        return threshold
    if level == "Vigilance Jaune":
        return 0.7 * threshold
    return 0.0


def level_with_hysteresis(
    score: float,
    threshold: float,
    previous_level: str | None = None,
    margin: float | None = None,
) -> str:
    """Niveau avec hystérésis : montée immédiate, descente d'un cran seulement sous le seuil de sortie.

    Sans niveau précédent, se comporte comme `level_for`.
    """
    if margin is None:
        margin = float(ALERT_CONFIG.get("hysteresis_margin", 0.9))
    raw = level_for(score, threshold)
    if previous_level is None or previous_level not in LEVELS:
        return raw
    if level_index(raw) >= level_index(previous_level):
        return raw
    floor = _level_floor(previous_level, threshold)
    if score < margin * floor:
        return LEVELS[max(level_index(previous_level) - 1, 0)]
    return previous_level
