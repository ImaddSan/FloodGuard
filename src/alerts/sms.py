# -*- coding: utf-8 -*-
"""Génération des messages SMS multilingues (français, fon, yoruba, dendi)."""

from __future__ import annotations

from src.alerts.levels import ACTION_BY_LEVEL, level_for
from src.config import ALERT_CONFIG, COMMUNE_BY_NAME

__all__ = ["available_languages", "build_alert", "render_sms"]


def available_languages(config: dict | None = None) -> list[str]:
    """Langues disposant d'un modèle de message."""
    cfg = config or ALERT_CONFIG
    return list((cfg.get("templates") or {}).keys())


def _truncate(text: str, max_length: int) -> str:
    if max_length <= 0 or len(text) <= max_length:
        return text
    cut = text[: max_length - 1].rsplit(" ", 1)[0]
    return (cut or text[: max_length - 1]) + "…"


def render_sms(
    commune: str,
    score: float,
    level: str,
    language: str | None = None,
    action: str | None = None,
    config: dict | None = None,
) -> str:
    """Rend un message SMS court pour une commune, un score et un niveau donnés."""
    cfg = config or ALERT_CONFIG
    languages = cfg.get("templates") or {}
    lang = language if language in languages else cfg.get("default_language", "fr")
    templates = languages.get(lang) or languages.get("fr") or {}
    template = templates.get(level) or templates.get(cfg.get("sms_min_level", "Vigilance Orange")) or ""
    action_text = action or ACTION_BY_LEVEL.get(level, "")
    text = template.format(
        commune=commune,
        score=int(round(float(score) * 100)),
        level=level,
        action=action_text,
    )
    return _truncate(" ".join(text.split()), int(cfg.get("sms_max_length", 320)))


def build_alert(
    commune: str,
    score: float,
    threshold: float,
    language: str | None = None,
    department: str | None = None,
    action: str | None = None,
    level: str | None = None,
    config: dict | None = None,
) -> dict:
    """Construit la charge utile complète d'une alerte SMS."""
    cfg = config or ALERT_CONFIG
    lang = language if language in (cfg.get("templates") or {}) else cfg.get("default_language", "fr")
    lvl = level or level_for(score, threshold)
    info = COMMUNE_BY_NAME.get(commune, {})
    dept = department or info.get("department", "")
    act = action or ACTION_BY_LEVEL.get(lvl, "")
    return {
        "commune": commune,
        "department": dept,
        "level": lvl,
        "score": round(float(score), 4),
        "score_pct": int(round(float(score) * 100)),
        "threshold": round(float(threshold), 4),
        "language": lang,
        "action": act,
        "message": render_sms(commune, score, lvl, language=lang, action=act, config=cfg),
    }
