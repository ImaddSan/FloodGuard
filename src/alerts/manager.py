# -*- coding: utf-8 -*-
"""Registre d'alertes : hystérésis, cooldown et anti-fatigue d'alerte."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.alerts.levels import ACTION_BY_LEVEL, level_index, level_with_hysteresis
from src.alerts.sms import render_sms
from src.config import ALERT_CONFIG, ALERT_STATE_PATH


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


class AlertManager:
    """Décide quels SMS envoyer, avec hystérésis et cooldown par commune.

    Règles :
      - montée de niveau : envoi immédiat (escalade) ;
      - même niveau : rappel seulement après `cooldown_hours` ;
      - niveau sous `sms_min_level` : aucun envoi et nouvel épisode réinitialisé ;
      - descente : un seul cran à la fois, et seulement sous `hysteresis_margin` x seuil de sortie.
    """

    def __init__(self, state_path: str | Path | None = None, config: dict | None = None):
        self.config = config or ALERT_CONFIG
        self.state_path = Path(state_path) if state_path else ALERT_STATE_PATH
        self.state: dict = self._load()

    def _load(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")

    def reset(self) -> None:
        self.state = {}
        if self.state_path.exists():
            self.state_path.unlink()

    def evaluate(
        self,
        commune: str,
        score: float,
        threshold: float,
        language: str | None = None,
        department: str = "",
        now: datetime | None = None,
        dry_run: bool = False,
    ) -> dict:
        """Évalue une commune et met à jour le registre (sauf en mode `dry_run`)."""
        cfg = self.config
        now = now or utc_now()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        prev = self.state.get(commune, {})
        prev_level = prev.get("level")
        level = level_with_hysteresis(score, threshold, prev_level, cfg.get("hysteresis_margin"))
        prev_sent = prev.get("last_sent_level")
        last_sent = _parse_dt(prev.get("last_sent"))
        cooldown = timedelta(hours=float(cfg.get("cooldown_hours", 12)))
        min_idx = level_index(cfg.get("sms_min_level", "Vigilance Orange"))
        lang = language if language in (cfg.get("templates") or {}) else cfg.get("default_language", "fr")

        should_send = False
        reason = "sous_seuil"
        if level_index(level) >= min_idx:
            if prev_sent is None:
                should_send, reason = True, "nouvelle_alerte"
            elif level_index(level) > level_index(prev_sent):
                should_send, reason = True, "escalade"
            elif last_sent is None or (now - last_sent) >= cooldown:
                should_send = True
                reason = "rappel" if level_index(level) == level_index(prev_sent) else "declassement"
            else:
                reason = "cooldown"

        remaining = 0.0
        if reason == "cooldown" and last_sent is not None:
            remaining = max(0.0, (cooldown - (now - last_sent)).total_seconds() / 3600.0)

        message = ""
        if level_index(level) >= min_idx:
            message = render_sms(
                commune,
                score,
                level,
                language=lang,
                action=ACTION_BY_LEVEL.get(level),
                config=cfg,
            )

        if not dry_run:
            record: dict = {"level": level, "score": round(float(score), 4), "updated_at": now.isoformat()}
            if level_index(level) < min_idx:
                # Nouvel épisode : on oublie l'ancien envoi pour qu'une future alerte reparte.
                pass
            else:
                if should_send:
                    record["last_sent"] = now.isoformat()
                    record["last_sent_level"] = level
                else:
                    if prev.get("last_sent"):
                        record["last_sent"] = prev["last_sent"]
                    if prev_sent:
                        record["last_sent_level"] = prev_sent
            self.state[commune] = record
            self._save()

        return {
            "commune": commune,
            "department": department,
            "level": level,
            "score": round(float(score), 4),
            "threshold": round(float(threshold), 4),
            "should_send": should_send,
            "reason": reason,
            "cooldown_remaining_hours": round(remaining, 2),
            "language": lang,
            "action": ACTION_BY_LEVEL.get(level, ""),
            "message": message,
        }
