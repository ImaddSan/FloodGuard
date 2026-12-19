# -*- coding: utf-8 -*-
from datetime import datetime, timedelta, timezone

import pytest

from src.alerts.levels import (
    ACTION_BY_LEVEL,
    LEVELS,
    level_for,
    level_with_hysteresis,
    threshold_for_zone,
    zone_for_department,
)
from src.alerts.manager import AlertManager
from src.alerts.sms import available_languages, build_alert, render_sms
from src.config import ALERT_CONFIG


def test_level_for_boundaries():
    threshold = 0.4
    assert level_for(threshold + 0.15, threshold) == "Alerte Rouge"
    assert level_for(threshold + 0.10, threshold) == "Vigilance Orange"
    assert level_for(threshold, threshold) == "Vigilance Orange"
    assert level_for(0.7 * threshold, threshold) == "Vigilance Jaune"
    assert level_for(0.7 * threshold - 0.001, threshold) == "Risque Faible"


def test_hysteresis_keeps_level_near_threshold_and_drops_one_step():
    threshold = 0.4
    assert level_with_hysteresis(0.38, threshold, "Vigilance Orange") == "Vigilance Orange"
    assert level_with_hysteresis(0.30, threshold, "Vigilance Orange") == "Vigilance Jaune"
    assert level_with_hysteresis(0.60, threshold, "Vigilance Jaune") == "Alerte Rouge"
    assert level_with_hysteresis(0.30, threshold, None) == "Vigilance Jaune"
    assert level_with_hysteresis(0.30, threshold, "Risque Faible") == "Vigilance Jaune"
    # Sortie de Rouge : un seul cran à la fois
    assert level_with_hysteresis(0.20, threshold, "Alerte Rouge") == "Vigilance Orange"


def test_zone_threshold_and_mapping():
    assert zone_for_department("Atlantique") == "Littoral"
    assert zone_for_department("Alibori") == "Nord / Niger"
    assert zone_for_department("Ouémé") == "Sud / Ouémé"
    assert zone_for_department("Inconnu") == "Autre"
    assert threshold_for_zone("Littoral", 0.4) == pytest.approx(0.4)
    custom = {"thresholds": {"zones": {"Littoral": 0.05}}}
    assert threshold_for_zone("Littoral", 0.4, custom) == pytest.approx(0.45)
    assert threshold_for_zone("Autre", 0.4, custom) == pytest.approx(0.4)
    assert threshold_for_zone("Littoral", 0.99, {"thresholds": {"zones": {"Littoral": 0.5}}}) == pytest.approx(0.99)


def test_render_sms_all_languages_contain_commune_and_score():
    languages = available_languages()
    assert "fr" in languages
    for lang in languages:
        for level in LEVELS:
            message = render_sms("Cotonou", 0.82, level, language=lang)
            assert "Cotonou" in message
            assert "82" in message
            assert len(message) <= ALERT_CONFIG["sms_max_length"]


def test_render_sms_unknown_language_falls_back_to_french():
    fallback = render_sms("Sô-Ava", 0.5, "Vigilance Orange", language="xx")
    assert fallback == render_sms("Sô-Ava", 0.5, "Vigilance Orange", language="fr")


def test_render_sms_truncates_long_message():
    long_name = "Commune " + "trèslongue " * 40
    message = render_sms(long_name, 0.9, "Alerte Rouge", language="fr")
    assert len(message) <= ALERT_CONFIG["sms_max_length"]
    assert message.endswith("…")


def test_build_alert_contains_metadata():
    alert = build_alert("Cotonou", 0.9, 0.4, language="fr")
    assert alert["department"] == "Littoral"
    assert alert["level"] == "Alerte Rouge"
    assert alert["score_pct"] == 90
    assert alert["action"] == ACTION_BY_LEVEL["Alerte Rouge"]
    assert "Cotonou" in alert["message"]


def test_alert_manager_episode_escalation_cooldown_and_reset(tmp_path):
    state = tmp_path / "state.json"
    manager = AlertManager(state_path=state)
    t0 = datetime(2026, 9, 1, 6, 0, tzinfo=timezone.utc)
    threshold = 0.4

    first = manager.evaluate("Cotonou", 0.45, threshold, department="Littoral", now=t0)
    assert first["level"] == "Vigilance Orange"
    assert first["should_send"] and first["reason"] == "nouvelle_alerte"
    assert "Cotonou" in first["message"]

    second = manager.evaluate("Cotonou", 0.46, threshold, department="Littoral", now=t0 + timedelta(hours=3))
    assert not second["should_send"]
    assert second["reason"] == "cooldown"
    assert second["cooldown_remaining_hours"] == pytest.approx(9.0, abs=0.1)

    third = manager.evaluate("Cotonou", 0.7, threshold, department="Littoral", now=t0 + timedelta(hours=4))
    assert third["level"] == "Alerte Rouge"
    assert third["should_send"] and third["reason"] == "escalade"

    fourth = manager.evaluate("Cotonou", 0.7, threshold, department="Littoral", now=t0 + timedelta(hours=17))
    assert fourth["should_send"] and fourth["reason"] == "rappel"

    # Descente très basse : l'hystérésis ne baisse que d'un cran (Rouge -> Orange), bloqué par cooldown
    fifth = manager.evaluate("Cotonou", 0.2, threshold, department="Littoral", now=t0 + timedelta(hours=18))
    assert fifth["level"] == "Vigilance Orange"
    assert not fifth["should_send"] and fifth["reason"] == "cooldown"

    # Cran suivant : Jaune (sous le seuil SMS) -> épisode réinitialisé
    sixth = manager.evaluate("Cotonou", 0.2, threshold, department="Littoral", now=t0 + timedelta(hours=19))
    assert sixth["level"] == "Vigilance Jaune"
    assert not sixth["should_send"] and sixth["reason"] == "sous_seuil"
    assert sixth["message"] == ""

    # Nouvel épisode : l'alerte repart immédiatement
    seventh = manager.evaluate("Cotonou", 0.5, threshold, department="Littoral", now=t0 + timedelta(hours=20))
    assert seventh["should_send"] and seventh["reason"] == "nouvelle_alerte"

    assert state.exists()
    assert "Cotonou" in AlertManager(state_path=state).state


def test_alert_manager_declassement_after_cooldown(tmp_path):
    manager = AlertManager(state_path=tmp_path / "state.json")
    t0 = datetime(2026, 9, 1, 6, 0, tzinfo=timezone.utc)
    assert manager.evaluate("Sô-Ava", 0.7, 0.4, now=t0)["should_send"]
    downgrade = manager.evaluate("Sô-Ava", 0.45, 0.4, now=t0 + timedelta(hours=13))
    assert downgrade["level"] == "Vigilance Orange"
    assert downgrade["should_send"] and downgrade["reason"] == "declassement"


def test_alert_manager_dry_run_does_not_write_state(tmp_path):
    state = tmp_path / "state.json"
    manager = AlertManager(state_path=state)
    now = datetime(2026, 9, 1, 6, 0, tzinfo=timezone.utc)
    result = manager.evaluate("Malanville", 0.8, 0.4, now=now, dry_run=True)
    assert result["should_send"] and result["reason"] == "nouvelle_alerte"
    assert not state.exists()
    assert manager.state == {}
