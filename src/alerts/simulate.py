# -*- coding: utf-8 -*-
"""Simulateur de diffusion SMS (hystérésis + cooldown).

Usage :
    python -m src.alerts.simulate --language fr --dry-run --limit 10
    python -m src.alerts.simulate --demo --epochs 3 --step-hours 6 --dry-run
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.alerts.levels import threshold_for_zone, zone_for_department
from src.alerts.manager import AlertManager
from src.config import DASHBOARD_JSON


def run_simulation(
    language: str = "fr",
    dry_run: bool = True,
    demo: bool = False,
    epochs: int = 3,
    step_hours: float = 6.0,
    state_path: str | Path | None = None,
    limit: int | None = None,
    now: datetime | None = None,
) -> list[dict]:
    """Évalue la diffusion SMS de toutes les communes (un ou plusieurs créneaux horaires)."""
    if not DASHBOARD_JSON.exists():
        raise FileNotFoundError(
            f"{DASHBOARD_JSON} est absent : lance d'abord `python floodguard.py`."
        )
    data = json.loads(DASHBOARD_JSON.read_text(encoding="utf-8"))
    base_threshold = float(data["threshold"])
    communes = data["communes"][:limit] if limit else data["communes"]
    manager = AlertManager(state_path=state_path)
    start = now or datetime.now(timezone.utc)
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    n_epochs = epochs if demo else 1
    reports = []
    for epoch in range(n_epochs):
        epoch_time = start + timedelta(hours=epoch * step_hours)
        rows = []
        for row in communes:
            dept = row["department"]
            zone = row.get("zone") or zone_for_department(dept)
            threshold = threshold_for_zone(zone, base_threshold)
            rows.append(
                manager.evaluate(
                    row["commune"],
                    score=float(row["risk_mean"]),
                    threshold=threshold,
                    language=language,
                    department=dept,
                    now=epoch_time,
                    dry_run=dry_run,
                )
            )
        sent = [row for row in rows if row["should_send"]]
        reports.append(
            {
                "epoch": epoch,
                "time": epoch_time.isoformat(),
                "evaluated": len(rows),
                "sent": len(sent),
                "suppressed_cooldown": sum(1 for row in rows if row["reason"] == "cooldown"),
                "rows": rows,
            }
        )
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulateur SMS FloodGuard (hystérésis + cooldown)")
    parser.add_argument("--language", default="fr", help="fr, fon, yo, dendi")
    parser.add_argument("--dry-run", action="store_true", help="N'écrit pas le registre d'alertes")
    parser.add_argument("--demo", action="store_true", help="Simule plusieurs créneaux horaires")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--step-hours", type=float, default=6.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--state-file", default=None)
    args = parser.parse_args()

    reports = run_simulation(
        language=args.language,
        dry_run=args.dry_run or args.demo,
        demo=args.demo,
        epochs=args.epochs,
        step_hours=args.step_hours,
        state_path=args.state_file,
        limit=args.limit,
    )
    for report in reports:
        print(
            f"\n=== Créneau {report['time']} — {report['sent']} SMS envoyés / {report['evaluated']} communes "
            f"({report['suppressed_cooldown']} bloqués par cooldown) ==="
        )
        top = sorted(report["rows"], key=lambda r: r["score"], reverse=True)[:3]
        for row in top:
            status = f"ENVOI ({row['reason']})" if row["should_send"] else f"BLOQUÉ ({row['reason']})"
            print(f"  {row['commune']:<16} {row['score']:.3f} {row['level']:<16} {status}")
            if row["message"]:
                print(f"      SMS [{row['language']}] : {row['message']}")


if __name__ == "__main__":
    main()
