"""Journal d'audit Sentinel-XDR AI.

Trace les analyses, les prédictions et les décisions analyste dans un
fichier JSONL append-only. Le chemin peut être surchargé avec la variable
d'environnement SENTINEL_AUDIT_LOG (utile pour les tests).
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT_LOG = PROJECT_ROOT / "logs" / "audit.jsonl"
AUDIT_ENV_VAR = "SENTINEL_AUDIT_LOG"
_LOCK = threading.Lock()


def audit_log_path() -> Path:
    override = os.environ.get(AUDIT_ENV_VAR)
    return Path(override) if override else DEFAULT_AUDIT_LOG


def log_event(event: str, **fields) -> dict:
    """Ajoute un événement horodaté au journal d'audit."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": str(event),
    }
    record.update(fields)

    path = audit_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str)
    with _LOCK:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    return record


def read_events(limit: int = 50, event: str | None = None) -> list[dict]:
    """Retourne les derniers événements du journal (ordre chronologique)."""
    path = audit_log_path()
    if not path.exists():
        return []

    limit = max(0, int(limit))
    with _LOCK:
        lines = path.read_text(encoding="utf-8").splitlines()

    events = []
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event and record.get("event") != event:
            continue
        events.append(record)
        if len(events) >= limit:
            break
    return list(reversed(events))
