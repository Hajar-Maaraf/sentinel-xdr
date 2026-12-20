"""Tests du journal d'audit (S8)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from src.audit import log_event, read_events

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PARQUET = PROJECT_ROOT / "data" / "sample_flows.parquet"


def test_log_event_and_read_events(tmp_path, monkeypatch) -> None:
    log_path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("SENTINEL_AUDIT_LOG", str(log_path))

    log_event("ui_analysis", source="Échantillon d'exemple", input_rows=300)
    log_event("analyst_decision", alert_id="XDR-000001", decision="confirmee")

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["event"] == "ui_analysis"

    events = read_events(limit=10)
    assert [event["event"] for event in events] == [
        "ui_analysis",
        "analyst_decision",
    ]
    decisions = read_events(limit=10, event="analyst_decision")
    assert len(decisions) == 1
    assert decisions[0]["decision"] == "confirmee"


def test_api_predict_writes_audit_trail(tmp_path, monkeypatch) -> None:
    log_path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("SENTINEL_AUDIT_LOG", str(log_path))
    client = TestClient(app)

    frame = pd.read_parquet(SAMPLE_PARQUET).head(10)
    response = client.post(
        "/predict",
        json={
            "flows": frame.to_dict(orient="records"),
            "limit": 5,
            "explain": False,
            "max_explanations": 0,
        },
    )
    assert response.status_code == 200

    audit_response = client.get("/audit", params={"event": "prediction"})
    assert audit_response.status_code == 200
    payload = audit_response.json()
    assert payload["count"] >= 1
    prediction = payload["events"][-1]
    assert prediction["analysis_id"] == response.json()["analysis_id"]
    assert prediction["event"] == "prediction"
    assert prediction["source"] == "json"
    assert prediction["input_rows"] == 10
    assert prediction["explain"] is False
    assert "timestamp" in prediction
    assert prediction["duration_ms"] >= 0

    requests = client.get("/audit", params={"event": "api_request"}).json()
    assert any(entry["path"] == "/predict" for entry in requests["events"])
