"""Tests de l'API FastAPI (S8)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_PARQUET = PROJECT_ROOT / "data" / "demo_unseen_sample.parquet"
DEMO_CSV = PROJECT_ROOT / "data" / "demo_unseen_sample.csv"


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_version"] == "s7-v1"
    assert payload["n_features"] == 186
    assert "binary_attack" in payload["thresholds"]


def test_predict_json(client: TestClient) -> None:
    frame = pd.read_parquet(DEMO_PARQUET).head(20)
    payload = {
        "flows": frame.to_dict(orient="records"),
        "limit": 5,
        "explain": True,
        "max_explanations": 2,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    result = response.json()
    assert result["input_rows"] == 20
    assert result["returned_alerts"] <= 5
    assert result["labels_available"] is True
    assert len(result["alerts"]) == result["returned_alerts"]
    assert len(result["alerts"][0]["top_factors"]) > 0


def test_predict_csv_upload(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={
            "file": (
                "demo.csv",
                DEMO_CSV.read_bytes(),
                "text/csv",
            )
        },
        data={
            "limit": "5",
            "explain": "false",
            "max_explanations": "0",
        },
    )
    assert response.status_code == 200
    result = response.json()
    assert result["input_rows"] == 300
    assert result["returned_alerts"] <= 5
    assert result["alerts"][0]["top_factors"] == []


def test_predict_parquet_upload(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={
            "file": (
                "demo.parquet",
                DEMO_PARQUET.read_bytes(),
                "application/octet-stream",
            )
        },
        data={"limit": "3", "explain": "false"},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["input_rows"] == 300
    assert result["returned_alerts"] <= 3


def test_predict_invalid_missing_columns(client: TestClient) -> None:
    response = client.post(
        "/predict",
        json=[{"proto": "tcp"}],
    )
    assert response.status_code == 400
    assert "Colonnes manquantes" in response.json()["detail"]


def test_predict_unsupported_content_type(client: TestClient) -> None:
    response = client.post(
        "/predict",
        content=json.dumps({"flows": []}),
        headers={"Content-Type": "text/plain"},
    )
    assert response.status_code == 415
