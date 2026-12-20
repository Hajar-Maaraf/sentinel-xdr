"""Contrôles du lot et du parcours de revue avant la soutenance."""
import hashlib
import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src import decisions
from src.audit import read_events

ROOT = Path(__file__).resolve().parents[1]


def test_sample_origin_and_validation_separation(engine, sample_frame):
    data = ROOT / "data"
    manifest = json.loads((data / "sample_flows_manifest.json").read_text())
    raw = (data / "sample_flows.parquet").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest["sha256_parquet"]
    assert len(sample_frame) == manifest["n_rows"] == 300
    assert sample_frame.attack_cat.value_counts().to_dict() == manifest["class_counts"]
    validation = pd.read_parquet(data / "processed/val.parquet")
    assert sample_frame.merge(validation, on=engine.feature_columns).empty
    test = pd.read_parquet(data / "processed/test.parquet")
    assert len(sample_frame.merge(test, how="inner", validate="many_to_one")) == 300


def test_review_anomaly_with_journal(audit_db):
    app = AppTest.from_file(str(ROOT / "ui/app.py"), default_timeout=90).run()
    app.button(key="analyze_sample").click().run()
    assert not app.exception and not app.error
    result = app.session_state["analysis"]["result"]
    assert result["total_alerts"] == 277
    assert result["evaluation"]["alert_metrics"]["fp"] == 14
    assert app.selectbox[0].value == "XDR-000087"
    app.multiselect[0].set_value(["Faible"]).run()
    assert app.selectbox[0].value == "XDR-000119"
    app.button(key="false-positive-XDR-000119").click().run()
    assert not app.exception and not app.error
    event, = read_events(event="analyst_decision")
    assert event["analysis_id"] == result["analysis_id"]
    assert event["decision"] == "faux_positif"
    rows = decisions.details(event["analysis_id"])
    assert len(rows) == 300
    assert rows.loc[event["row_index"], "categorie"] == "Anomalie non typée"
    assert len(decisions.recent()) == 1
