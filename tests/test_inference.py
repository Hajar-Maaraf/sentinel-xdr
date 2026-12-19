"""Tests d'intégrité du pipeline d'inférence S7/S8."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.inference import SentinelXDR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"


def test_metadata_and_feature_contract(engine: SentinelXDR) -> None:
    metadata = engine.metadata
    assert metadata["model_version"] == "s7-v1"
    assert metadata["n_features"] == 186
    assert len(engine.feature_columns) == 34
    assert "label" not in engine.feature_columns
    assert "attack_cat" not in engine.feature_columns
    assert "id" not in engine.feature_columns
    assert "Normal" in engine.attack_classes
    assert len(engine.attack_classes) == 10


def test_thresholds_are_frozen_from_s6_and_s4(engine: SentinelXDR) -> None:
    s6 = json.loads(
        (REPORT_DIR / "s6_calibration_explain.json").read_text(
            encoding="utf-8"
        )
    )
    s4 = json.loads(
        (REPORT_DIR / "s4_isolation_forest.json").read_text(
            encoding="utf-8"
        )
    )
    expected_binary = s6["targets"]["label"]["threshold_selection"][
        "threshold"
    ]
    expected_anomaly = s4["threshold_selection"]["threshold"]

    assert engine.binary_threshold == expected_binary
    assert engine.anomaly_threshold == expected_anomaly
    assert engine.metadata["thresholds"]["binary_attack"] == expected_binary
    assert engine.metadata["thresholds"]["anomaly_score"] == expected_anomaly


def test_sample_is_unseen_by_train(engine: SentinelXDR) -> None:
    sample = pd.read_parquet(
        PROJECT_ROOT / "data" / "sample_flows.parquet"
    )
    train = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "train.parquet")
    sample_hashes = set(
        pd.util.hash_pandas_object(
            sample[engine.feature_columns].astype(str),
            index=False,
        ).tolist()
    )
    train_hashes = set(
        pd.util.hash_pandas_object(
            train[engine.feature_columns].astype(str),
            index=False,
        ).tolist()
    )
    assert sample_hashes.isdisjoint(train_hashes)


def test_preprocessing_is_finite_and_reusable(engine: SentinelXDR) -> None:
    sample = pd.read_parquet(
        PROJECT_ROOT / "data" / "sample_flows.parquet"
    )
    transformed, model_input = engine._prepare_input(sample)
    assert transformed.shape[0] == len(sample)
    assert transformed.shape[1] == engine.metadata["n_features"]
    dense = transformed.toarray()
    assert np.isfinite(dense).all()
    assert list(model_input.columns) == engine.feature_columns


def test_sample_predictions_fpr_and_class_errors(
    engine: SentinelXDR,
    sample_frame: pd.DataFrame,
    sample_result: dict,
) -> None:
    assert sample_result["input_rows"] == 300
    assert sample_result["total_alerts"] > 0
    assert sample_result["labels_available"] is True

    evaluation = sample_result["evaluation"]
    metrics = evaluation["binary_metrics"]
    matrix = metrics["confusion_matrix"]["matrix"]
    tn, fp, fn, tp = matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1]
    expected_fpr = fp / (fp + tn) if (fp + tn) else 0.0
    expected_recall = tp / (tp + fn) if (tp + fn) else 0.0

    assert metrics["fpr_attack"] == expected_fpr
    assert metrics["recall_attack"] == expected_recall
    assert 0.0 <= metrics["fpr_attack"] <= 1.0
    assert 0.0 <= metrics["recall_attack"] <= 1.0

    typing = evaluation["typing_metrics"]
    assert typing["n_true_attacks"] > 0
    assert typing["n_detected_by_binary"] > 0
    assert len(evaluation["per_class_typing"]) == 9
    assert all(
        "attack_category" in row
        for row in evaluation["per_class_typing"]
    )


def test_explanations_are_available_for_alerts(
    engine: SentinelXDR,
    sample_frame: pd.DataFrame,
    sample_result: dict,
) -> None:
    alert = sample_result["alerts"][0]
    explanation = engine.explain_flow(sample_frame, alert["row_index"])
    assert explanation["alert_id"] == alert["alert_id"]
    assert explanation["severity"] in {
        "Critique",
        "Élevée",
        "Moyenne",
        "Faible",
        "Info",
    }
    assert len(explanation["binary_top_factors"]) == 8
    contributions = [
        abs(item["contribution"])
        for item in explanation["binary_top_factors"]
    ]
    assert contributions == sorted(contributions, reverse=True)
    assert explanation["attack_category"]
