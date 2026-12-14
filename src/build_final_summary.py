"""S9 : synthèse comparative finale pour la soutenance Sentinel-XDR AI."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.inference import ARTIFACT_DIR, PROJECT_ROOT, SentinelXDR

REPORT_DIR = PROJECT_ROOT / "reports"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
TEST_PATH = DATA_DIR / "test.parquet"
BINARY_CLASSES = ["Normal", "Attack"]
ATTACK_CLASSES = [
    "Analysis",
    "Backdoor",
    "DoS",
    "Exploits",
    "Fuzzers",
    "Generic",
    "Normal",
    "Reconnaissance",
    "Shellcode",
    "Worms",
]


def load_report(name: str) -> dict:
    path = REPORT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Rapport absent : {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _float(value: Any) -> float | None:
    return None if value is None else float(value)


def _int(value: Any) -> int | None:
    return None if value is None else int(value)


def _extract_metrics(metrics: dict, target_type: str) -> dict:
    per_class = metrics.get("per_class") or {}
    if target_type in {"binary", "anomaly"}:
        attack = per_class.get("Attack", {})
        recall = metrics.get("recall_attack")
        if recall is None:
            recall = attack.get("recall")
        fpr = metrics.get("fpr_attack")
        if fpr is None:
            fpr = attack.get("fpr")
        pr_auc = metrics.get("pr_auc_attack")
        recall_metric = "attack"
        fpr_metric = "attack"
        pr_auc_metric = "attack"
    else:
        recall = metrics.get("macro_recall")
        fpr = metrics.get("macro_fpr")
        pr_auc = metrics.get("macro_pr_auc")
        recall_metric = "macro"
        fpr_metric = "macro"
        pr_auc_metric = "macro"

    return {
        "n_samples": _int(metrics.get("n_samples")),
        "accuracy": _float(metrics.get("accuracy")),
        "macro_f1": _float(metrics.get("macro_f1")),
        "recall": _float(recall),
        "recall_metric": recall_metric,
        "fpr": _float(fpr),
        "fpr_metric": fpr_metric,
        "pr_auc": _float(pr_auc),
        "pr_auc_metric": pr_auc_metric,
        "per_class_recall": {
            str(name): _float(values.get("recall"))
            for name, values in per_class.items()
        },
        "per_class_support": {
            str(name): _int(values.get("support"))
            for name, values in per_class.items()
        },
    }


def _latency_from_report(report: dict, split: str) -> dict:
    inference = report.get("inference", {}).get(split, {})
    return {
        "model_only_ms_per_1000_flows": _float(
            (inference.get("model_only") or {}).get("ms_per_1000_flows")
        ),
        "end_to_end_ms_per_1000_flows": _float(
            (inference.get("end_to_end") or {}).get("ms_per_1000_flows")
        ),
        "model_only_flows_per_second": _float(
            (inference.get("model_only") or {}).get("flows_per_second")
        ),
        "end_to_end_flows_per_second": _float(
            (inference.get("end_to_end") or {}).get("flows_per_second")
        ),
    }


def _training_summary(report: dict) -> dict:
    training = report.get("training") or {}
    keys = [
        "fit_seconds",
        "n_train",
        "n_features",
        "n_train_normal",
        "converged",
        "n_iter",
    ]
    return {key: training.get(key) for key in keys if key in training}


def _median_seconds(function, repeats: int) -> float:
    function()
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        timings.append(time.perf_counter() - start)
    return statistics.median(timings)


def _ms_per_1000(seconds: float | None, n_rows: int) -> float | None:
    if seconds is None or n_rows <= 0:
        return None
    return float(seconds * 1_000_000.0 / n_rows)


def measure_calibrated_latency(
    engine: SentinelXDR,
    test_frame: pd.DataFrame,
    repeats: int = 3,
) -> dict:
    n_rows = len(test_frame)
    transformed, _ = engine._prepare_input(test_frame)

    def preprocessing():
        return engine._prepare_input(test_frame)

    def binary_only():
        return engine.binary_calibrated.predict_proba(transformed)

    def multiclass_only():
        return engine.multiclass_calibrated.predict_proba(transformed)

    def binary_end_to_end():
        x, _ = engine._prepare_input(test_frame)
        return engine.binary_calibrated.predict_proba(x)

    def multiclass_end_to_end():
        x, _ = engine._prepare_input(test_frame)
        return engine.multiclass_calibrated.predict_proba(x)

    def deployed_end_to_end():
        x, _ = engine._prepare_input(test_frame)
        return engine._score(x)

    timings = {
        "preprocessing": _median_seconds(preprocessing, repeats),
        "binary_model_only": _median_seconds(binary_only, repeats),
        "multiclass_model_only": _median_seconds(multiclass_only, repeats),
        "binary_end_to_end": _median_seconds(binary_end_to_end, repeats),
        "multiclass_end_to_end": _median_seconds(
            multiclass_end_to_end,
            repeats,
        ),
        "deployed_end_to_end": _median_seconds(deployed_end_to_end, repeats),
    }
    return {
        "measurement": (
            "Médiane de plusieurs passes sur le test complet, CPU, "
            "sans SHAP."
        ),
        "n_rows": int(n_rows),
        "repeats": int(repeats),
        "preprocessing_ms_per_1000_flows": _ms_per_1000(
            timings["preprocessing"],
            n_rows,
        ),
        "binary_model_only_ms_per_1000_flows": _ms_per_1000(
            timings["binary_model_only"],
            n_rows,
        ),
        "binary_end_to_end_ms_per_1000_flows": _ms_per_1000(
            timings["binary_end_to_end"],
            n_rows,
        ),
        "multiclass_model_only_ms_per_1000_flows": _ms_per_1000(
            timings["multiclass_model_only"],
            n_rows,
        ),
        "multiclass_end_to_end_ms_per_1000_flows": _ms_per_1000(
            timings["multiclass_end_to_end"],
            n_rows,
        ),
        "deployed_end_to_end_ms_per_1000_flows": _ms_per_1000(
            timings["deployed_end_to_end"],
            n_rows,
        ),
        "deployed_end_to_end_flows_per_second": float(
            n_rows / timings["deployed_end_to_end"]
        ),
    }


def build_logreg() -> dict:
    label = load_report("baseline_logreg_label.json")
    multiclass = load_report("baseline_logreg_attack_cat.json")
    targets = {}
    for target, report, target_type in (
        ("label", label, "binary"),
        ("attack_cat", multiclass, "multiclass"),
    ):
        targets[target] = {
            "config": report.get("hyperparameters"),
            "training": _training_summary(report),
            "val": _extract_metrics(
                report["evaluation"]["val"],
                target_type,
            ),
            "test": _extract_metrics(
                report["evaluation"]["test"],
                target_type,
            ),
            "latency": {
                split: _latency_from_report(report, split)
                for split in ("val", "test")
            },
        }
    return {
        "id": "logreg",
        "name": "Régression logistique",
        "family": "Baseline linéaire",
        "source": "S3",
        "targets": targets,
        "limitations": [
            "Modèle linéaire : sous-apprend les interactions réseau complexes.",
            "FPR test élevé malgré un rappel correct.",
            "Sert de référence basse pour mesurer l'apport des arbres.",
        ],
    }


def build_tree_methods() -> list[dict]:
    report = load_report("s4_supervised.json")
    methods = []
    for model_key, display, family, limitations in (
        (
            "RandomForest",
            "Random Forest",
            "Ensemble d'arbres",
            [
                "Bon rappel mais FPR test supérieur à XGBoost.",
                "Plus lent à l'inférence que XGBoost sur ce pipeline.",
                "Le multi-classe reste limité sur les classes rares.",
            ],
        ),
        (
            "XGBoost",
            "XGBoost brut",
            "Boosting d'arbres",
            [
                "Meilleur compromis supervisé de la phase S4.",
                "Seuil binaire 0,5 : le rappel peut être amélioré au prix du FPR.",
                "Le typage multi-classe reste la partie la plus fragile.",
            ],
        ),
    ):
        targets = {}
        for target, target_type in (
            ("label", "binary"),
            ("attack_cat", "multiclass"),
        ):
            entry = report[target][model_key]
            targets[target] = {
                "config": entry.get("selected_config"),
                "class_imbalance": entry.get("class_imbalance"),
                "decision_rule": entry.get("decision_rule"),
                "training": _training_summary(entry),
                "val": _extract_metrics(
                    entry["evaluation"]["val"],
                    target_type,
                ),
                "test": _extract_metrics(
                    entry["evaluation"]["test"],
                    target_type,
                ),
                "latency": {
                    split: _latency_from_report(entry, split)
                    for split in ("val", "test")
                },
            }
        methods.append(
            {
                "id": model_key.lower(),
                "name": display,
                "family": family,
                "source": "S4",
                "targets": targets,
                "limitations": limitations,
            }
        )
    return methods


def build_mlp() -> dict:
    report = load_report("s5_mlp.json")
    targets = {}
    for target, target_type in (
        ("label", "binary"),
        ("attack_cat", "multiclass"),
    ):
        entry = report["targets"][target]
        targets[target] = {
            "config": {
                "architecture": entry.get("architecture"),
                "training_config": entry.get("training_config"),
                "class_imbalance": entry.get("class_imbalance"),
            },
            "training": _training_summary(entry),
            "val": _extract_metrics(
                entry["evaluation"]["val"],
                target_type,
            ),
            "test": _extract_metrics(
                entry["evaluation"]["test"],
                target_type,
            ),
            "latency": {
                split: _latency_from_report(entry, split)
                for split in ("val", "test")
            },
            "history": {
                "epochs": len(entry.get("history", [])),
                "early_stopping_metric": "macro_f1_val",
            },
        }
    return {
        "id": "mlp",
        "name": "MLP PyTorch",
        "family": "Réseau de neurones",
        "source": "S5",
        "targets": targets,
        "limitations": [
            "Inférieur à XGBoost sur les deux cibles en Macro-F1 test.",
            "Entraînement plus long et dépendant de l'early stopping.",
            "Pas retenu pour le pipeline final, mais utile comme comparaison.",
        ],
    }


def build_isolation_forest() -> dict:
    report = load_report("s4_isolation_forest.json")
    target = {
        "config": report.get("hyperparameters"),
        "threshold": _float(report.get("threshold_selection", {}).get("threshold")),
        "decision_rule": "Anomalie si score >= seuil S4 figé",
        "training": _training_summary(report),
        "val": _extract_metrics(report["evaluation"]["val"], "anomaly"),
        "test": _extract_metrics(report["evaluation"]["test"], "anomaly"),
        "latency": {
            split: _latency_from_report(report, split)
            for split in ("val", "test")
        },
        "detection_by_attack_cat": report.get("detection_by_attack_cat"),
    }
    return {
        "id": "isolation_forest",
        "name": "Isolation Forest",
        "family": "Détection d'anomalies",
        "source": "S4",
        "targets": {"anomaly": target},
        "limitations": [
            "Apprentissage non supervisé : ne connaît pas les attaques.",
            "FPR test élevé (28,2 %) et rappel attaque faible (49,6 %).",
            "Ne prédit pas attack_cat : signal complémentaire, pas classifieur principal.",
        ],
    }


def build_calibrated(
    latency: dict,
) -> dict:
    report = load_report("s6_calibration_explain.json")
    targets = {}
    for target, target_type in (
        ("label", "binary"),
        ("attack_cat", "multiclass"),
    ):
        entry = report["targets"][target]
        if target == "label":
            val = entry["val_metrics_at_selected_threshold"]
            threshold = entry.get("threshold_selection", {}).get("threshold")
            val_note = "Validation réduite à 9 630 flux (moitié dédiée)."
            model_only = latency[
                "binary_model_only_ms_per_1000_flows"
            ]
            end_to_end = latency[
                "binary_end_to_end_ms_per_1000_flows"
            ]
        else:
            val = entry["val_metrics_calibrated"]
            threshold = None
            val_note = "Validation réduite à 9 630 flux (moitié dédiée)."
            model_only = latency[
                "multiclass_model_only_ms_per_1000_flows"
            ]
            end_to_end = latency[
                "multiclass_end_to_end_ms_per_1000_flows"
            ]

        targets[target] = {
            "config": entry.get("selected_config"),
            "decision_rule": entry.get("decision_rule"),
            "threshold": _float(threshold),
            "training": _training_summary(entry),
            "validation_note": val_note,
            "val": _extract_metrics(val, target_type),
            "test": _extract_metrics(
                entry["test_evaluation"],
                target_type,
            ),
            "latency": {
                "val": None,
                "test": {
                    "model_only_ms_per_1000_flows": model_only,
                    "end_to_end_ms_per_1000_flows": end_to_end,
                    "measurement": latency["measurement"],
                },
            },
            "calibration": {
                name: {
                    "ece": _float(metrics.get("ece")),
                    "log_loss": _float(metrics.get("log_loss")),
                    "brier": _float(metrics.get("brier")),
                }
                for name, metrics in entry.get(
                    "calibration_metrics",
                    {},
                ).items()
            },
            "fpr_budget_status": entry.get("test_fpr_budget_status"),
        }
    return {
        "id": "xgboost_calibrated",
        "name": "XGBoost calibré",
        "family": "Boosting d'arbres + calibration sigmoïde",
        "source": "S6",
        "targets": targets,
        "deployed_pipeline_latency": latency,
        "limitations": [
            "La calibration améliore le rappel mais augmente le FPR.",
            "Le seuil binaire est figé à 0,4584 après sélection sur validation.",
            "Le budget FPR de 10 % est tenu en validation mais pas sur le test.",
            "La latence du pipeline complet inclut trois modèles (binaire, multi, IF).",
        ],
    }


def comparison_rows(methods: list[dict], target: str) -> list[dict]:
    rows = []
    for method in methods:
        if target not in method["targets"]:
            continue
        entry = method["targets"][target]
        test = entry["test"]
        latency = (entry.get("latency") or {}).get("test") or {}
        rows.append(
            {
                "model": method["name"],
                "source": method["source"],
                "macro_f1": test["macro_f1"],
                "recall": test["recall"],
                "recall_metric": test["recall_metric"],
                "fpr": test["fpr"],
                "fpr_metric": test["fpr_metric"],
                "pr_auc": test["pr_auc"],
                "pr_auc_metric": test["pr_auc_metric"],
                "latency_end_to_end_ms_per_1000_flows": latency.get(
                    "end_to_end_ms_per_1000_flows"
                ),
            }
        )
    return rows


def build_dataset_summary() -> dict:
    audit = load_report("audit_report.json")
    manifest = json.loads(
        (PROJECT_ROOT / "data" / "demo_unseen_sample_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    final = audit["final"]
    return {
        "raw_train_rows": int(audit["raw"]["train"]["shape"][0]),
        "raw_test_rows": int(audit["raw"]["test"]["shape"][0]),
        "train_rows": int(final["train"]["shape"][0]),
        "val_rows": int(final["val"]["shape"][0]),
        "test_rows": int(final["test"]["shape"][0]),
        "input_features": 34,
        "encoded_features": 186,
        "attack_classes": ATTACK_CLASSES,
        "test_label_distribution": final["test"]["label_distribution"],
        "test_attack_cat_distribution": final["test"][
            "attack_cat_distribution"
        ],
        "split_strategy": audit["config"]["split_strategy"],
        "random_state": int(audit["config"]["random_state"]),
        "leakage_protection": (
            "Doublons supprimés, conflits binaires nettoyés, recouvrement "
            "train/test retiré, prétraitement fit sur train uniquement."
        ),
        "demo": {
            "path": "data/demo_unseen_sample.parquet",
            "csv_path": "data/demo_unseen_sample.csv",
            "n_rows": int(manifest["n_rows"]),
            "per_class": int(manifest["per_class_target"]),
            "random_state": int(manifest["random_state"]),
            "sha256_parquet": manifest["sha256_parquet"],
            "note": manifest["note"],
        },
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}%}"


def _latency_cell(row: dict) -> str:
    value = row.get("latency_end_to_end_ms_per_1000_flows")
    return "n/a" if value is None else f"{value:.2f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_markdown(summary: dict) -> str:
    dataset = summary["dataset"]
    binary_rows = summary["comparison_test"]["binary"]
    multiclass_rows = summary["comparison_test"]["multiclass"]
    anomaly_rows = summary["comparison_test"]["anomaly"]

    binary_table = _table(
        [
            "Modèle",
            "Source",
            "Macro-F1",
            "Recall attaque",
            "FPR attaque",
            "PR-AUC attaque",
            "Latence e2e (ms/1k)",
        ],
        [
            [
                row["model"],
                row["source"],
                _fmt(row["macro_f1"]),
                _pct(row["recall"]),
                _pct(row["fpr"]),
                _fmt(row["pr_auc"]),
                _latency_cell(row),
            ]
            for row in binary_rows
        ],
    )
    multiclass_table = _table(
        [
            "Modèle",
            "Source",
            "Macro-F1",
            "Recall macro",
            "FPR macro",
            "PR-AUC macro",
            "Latence e2e (ms/1k)",
        ],
        [
            [
                row["model"],
                row["source"],
                _fmt(row["macro_f1"]),
                _pct(row["recall"]),
                _pct(row["fpr"]),
                _fmt(row["pr_auc"]),
                _latency_cell(row),
            ]
            for row in multiclass_rows
        ],
    )
    anomaly_table = _table(
        [
            "Modèle",
            "Source",
            "Macro-F1",
            "Recall attaque",
            "FPR attaque",
            "PR-AUC attaque",
            "Latence e2e (ms/1k)",
        ],
        [
            [
                row["model"],
                row["source"],
                _fmt(row["macro_f1"]),
                _pct(row["recall"]),
                _pct(row["fpr"]),
                _fmt(row["pr_auc"]),
                _latency_cell(row),
            ]
            for row in anomaly_rows
        ],
    )

    support = dataset["test_attack_cat_distribution"]
    binary_recall_rows = []
    multiclass_recall_rows = []
    for method in summary["methods"]:
        if "label" in method["targets"]:
            recall = method["targets"]["label"]["test"]["per_class_recall"]
            binary_recall_rows.append(
                [
                    method["name"],
                    _pct(recall.get("Normal")),
                    _pct(recall.get("Attack")),
                ]
            )
        if "attack_cat" in method["targets"]:
            recall = method["targets"]["attack_cat"]["test"][
                "per_class_recall"
            ]
            multiclass_recall_rows.append(
                [method["name"]]
                + [_pct(recall.get(name)) for name in ATTACK_CLASSES]
            )
        if "anomaly" in method["targets"]:
            recall = method["targets"]["anomaly"]["test"]["per_class_recall"]
            binary_recall_rows.append(
                [
                    method["name"],
                    _pct(recall.get("Normal")),
                    _pct(recall.get("Attack")),
                ]
            )

    binary_recall_table = _table(
        ["Modèle", "Recall Normal", "Recall Attack"],
        binary_recall_rows,
    )
    multiclass_recall_table = _table(
        ["Modèle"] + ATTACK_CLASSES,
        multiclass_recall_rows,
    )
    support_table = _table(
        ["Support test"] + ATTACK_CLASSES,
        [["Flux"] + [f"{support.get(name, 0):,}" for name in ATTACK_CLASSES]],
    )

    binary_fpr = summary["fpr_audit"]["binary"]
    anomaly_fpr = summary["fpr_audit"]["anomaly"]
    fpr_table = _table(
        [
            "Détecteur",
            "Seuil",
            "Recall val",
            "Recall test",
            "FPR val",
            "FPR test",
            "Écart FPR",
        ],
        [
            [
                "XGBoost calibré",
                _fmt(binary_fpr["threshold"]),
                _pct(binary_fpr["val"]["recall_attack"]),
                _pct(binary_fpr["test"]["recall_attack"]),
                _pct(binary_fpr["val"]["fpr"]),
                _pct(binary_fpr["test"]["fpr"]),
                f"+{binary_fpr['delta_test_minus_val']:.4f}",
            ],
            [
                "Isolation Forest",
                _fmt(anomaly_fpr["threshold"]),
                _pct(anomaly_fpr["val"]["recall_attack"]),
                _pct(anomaly_fpr["test"]["recall_attack"]),
                _pct(anomaly_fpr["val"]["fpr"]),
                _pct(anomaly_fpr["test"]["fpr"]),
                f"+{anomaly_fpr['delta_test_minus_val']:.4f}",
            ],
        ],
    )

    latency_rows = [
        [
            f"{row['batch_size']:,}",
            f"{row['end_to_end']['median_ms']:.2f}",
            f"{row['end_to_end']['flows_per_second']:,.0f}",
            f"{row['shap_binary']['median_ms']:.2f}",
        ]
        for row in summary["s8_pipeline_latency"]["rows"]
    ]
    latency_table = _table(
        [
            "Lot de flux",
            "Bout-en-bout (ms)",
            "Débit (flux/s)",
            "SHAP binaire (ms)",
        ],
        latency_rows,
    )

    calibrated = next(
        method
        for method in summary["methods"]
        if method["id"] == "xgboost_calibrated"
    )
    calibrated_label = calibrated["targets"]["label"]
    calibrated_category = calibrated["targets"]["attack_cat"]
    calibration_note = (
        "La calibration sigmoïde améliore nettement l'ECE multi-classe "
        f"({calibrated_category['calibration']['test_uncalibrated']['ece']:.4f} "
        f"→ {calibrated_category['calibration']['test_calibrated']['ece']:.4f}) "
        "mais ne change pas le classement PR-AUC."
    )

    limitation_lines = "\n".join(
        f"- {item}" for item in summary["limitations"]
    )
    recommendation_lines = "\n".join(
        f"- {item}" for item in summary["recommendations"]
    )

    return f"""# Sentinel-XDR AI — Synthèse finale S9

Généré le {summary['generated_at']}.

## 1. Verdict

Le pipeline retenu est **XGBoost calibré + Isolation Forest**, servi par une
API FastAPI et une console Streamlit. XGBoost est le meilleur compromis
supervisé sur le test ; la calibration et le seuil figé privilégient le rappel
au prix d'un FPR test élevé. Isolation Forest apporte un signal complémentaire
non supervisé, mais ne doit pas être utilisé seul comme classifieur.

## 2. Protocole

- Dataset : UNSW-NB15, split officiel train/test, validation interne.
- {dataset['train_rows']:,} flux train, {dataset['val_rows']:,} validation,
  {dataset['test_rows']:,} test.
- {dataset['input_features']} features brutes, {dataset['encoded_features']}
  features après encodage one-hot et standardisation.
- Prétraitement fit sur train uniquement ; val pour sélection/calibration ;
  test évalué une seule fois avec seuils figés.
- {dataset['leakage_protection']}
- Cibles : `label` (Normal/Attack) et `attack_cat` (10 classes).

## 3. Résultats binaires sur le test

{binary_table}

## 4. Résultats multi-classe sur le test

{multiclass_table}

Note : le FPR et le PR-AUC multi-classe sont des moyennes macro. Le hasard
d'un classifieur multi-classe est nettement plus difficile à battre que pour
le binaire.

## 5. Détection d'anomalies sur le test

{anomaly_table}

## 6. Recall par classe

### Binaire / anomalie

{binary_recall_table}

### Multi-classe

{multiclass_recall_table}

{support_table}

## 7. Calibration et seuil

- Seuil binaire S6 : **{calibrated_label['threshold']:.4f}**, choisi sur la
  moitié validation dédiée, avec budget FPR 10 %.
- {calibration_note}
- Le budget FPR est respecté en validation mais **dépassé sur le test** : le
  seuil n'est pas réajusté après observation du test.

{fpr_table}

## 8. Latence et explicabilité

Latence du pipeline S8 (médiane, test, sans SHAP) :

{latency_table}

Le SHAP local est calculé sur le XGBoost brut ; les probabilités affichées
sont calibrées. Les explications sont donc des contributions au score brut,
pas une décomposition exacte de la probabilité calibrée.

## 9. Limites

{limitation_lines}

## 10. Recommandations

{recommendation_lines}

## 11. Démonstration

```bash
.venv/bin/streamlit run ui/app.py
```

Puis cliquer sur **Analyser l'échantillon démo**.
La démo contient {dataset['demo']['n_rows']} flux non vus à l'entraînement
({dataset['demo']['per_class']} par classe), avec étiquettes pour montrer les
erreurs par classe. Voir le README pour la démonstration pas-à-pas.

---

Rapports sources : `reports/s3_*`, `s4_*`, `s5_*`, `s6_*`, `s8_*`.
Synthèse machine : `reports/s9_final_summary.json`.
"""


def run(latency_repeats: int = 3) -> dict:
    print("=== S9 | Synthèse finale ===")
    s8 = load_report("s8_tests_latency_fpr.json")
    test_frame = pd.read_parquet(TEST_PATH)
    engine = SentinelXDR(ARTIFACT_DIR)
    calibrated_latency = measure_calibrated_latency(
        engine,
        test_frame,
        repeats=max(1, int(latency_repeats)),
    )
    print(
        "Latence S6 mesurée | "
        f"binaire={calibrated_latency['binary_end_to_end_ms_per_1000_flows']:.2f} "
        "ms/1k | "
        f"multi={calibrated_latency['multiclass_end_to_end_ms_per_1000_flows']:.2f} "
        "ms/1k | "
        f"pipeline={calibrated_latency['deployed_end_to_end_ms_per_1000_flows']:.2f} "
        "ms/1k"
    )

    methods = [
        build_logreg(),
        *build_tree_methods(),
        build_mlp(),
        build_isolation_forest(),
        build_calibrated(calibrated_latency),
    ]

    summary = {
        "phase": "S9",
        "project": "Sentinel-XDR AI",
        "dataset": "UNSW-NB15",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "protocol": (
            "Split officiel UNSW-NB15 ; validation interne stratifiée ; "
            "prétraitement fit sur train ; seuils figés après validation ; "
            "test évalué une seule fois. S6 utilise une moitié de validation "
            "pour la calibration et le seuil, puis le test complet."
        ),
        "metric_definitions": {
            "macro_f1": "Moyenne non pondérée des F1 par classe.",
            "recall": (
                "Recall de la classe Attack pour le binaire/l'anomalie ; "
                "moyenne macro pour attack_cat."
            ),
            "fpr": (
                "Taux de faux positifs sur Normal pour le binaire/l'anomalie ; "
                "moyenne macro pour attack_cat."
            ),
            "pr_auc": (
                "Average precision de la classe Attack pour le binaire/"
                "l'anomalie ; moyenne macro one-vs-rest pour attack_cat."
            ),
            "latency": (
                "Millisecondes par 1 000 flux, bout-en-bout, CPU, sans SHAP."
            ),
        },
        "dataset": build_dataset_summary(),
        "methods": methods,
        "comparison_test": {
            "binary": comparison_rows(methods, "label"),
            "multiclass": comparison_rows(methods, "attack_cat"),
            "anomaly": comparison_rows(methods, "anomaly"),
        },
        "fpr_audit": s8["fpr"],
        "s8_pipeline_latency": s8["latency"],
        "tests": s8["tests"],
        "limitations": [
            "Décalage de distribution validation → test : le FPR binaire passe "
            "de 9,94 % à 25,31 %, au-delà du budget de 10 %.",
            "Le seuil S6 est figé ; aucun réajustement n'est effectué après "
            "observation du test.",
            "Le typage multi-classe reste fragile, surtout sur les classes "
            "rares (DoS, Worms) et les confusions Fuzzers/Exploits.",
            "Isolation Forest a un FPR élevé et ne type pas les attaques ; "
            "il est utilisé comme signal complémentaire.",
            "Le MLP est compétitif mais inférieur à XGBoost et plus coûteux "
            "à entraîner.",
            "Les latences sont mesurées sur CPU, hors acquisition réseau "
            "temps réel et hors SHAP.",
            "Les contributions SHAP portent sur le modèle brut, pas sur la "
            "probabilité calibrée.",
            "Le projet travaille sur des features tabulaires extraites ; "
            "l'ingestion pcap et le déploiement production restent hors scope.",
        ],
        "recommendations": [
            "Retenir XGBoost calibré pour la détection et le typage, avec "
            "Isolation Forest en signal d'anomalie complémentaire.",
            "Utiliser le seuil S6 pour la démo et surveiller le FPR réel "
            "avant tout passage en production.",
            "Rappeler que le budget FPR de 10 % est une cible de validation : "
            "sur le test il n'est pas tenu.",
            "Améliorer les classes rares par augmentation de données, "
            "pondération ou seuils par classe.",
            "Prévoir une recalibration périodique et un suivi de dérive "
            "de distribution.",
            "Conserver les explications SHAP pour la revue analyste, avec "
            "validation humaine des alertes.",
        ],
        "sources": {
            "audit": "reports/audit_report.json",
            "s3": "reports/baseline_logreg_*.json",
            "s4": "reports/s4_supervised.json, reports/s4_isolation_forest.json",
            "s5": "reports/s5_mlp.json",
            "s6": "reports/s6_calibration_explain.json",
            "s8": "reports/s8_tests_latency_fpr.json",
            "demo": "data/demo_unseen_sample_manifest.json",
        },
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_DIR / "s9_final_summary.json"
    md_path = REPORT_DIR / "s9_final_summary.md"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path.write_text(
        build_markdown(summary),
        encoding="utf-8",
    )
    print(f"Rapports : {json_path}")
    print(f"          {md_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="S9 : synthèse comparative finale"
    )
    parser.add_argument(
        "--latency-repeats",
        type=int,
        default=3,
        help="Nombre de passes pour la latence S6",
    )
    args = parser.parse_args()
    run(latency_repeats=max(1, args.latency_repeats))


if __name__ == "__main__":
    main()
