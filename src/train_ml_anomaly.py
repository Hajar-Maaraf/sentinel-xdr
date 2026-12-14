"""S4 : RandomForest, XGBoost et IsolationForest sur UNSW-NB15."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import LabelEncoder

try:
    from xgboost import XGBClassifier
except ImportError as error:
    raise SystemExit(
        "xgboost absent. Installez-le avec : .venv/bin/pip install xgboost"
    ) from error

from src.preprocess import (
    PROCESSED_DIR,
    PROJECT_ROOT,
    TARGET_BINARY,
    TARGET_MULTI,
    TARGETS,
    compute_class_weights,
    load_processed,
    prepare_data,
    split_xy,
)
from src.train_baseline import evaluate_split

REPORT_DIR = PROJECT_ROOT / "reports"
WARMUP_ROWS = 100
LABELS_BINARY = ["Normal", "Attack"]

RF_CANDIDATES = [
    {
        "n_estimators": 150,
        "max_depth": 16,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
    },
    {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
    },
]

XGB_CANDIDATES = [
    {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.1,
    },
    {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.1,
    },
]


class EncodedProbaClassifier:
    """Expose les classes originales pour un XGBoost entraîné sur labels encodés."""

    def __init__(self, estimator, classes_):
        self.estimator = estimator
        self.classes_ = classes_

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)


def _fit_random_forest(
    config: dict,
    X_train,
    y_train,
    random_state: int,
) -> tuple[RandomForestClassifier, float, dict]:
    model = RandomForestClassifier(
        **config,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    imbalance = {"class_weight": "balanced_subsample"}
    return model, fit_seconds, imbalance


def _fit_xgboost(
    config: dict,
    X_train,
    y_train,
    target: str,
    random_state: int,
) -> tuple[object, float, dict]:
    common = {
        **config,
        "tree_method": "hist",
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "n_jobs": -1,
        "random_state": random_state,
        "verbosity": 0,
    }

    if target == TARGET_BINARY:
        negatives = int((y_train == 0).sum())
        positives = int((y_train == 1).sum())
        scale_pos_weight = float(negatives / max(positives, 1))
        model = XGBClassifier(
            **common,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
        )
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        return model, fit_seconds, {"scale_pos_weight": scale_pos_weight}

    y_as_string = y_train.astype(str)
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y_as_string)
    class_weights = compute_class_weights(y_as_string)
    sample_weight = y_as_string.map(class_weights).to_numpy()

    model = XGBClassifier(
        **common,
        objective="multi:softprob",
        eval_metric="mlogloss",
    )
    start = time.perf_counter()
    model.fit(X_train, y_encoded, sample_weight=sample_weight)
    fit_seconds = time.perf_counter() - start

    wrapped = EncodedProbaClassifier(model, encoder.classes_)
    imbalance = {"sample_weight": "balanced par classe sur train"}
    return wrapped, fit_seconds, imbalance


def _latency_stats(n_rows: int, elapsed_seconds: float) -> dict:
    return {
        "n_rows": int(n_rows),
        "total_seconds": float(elapsed_seconds),
        "ms_per_1000_flows": float(elapsed_seconds * 1_000_000 / n_rows),
        "flows_per_second": float(n_rows / elapsed_seconds) if elapsed_seconds > 0 else None,
    }


def _time_scorer(scorer, X) -> tuple[np.ndarray, float]:
    if X.shape[0] > WARMUP_ROWS:
        scorer(X[:WARMUP_ROWS])
    start = time.perf_counter()
    scores = scorer(X)
    elapsed = time.perf_counter() - start
    return scores, elapsed


def _measure_end_to_end_scorer(preprocessor, scorer, X_raw) -> dict:
    def scorer_with_preprocessing(X):
        return scorer(preprocessor.transform(X))

    _, elapsed = _time_scorer(scorer_with_preprocessing, X_raw)
    return _latency_stats(X_raw.shape[0], elapsed)


def _run_supervised_model(
    name: str,
    candidates: list[dict],
    fit_function,
    prepared: dict,
    X_val_raw,
    X_test_raw,
    target: str,
) -> dict:
    best = None
    candidate_results = []

    for index, config in enumerate(candidates, start=1):
        model, fit_seconds, imbalance = fit_function(config)
        val_metrics, val_model_latency = evaluate_split(
            model, prepared["X_val"], prepared["y_val"], target
        )
        result = {
            "config": config,
            "val_macro_f1": val_metrics["macro_f1"],
            "val_macro_fpr": val_metrics["macro_fpr"],
            "val_macro_pr_auc": val_metrics["macro_pr_auc"],
            "fit_seconds": fit_seconds,
        }
        candidate_results.append(result)
        print(
            f"  [{target}] {name} candidat {index}: "
            f"val Macro-F1={val_metrics['macro_f1']:.4f} | "
            f"fit={fit_seconds:.2f}s"
        )
        if best is None or result["val_macro_f1"] > best["result"]["val_macro_f1"]:
            best = {
                "model": model,
                "result": result,
                "val_metrics": val_metrics,
                "val_model_latency": val_model_latency,
                "imbalance": imbalance,
            }

    selected = best["model"]
    test_metrics, test_model_latency = evaluate_split(
        selected, prepared["X_test"], prepared["y_test"], target
    )

    return {
        "model": name,
        "target": target,
        "protocol": (
            "Candidats entraînés sur train et comparés sur val (Macro-F1); "
            "modèle sélectionné évalué une seule fois sur test."
        ),
        "decision_rule": "argmax des probabilités (seuil 0.5 en binaire)",
        "selection_metric": "macro_f1_val",
        "candidates": candidate_results,
        "selected_config": best["result"]["config"],
        "class_imbalance": best["imbalance"],
        "training": {
            "fit_seconds": best["result"]["fit_seconds"],
            "n_train": int(prepared["X_train"].shape[0]),
            "n_features": int(prepared["X_train"].shape[1]),
        },
        "evaluation": {
            "val": best["val_metrics"],
            "test": test_metrics,
        },
        "inference": {
            "val": {
                "model_only": best["val_model_latency"],
                "end_to_end": _measure_end_to_end_scorer(
                    prepared["preprocessor"], selected.predict_proba, X_val_raw
                ),
            },
            "test": {
                "model_only": test_model_latency,
                "end_to_end": _measure_end_to_end_scorer(
                    prepared["preprocessor"], selected.predict_proba, X_test_raw
                ),
            },
        },
    }


def run_supervised(
    processed_dir: Path = PROCESSED_DIR,
    random_state: int = 42,
) -> dict:
    data = load_processed(processed_dir)
    results = {}

    for target in TARGETS:
        print(f"\n=== Supervisé | cible : {target} ===")
        prepared = prepare_data(target=target, processed_dir=processed_dir)
        X_val_raw, _ = split_xy(data["val"], target)
        X_test_raw, _ = split_xy(data["test"], target)
        X_val_raw = X_val_raw.replace([np.inf, -np.inf], np.nan)
        X_test_raw = X_test_raw.replace([np.inf, -np.inf], np.nan)

        rf_fit = lambda config: _fit_random_forest(
            config, prepared["X_train"], prepared["y_train"], random_state
        )
        xgb_fit = lambda config: _fit_xgboost(
            config, prepared["X_train"], prepared["y_train"], target, random_state
        )

        rf_report = _run_supervised_model(
            "RandomForest",
            RF_CANDIDATES,
            rf_fit,
            prepared,
            X_val_raw,
            X_test_raw,
            target,
        )
        xgb_report = _run_supervised_model(
            "XGBoost",
            XGB_CANDIDATES,
            xgb_fit,
            prepared,
            X_val_raw,
            X_test_raw,
            target,
        )
        results[target] = {
            "RandomForest": rf_report,
            "XGBoost": xgb_report,
        }

    return results


def _select_anomaly_threshold(y_val, scores_val, n_quantiles: int = 300) -> dict:
    quantiles = np.linspace(0.01, 0.999, n_quantiles)
    candidates = np.unique(np.quantile(scores_val, quantiles))
    candidates = np.concatenate(
        (
            [float(scores_val.max()) + 1e-12],
            candidates,
            [float(scores_val.min()) - 1e-12],
        )
    )

    best = None
    for threshold in candidates:
        predictions = (scores_val >= threshold).astype(int)
        macro_f1 = float(f1_score(y_val, predictions, average="macro", zero_division=0))
        tn, fp, fn, tp = confusion_matrix(y_val, predictions, labels=[0, 1]).ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        recall_attack = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        candidate = {
            "threshold": float(threshold),
            "macro_f1": macro_f1,
            "fpr_attack": fpr,
            "recall_attack": recall_attack,
            "predicted_anomaly_rate": float(predictions.mean()),
        }
        if best is None or (macro_f1, -fpr) > (best["macro_f1"], -best["fpr_attack"]):
            best = candidate

    best["n_thresholds_evaluated"] = int(len(candidates))
    return best


def _anomaly_metrics(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    predictions = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, predictions, labels=[0, 1], average=None, zero_division=0
    )
    pr_auc = float(average_precision_score(y_true, scores))
    prevalence = float(np.mean(y_true))

    per_class = {}
    for index, name in enumerate(LABELS_BINARY):
        class_fpr = (
            float(fp / (fp + tn)) if index == 1 and (fp + tn) > 0 else None
        )
        per_class[name] = {
            "support": int(support[index]),
            "prevalence": float((y_true == index).mean()),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "fpr": class_fpr,
        }

    return {
        "n_samples": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "macro_recall": float(np.mean(recall)),
        "recall_attack": float(recall[1]),
        "fpr_attack": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        "pr_auc_attack": pr_auc,
        "baseline_pr_auc_attack": prevalence,
        "pr_auc_definition": "average_precision sur les scores d'anomalie (-decision_function)",
        "predicted_anomaly_rate": float(predictions.mean()),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": LABELS_BINARY,
            "matrix": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
        },
        "top_confusions": [
            {
                "true": "Normal",
                "predicted": "Attack",
                "count": int(fp),
            },
            {
                "true": "Attack",
                "predicted": "Normal",
                "count": int(fn),
            },
        ],
    }


def _detection_by_attack_cat(attack_cat, predictions) -> dict:
    attack_cat = np.asarray(attack_cat).astype(str)
    predictions = np.asarray(predictions)
    result = {}
    for category in sorted(set(attack_cat)):
        if category == "Normal":
            continue
        mask = attack_cat == category
        support = int(mask.sum())
        detected = int((predictions[mask] == 1).sum())
        result[category] = {
            "support": support,
            "detected": detected,
            "rate": float(detected / support) if support > 0 else None,
        }
    return result


def run_isolation_forest(
    processed_dir: Path = PROCESSED_DIR,
    random_state: int = 42,
) -> dict:
    data = load_processed(processed_dir)
    prepared = prepare_data(target=TARGET_BINARY, processed_dir=processed_dir)
    y_train = prepared["y_train"].to_numpy()
    X_train_normal = prepared["X_train"][y_train == 0]

    model = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination="auto",
        max_features=1.0,
        bootstrap=False,
        n_jobs=-1,
        random_state=random_state,
    )
    start = time.perf_counter()
    model.fit(X_train_normal)
    fit_seconds = time.perf_counter() - start

    val_scores, val_model_latency = _time_scorer(
        lambda X: -model.decision_function(X), prepared["X_val"]
    )
    test_scores, test_model_latency = _time_scorer(
        lambda X: -model.decision_function(X), prepared["X_test"]
    )

    y_val = prepared["y_val"].to_numpy()
    y_test = prepared["y_test"].to_numpy()
    threshold_selection = _select_anomaly_threshold(y_val, val_scores)
    threshold = threshold_selection["threshold"]

    val_metrics = _anomaly_metrics(y_val, val_scores, threshold)
    test_metrics = _anomaly_metrics(y_test, test_scores, threshold)

    val_predictions = (val_scores >= threshold).astype(int)
    test_predictions = (test_scores >= threshold).astype(int)
    attack_cat_val = data["val"]["attack_cat"].astype(str).to_numpy()
    attack_cat_test = data["test"]["attack_cat"].astype(str).to_numpy()

    X_val_raw, _ = split_xy(data["val"], TARGET_BINARY)
    X_test_raw, _ = split_xy(data["test"], TARGET_BINARY)
    X_val_raw = X_val_raw.replace([np.inf, -np.inf], np.nan)
    X_test_raw = X_test_raw.replace([np.inf, -np.inf], np.nan)

    val_end_to_end = _measure_end_to_end_scorer(
        prepared["preprocessor"], lambda X: -model.decision_function(X), X_val_raw
    )
    test_end_to_end = _measure_end_to_end_scorer(
        prepared["preprocessor"], lambda X: -model.decision_function(X), X_test_raw
    )
    return {
        "model": "IsolationForest",
        "task": "anomaly_detection_vs_label",
        "protocol": (
            "Entraînement uniquement sur les flux Normal du train; "
            "seuil choisi sur val par Macro-F1; test évalué une seule fois."
        ),
        "hyperparameters": {
            "n_estimators": 200,
            "max_samples": "auto",
            "contamination": "auto",
            "max_features": 1.0,
            "bootstrap": False,
            "random_state": random_state,
        },
        "training": {
            "n_train_normal": int(X_train_normal.shape[0]),
            "n_features": int(X_train_normal.shape[1]),
            "fit_seconds": float(fit_seconds),
        },
        "threshold_selection": threshold_selection,
        "evaluation": {
            "val": val_metrics,
            "test": test_metrics,
        },
        "detection_by_attack_cat": {
            "val": _detection_by_attack_cat(attack_cat_val, val_predictions),
            "test": _detection_by_attack_cat(attack_cat_test, test_predictions),
        },
        "inference": {
            "val": {
                "model_only": _latency_stats(prepared["X_val"].shape[0], val_model_latency),
                "end_to_end": val_end_to_end,
            },
            "test": {
                "model_only": _latency_stats(prepared["X_test"].shape[0], test_model_latency),
                "end_to_end": test_end_to_end,
            },
        },
        "notes": (
            "IsolationForest ne prédit pas attack_cat : il produit un score "
            "d'anomalie binaire. Les taux par type d'attaque sont des taux de "
            "détection, pas une classification multi-classe."
        ),
    }


def _comparison_row(target, task, model, source, split, metrics, inference) -> dict:
    if target == TARGET_BINARY or task == "anomaly_detection":
        recall = metrics["recall_attack"] if "recall_attack" in metrics else metrics["per_class"]["Attack"]["recall"]
        fpr = metrics["fpr_attack"] if "fpr_attack" in metrics else metrics["per_class"]["Attack"]["fpr"]
        pr_auc = metrics["pr_auc_attack"] if "pr_auc_attack" in metrics else metrics["per_class"]["Attack"]["pr_auc_ovr"]
        recall_metric = "attack"
    else:
        recall = metrics["macro_recall"]
        fpr = metrics["macro_fpr"]
        pr_auc = metrics["macro_pr_auc"]
        recall_metric = "macro"

    return {
        "target": target,
        "task": task,
        "model": model,
        "source": source,
        "split": split,
        "macro_f1": metrics["macro_f1"],
        "recall": recall,
        "recall_metric": recall_metric,
        "fpr": fpr,
        "pr_auc": pr_auc,
        "model_only_ms_per_1000": inference["model_only"]["ms_per_1000_flows"],
        "end_to_end_ms_per_1000": inference["end_to_end"]["ms_per_1000_flows"],
    }


def build_comparison(
    supervised: dict,
    anomaly: dict,
    report_dir: Path = REPORT_DIR,
) -> dict:
    report_dir = Path(report_dir)
    rows = []

    for target in TARGETS:
        baseline_path = report_dir / f"baseline_logreg_{target}.json"
        if not baseline_path.exists():
            continue
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        for split in ("val", "test"):
            rows.append(
                _comparison_row(
                    target,
                    "classification",
                    "LogisticRegression",
                    "S3",
                    split,
                    baseline["evaluation"][split],
                    baseline["inference"][split],
                )
            )

    for target, models in supervised.items():
        for model_name, result in models.items():
            for split in ("val", "test"):
                rows.append(
                    _comparison_row(
                        target,
                        "classification",
                        model_name,
                        "S4",
                        split,
                        result["evaluation"][split],
                        result["inference"][split],
                    )
                )

    for split in ("val", "test"):
        row = _comparison_row(
            TARGET_BINARY,
            "anomaly_detection",
            "IsolationForest",
            "S4",
            split,
            anomaly["evaluation"][split],
            anomaly["inference"][split],
        )
        row["target"] = "label (anomaly)"
        rows.append(row)

    comparison = {
        "protocol": (
            "S3/S4 : sélection sur val uniquement; test évalué une seule fois. "
            "IsolationForest est un détecteur binaire entraîné sur Normal seulement."
        ),
        "rows": rows,
        "notes": [
            "Pour label, recall/FPR/PR-AUC se réfèrent à la classe Attack.",
            "Pour attack_cat, recall/FPR/PR-AUC sont des moyennes macro; "
            "PR-AUC est one-vs-rest.",
            "IsolationForest ne classe pas les types d'attaque.",
        ],
    }

    summary_path = report_dir / "s4_comparison.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(comparison, handle, indent=2, ensure_ascii=False)

    pd.DataFrame(rows).to_csv(report_dir / "s4_comparison.csv", index=False)
    return comparison


def _print_comparison(comparison: dict) -> None:
    print("\n=== Comparaison des modèles (test) ===")
    print(
        f"{'target':<12} {'model':<20} {'Macro-F1':>9} "
        f"{'Recall':>7} {'FPR':>7} {'PR-AUC':>7} {'E2E ms/1k':>10}"
    )
    for row in comparison["rows"]:
        if row["split"] != "test":
            continue
        print(
            f"{row['target']:<12} {row['model']:<20} {row['macro_f1']:>9.4f} "
            f"{row['recall']:>7.4f} {row['fpr']:>7.4f} {row['pr_auc']:>7.4f} "
            f"{row['end_to_end_ms_per_1000']:>10.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="S4 : RF, XGBoost et IsolationForest UNSW-NB15"
    )
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    supervised = run_supervised(args.processed_dir, args.random_state)
    supervised_path = report_dir / "s4_supervised.json"
    with supervised_path.open("w", encoding="utf-8") as handle:
        json.dump(supervised, handle, indent=2, ensure_ascii=False)

    print("\n=== Détection d'anomalies ===")
    anomaly = run_isolation_forest(args.processed_dir, args.random_state)
    anomaly_path = report_dir / "s4_isolation_forest.json"
    with anomaly_path.open("w", encoding="utf-8") as handle:
        json.dump(anomaly, handle, indent=2, ensure_ascii=False)

    comparison = build_comparison(supervised, anomaly, report_dir)
    _print_comparison(comparison)

    print(f"\nRapports : {supervised_path}")
    print(f"           {anomaly_path}")
    print(f"           {report_dir / 's4_comparison.json'}")
    print(f"           {report_dir / 's4_comparison.csv'}")


if __name__ == "__main__":
    main()
