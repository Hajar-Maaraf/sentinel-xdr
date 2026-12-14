"""Baseline supervisée LogisticRegression pour Sentinel-XDR AI (S3)."""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    multilabel_confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

from src.preprocess import (
    PROCESSED_DIR,
    PROJECT_ROOT,
    TARGET_BINARY,
    TARGET_MULTI,
    TARGETS,
    load_processed,
    prepare_data,
    split_xy,
)

REPORT_DIR = PROJECT_ROOT / "reports"
BINARY_NAMES = {0: "Normal", 1: "Attack"}
MAX_ITER_STEPS = (1000, 3000)
WARMUP_ROWS = 100


def fit_logistic_regression(
    X_train,
    y_train,
    random_state: int = 42,
) -> tuple[LogisticRegression, dict]:
    """Entraîne une régression logistique équilibrée avec fallback max_iter."""
    training_start = time.perf_counter()
    attempts = 0
    convergence_warnings: list[str] = []
    model = None
    n_iter = 0
    max_iter_used = MAX_ITER_STEPS[0]

    for max_iter in MAX_ITER_STEPS:
        attempts += 1
        max_iter_used = max_iter
        candidate = LogisticRegression(
            class_weight="balanced",
            solver="lbfgs",
            max_iter=max_iter,
            random_state=random_state,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            candidate.fit(X_train, y_train)
        convergence_warnings = [
            str(item.message)
            for item in caught
            if issubclass(item.category, ConvergenceWarning)
        ]
        model = candidate
        n_iter = int(np.max(candidate.n_iter_))
        if not convergence_warnings and n_iter < max_iter:
            break

    fit_seconds = time.perf_counter() - training_start
    training = {
        "fit_seconds": float(fit_seconds),
        "fit_attempts": attempts,
        "max_iter_used": int(max_iter_used),
        "n_iter": int(n_iter),
        "converged": bool(not convergence_warnings and n_iter < max_iter_used),
        "convergence_warnings": convergence_warnings,
        "n_train": int(X_train.shape[0]),
        "n_features": int(X_train.shape[1]),
    }
    return model, training


def _display_names(classes, target: str) -> list[str]:
    if target == TARGET_BINARY:
        return [BINARY_NAMES.get(int(label), str(label)) for label in classes]
    return [str(label) for label in classes]


def _latency_stats(n_rows: int, elapsed_seconds: float) -> dict:
    return {
        "n_rows": int(n_rows),
        "total_seconds": float(elapsed_seconds),
        "ms_per_1000_flows": float(elapsed_seconds * 1_000_000 / n_rows),
        "flows_per_second": float(n_rows / elapsed_seconds) if elapsed_seconds > 0 else None,
    }


def _time_predict_proba(predict_proba, X) -> tuple[np.ndarray, float]:
    if X.shape[0] > WARMUP_ROWS:
        predict_proba(X[:WARMUP_ROWS])
    start = time.perf_counter()
    probabilities = predict_proba(X)
    elapsed = time.perf_counter() - start
    return probabilities, elapsed


def _top_confusions(
    y_true,
    y_pred,
    classes,
    display_names: list[str],
    top_k: int = 5,
) -> list[dict]:
    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    entries = []
    for true_index, true_name in enumerate(display_names):
        for pred_index, pred_name in enumerate(display_names):
            count = int(matrix[true_index, pred_index])
            if true_index != pred_index and count > 0:
                entries.append(
                    {"true": true_name, "predicted": pred_name, "count": count}
                )
    entries.sort(key=lambda item: item["count"], reverse=True)
    return entries[:top_k]


def compute_metrics(y_true, y_pred, probabilities, classes, target: str) -> dict:
    """Calcule Macro-F1, rappel/FPR par classe et PR-AUC one-vs-rest."""
    y_true = np.asarray(y_true)
    if target == TARGET_MULTI:
        y_true = y_true.astype(str)
    y_pred = np.asarray(y_pred)
    classes = np.asarray(classes)
    display_names = _display_names(classes, target)

    macro_f1 = float(
        f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
    )
    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average=None, zero_division=0
    )
    confusion_per_class = multilabel_confusion_matrix(
        y_true, y_pred, labels=classes
    )

    per_class = {}
    average_precisions = []
    for index, label in enumerate(classes):
        tn, fp, fn, tp = [int(value) for value in confusion_per_class[index].ravel()]
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        positives = int((y_true == label).sum())
        if positives > 0:
            pr_auc = float(
                average_precision_score(
                    (y_true == label).astype(int), probabilities[:, index]
                )
            )
            average_precisions.append(pr_auc)
        else:
            pr_auc = None
        per_class[display_names[index]] = {
            "support": int(support[index]),
            "prevalence": float(positives / len(y_true)),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "fpr": fpr,
            "pr_auc_ovr": pr_auc,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }

    metrics = {
        "n_samples": int(len(y_true)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "macro_recall": float(np.mean(recall)),
        "macro_fpr": float(np.mean([values["fpr"] for values in per_class.values()])),
        "macro_pr_auc": float(np.mean(average_precisions))
        if average_precisions
        else None,
        "pr_auc_definition": "average_precision one-vs-rest, moyenne macro",
        "per_class": per_class,
        "confusion_matrix": {
            "labels": display_names,
            "matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        },
        "top_confusions": _top_confusions(
            y_true, y_pred, classes, display_names
        ),
    }

    if target == TARGET_BINARY:
        attack = per_class["Attack"]
        metrics["pr_auc_attack"] = attack["pr_auc_ovr"]
        metrics["baseline_pr_auc_attack"] = attack["prevalence"]
        metrics["fpr_attack"] = attack["fpr"]

    return metrics


def evaluate_split(model, X_processed, y_true, target: str) -> tuple[dict, dict]:
    """Évalue un split et mesure la latence du modèle sur features prêtes."""
    probabilities, elapsed = _time_predict_proba(model.predict_proba, X_processed)
    labels = model.classes_[np.argmax(probabilities, axis=1)]
    metrics = compute_metrics(
        y_true, labels, probabilities, model.classes_, target
    )
    return metrics, _latency_stats(X_processed.shape[0], elapsed)


def measure_end_to_end(preprocessor, model, X_raw) -> dict:
    """Mesure la latence prétraitement + scoring sur des flux bruts."""
    pipeline = Pipeline(
        steps=[("preprocessor", preprocessor), ("classifier", model)]
    )
    _, elapsed = _time_predict_proba(pipeline.predict_proba, X_raw)
    return _latency_stats(X_raw.shape[0], elapsed)


def run_target(
    target: str,
    processed_dir: Path = PROCESSED_DIR,
    report_dir: Path = REPORT_DIR,
    random_state: int = 42,
) -> dict:
    """Entraîne, évalue et sauvegarde la baseline pour une cible."""
    prepared = prepare_data(target=target, processed_dir=processed_dir)
    model, training = fit_logistic_regression(
        prepared["X_train"], prepared["y_train"], random_state=random_state
    )

    data = load_processed(processed_dir)
    X_val_raw, _ = split_xy(data["val"], target)
    X_test_raw, _ = split_xy(data["test"], target)
    X_val_raw = X_val_raw.replace([np.inf, -np.inf], np.nan)
    X_test_raw = X_test_raw.replace([np.inf, -np.inf], np.nan)

    val_metrics, val_model_latency = evaluate_split(
        model, prepared["X_val"], prepared["y_val"], target
    )
    test_metrics, test_model_latency = evaluate_split(
        model, prepared["X_test"], prepared["y_test"], target
    )

    inference = {
        "val": {
            "model_only": val_model_latency,
            "end_to_end": measure_end_to_end(
                prepared["preprocessor"], model, X_val_raw
            ),
        },
        "test": {
            "model_only": test_model_latency,
            "end_to_end": measure_end_to_end(
                prepared["preprocessor"], model, X_test_raw
            ),
        },
    }

    report = {
        "dataset": "UNSW-NB15",
        "model": "LogisticRegression",
        "target": target,
        "hyperparameters": {
            "class_weight": "balanced",
            "solver": "lbfgs",
            "max_iter_steps": list(MAX_ITER_STEPS),
            "random_state": random_state,
            "decision_rule": "argmax des probabilités (seuil 0.5 en binaire)",
        },
        "protocol": (
            "Prétraitement et modèle fit uniquement sur train; "
            "val pour contrôle; test évalué une seule fois sans réglage."
        ),
        "training": training,
        "evaluation": {"val": val_metrics, "test": test_metrics},
        "inference": inference,
    }

    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"baseline_logreg_{target}.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    _print_target_summary(report, report_path)
    return report


def _print_target_summary(report: dict, report_path: Path) -> None:
    target = report["target"]
    training = report["training"]
    print(f"\n=== Baseline LogisticRegression | cible : {target} ===")
    print(
        f"Convergence : {'oui' if training['converged'] else 'non'} | "
        f"n_iter={training['n_iter']} | "
        f"max_iter={training['max_iter_used']} | "
        f"fit={training['fit_seconds']:.2f}s"
    )
    print(
        f"Train : {training['n_train']:,} flux | "
        f"{training['n_features']} features"
    )

    for split in ("val", "test"):
        metrics = report["evaluation"][split]
        timings = report["inference"][split]
        if target == TARGET_BINARY:
            attack = metrics["per_class"]["Attack"]
            print(
                f"{split.upper():4s} | Macro-F1={metrics['macro_f1']:.4f} | "
                f"Recall attaque={attack['recall']:.4f} | "
                f"FPR attaque={metrics['fpr_attack']:.4f} | "
                f"PR-AUC attaque={metrics['pr_auc_attack']:.4f}"
            )
        else:
            print(
                f"{split.upper():4s} | Macro-F1={metrics['macro_f1']:.4f} | "
                f"Recall macro={metrics['macro_recall']:.4f} | "
                f"FPR macro={metrics['macro_fpr']:.4f} | "
                f"PR-AUC macro={metrics['macro_pr_auc']:.4f}"
            )
        print(
            f"     latence modèle={timings['model_only']['ms_per_1000_flows']:.2f} ms/1000 flux | "
            f"bout-en-bout={timings['end_to_end']['ms_per_1000_flows']:.2f} ms/1000 flux"
        )

    print("Rappel par classe (test) :")
    for name, values in report["evaluation"]["test"]["per_class"].items():
        print(
            f"  {name:<15} recall={values['recall']:.3f} "
            f"fpr={values['fpr']:.3f} support={values['support']}"
        )

    confusions = report["evaluation"]["test"]["top_confusions"]
    if confusions:
        print("Principales confusions (test) :")
        for item in confusions[:3]:
            print(
                f"  {item['true']} -> {item['predicted']} : {item['count']}"
            )

    print(f"Rapport : {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baseline LogisticRegression UNSW-NB15"
    )
    parser.add_argument(
        "--target",
        choices=(*TARGETS, "both"),
        default="both",
        help="label, attack_cat, ou both",
    )
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    targets = TARGETS if args.target == "both" else (args.target,)
    for target in targets:
        run_target(
            target=target,
            processed_dir=args.processed_dir,
            report_dir=args.report_dir,
            random_state=args.random_state,
        )


if __name__ == "__main__":
    main()
