"""S6 : calibration, seuil FPR, SHAP et analyse d'erreurs (UNSW-NB15)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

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
from src.train_baseline import compute_metrics
from src.train_ml_anomaly import _fit_xgboost

REPORT_DIR = PROJECT_ROOT / "reports"
RANDOM_STATE = 42
FPR_BUDGET = 0.10
CALIBRATION_FRACTION = 0.5
SHAP_SAMPLE_BINARY = 1000
SHAP_SAMPLE_MULTI = 600
SHAP_TOP_FEATURES = 20
BINARY_CLASSES = np.array([0, 1])
RAW_FEATURE_COLUMNS = [
    "dur",
    "proto",
    "service",
    "state",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
]


def _to_dense(matrix) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.ascontiguousarray(matrix, dtype=np.float32)


def _python_scalar(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def _save_figure(fig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _reliability_table(y_true, probabilities, n_bins: int = 10) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    edges = np.unique(
        np.quantile(probabilities, np.linspace(0.0, 1.0, n_bins + 1))
    )
    if len(edges) < 2:
        edges = np.array([0.0, 1.0])
    bin_ids = np.digitize(probabilities, edges[1:-1], right=True)
    bin_ids = np.clip(bin_ids, 0, len(edges) - 2)

    bins = []
    ece = 0.0
    for bin_id in range(len(edges) - 1):
        mask = bin_ids == bin_id
        count = int(mask.sum())
        if count == 0:
            continue
        mean_predicted = float(probabilities[mask].mean())
        observed = float(y_true[mask].mean())
        ece += (count / len(y_true)) * abs(observed - mean_predicted)
        bins.append(
            {
                "bin": bin_id,
                "count": count,
                "mean_predicted": mean_predicted,
                "observed": observed,
                "lower_edge": float(edges[bin_id]),
                "upper_edge": float(edges[bin_id + 1]),
            }
        )

    return {"ece": float(ece), "bins": bins}


def _binary_calibration_metrics(y_true, probabilities_attack) -> dict:
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities_attack, dtype=float)
    reliability = _reliability_table(y_true, probabilities)
    return {
        "n_samples": int(len(y_true)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, probabilities)),
        "ece": reliability["ece"],
        "mean_predicted_attack": float(probabilities.mean()),
        "observed_attack_rate": float(y_true.mean()),
        "reliability_bins": reliability["bins"],
    }


def _multiclass_calibration_metrics(y_true_encoded, probabilities) -> dict:
    y_true = np.asarray(y_true_encoded).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = probabilities / np.clip(
        probabilities.sum(axis=1, keepdims=True), 1e-12, None
    )
    n_classes = probabilities.shape[1]
    one_hot = np.eye(n_classes, dtype=float)[y_true]
    confidence = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == y_true).astype(float)
    reliability = _reliability_table(correct, confidence)
    brier = float(np.mean(np.sum((one_hot - probabilities) ** 2, axis=1)))
    return {
        "n_samples": int(len(y_true)),
        "log_loss": float(
            log_loss(y_true, probabilities, labels=np.arange(n_classes))
        ),
        "brier": brier,
        "ece": reliability["ece"],
        "mean_confidence": float(confidence.mean()),
        "accuracy": float(correct.mean()),
        "reliability_bins": reliability["bins"],
    }


def _select_threshold(y_val, probabilities_attack, fpr_budget: float) -> tuple[dict, list[dict]]:
    y_val = np.asarray(y_val).astype(int)
    probabilities = np.asarray(probabilities_attack, dtype=float)
    candidates = np.unique(
        np.concatenate(
            (
                [0.0, 1.0],
                np.quantile(probabilities, np.linspace(0.001, 0.999, 500)),
            )
        )
    )

    rows = []
    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        rows.append(
            {
                "threshold": float(threshold),
                "recall_attack": recall,
                "fpr_attack": fpr,
                "macro_f1": float(
                    f1_score(y_val, predictions, average="macro", zero_division=0)
                ),
                "predicted_attack_rate": float(predictions.mean()),
                "within_budget": bool(fpr <= fpr_budget),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )

    eligible = [row for row in rows if row["within_budget"]]
    if eligible:
        best = max(
            eligible,
            key=lambda row: (
                row["recall_attack"],
                row["macro_f1"],
                -row["fpr_attack"],
            ),
        )
        fallback = False
    else:
        best = min(
            rows, key=lambda row: (row["fpr_attack"], -row["recall_attack"])
        )
        fallback = True

    selection = dict(best)
    selection["fpr_budget"] = float(fpr_budget)
    selection["selection_fallback"] = bool(fallback)
    selection["objective"] = (
        "maximiser le rappel attaque sous FPR <= budget, "
        "puis Macro-F1, puis FPR minimal"
    )
    return selection, rows


def _plot_threshold_scan(rows, selected, path: Path) -> None:
    thresholds = [row["threshold"] for row in rows]
    recalls = [row["recall_attack"] for row in rows]
    fprs = [row["fpr_attack"] for row in rows]
    budget = float(selected["fpr_budget"])

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(thresholds, recalls, label="Rappel attaque", color="tab:blue")
    axis.plot(thresholds, fprs, label="FPR attaque", color="tab:orange")
    axis.axhline(
        budget,
        color="tab:red",
        linestyle="--",
        label=f"Budget FPR = {budget:.0%}",
    )
    axis.axvline(
        selected["threshold"],
        color="black",
        linestyle=":",
        label=f"Seuil retenu = {selected['threshold']:.3f}",
    )
    axis.set_xlabel("Seuil de probabilité d'attaque")
    axis.set_ylabel("Taux")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.02)
    axis.grid(alpha=0.3)
    axis.legend(loc="best")
    axis.set_title("Choix du seuil sur validation — XGBoost label")
    fig.tight_layout()
    _save_figure(fig, path)


def _plot_reliability(raw_metrics, calibrated_metrics, path: Path, title: str) -> None:
    raw_bins = raw_metrics["reliability_bins"]
    calibrated_bins = calibrated_metrics["reliability_bins"]

    fig, axis = plt.subplots(figsize=(6, 5))
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Parfait")
    axis.plot(
        [row["mean_predicted"] for row in raw_bins],
        [row["observed"] for row in raw_bins],
        marker="o",
        label="Non calibré",
    )
    axis.plot(
        [row["mean_predicted"] for row in calibrated_bins],
        [row["observed"] for row in calibrated_bins],
        marker="s",
        label="Calibré (sigmoid)",
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("Probabilité / confiance moyenne")
    axis.set_ylabel("Fréquence observée / précision")
    axis.grid(alpha=0.3)
    axis.legend(loc="best")
    axis.set_title(title)
    fig.tight_layout()
    _save_figure(fig, path)


def _plot_global_bar(importance: pd.DataFrame, path: Path, title: str) -> None:
    top = importance.head(SHAP_TOP_FEATURES).iloc[::-1]
    fig, axis = plt.subplots(figsize=(9, 7))
    axis.barh(top["feature"], top["mean_abs_shap"], color="tab:blue")
    axis.set_xlabel("|SHAP| moyen")
    axis.set_title(title)
    axis.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, path)


def _plot_heatmap(
    matrix: pd.DataFrame,
    path: Path,
    title: str,
) -> None:
    fig, axis = plt.subplots(figsize=(10, 7))
    image = axis.imshow(
        matrix.values, aspect="auto", cmap="viridis", interpolation="nearest"
    )
    axis.set_xticks(np.arange(matrix.shape[1]))
    axis.set_xticklabels(matrix.columns, rotation=45, ha="right")
    axis.set_yticks(np.arange(matrix.shape[0]))
    axis.set_yticklabels(matrix.index)
    axis.set_xlabel("Classe prédite")
    axis.set_ylabel("Feature")
    axis.set_title(title)
    fig.colorbar(image, ax=axis, label="|SHAP| moyen")
    fig.tight_layout()
    _save_figure(fig, path)


def _plot_confusion_matrix(
    metrics: dict,
    path: Path,
    title: str,
) -> None:
    matrix = np.asarray(metrics["confusion_matrix"]["matrix"])
    labels = metrics["confusion_matrix"]["labels"]

    fig, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(np.arange(len(labels)))
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(labels)))
    axis.set_yticklabels(labels)
    axis.set_xlabel("Classe prédite")
    axis.set_ylabel("Classe réelle")
    axis.set_title(title)

    threshold = matrix.max() / 2.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{int(matrix[row, column])}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=8,
            )

    fig.colorbar(image, ax=axis, label="Nombre de flux")
    fig.tight_layout()
    _save_figure(fig, path)


def _plot_waterfall(explanation_row, path: Path, title: str) -> None:
    shap.plots.waterfall(explanation_row, max_display=12, show=False)
    fig = plt.gcf()
    fig.suptitle(title, fontsize=10)
    _save_figure(fig, path)


def _plot_beeswarm(explanation, path: Path, title: str) -> None:
    shap.plots.beeswarm(explanation, max_display=SHAP_TOP_FEATURES, show=False)
    fig = plt.gcf()
    fig.suptitle(title, fontsize=10)
    _save_figure(fig, path)


def _fit_selected_xgboost(
    target: str,
    prepared: dict,
    config: dict,
    random_state: int,
) -> tuple[object, object, np.ndarray, float, dict]:
    fitted, fit_seconds, imbalance = _fit_xgboost(
        config,
        prepared["X_train"],
        prepared["y_train"],
        target,
        random_state,
    )
    if target == TARGET_MULTI:
        raw_model = fitted.estimator
        encoder = LabelEncoder().fit(prepared["y_train"].astype(str))
        classes = fitted.classes_
        if not np.array_equal(encoder.classes_, classes):
            raise ValueError("Incohérence des classes XGBoost multi-classe")
        return raw_model, encoder, classes, fit_seconds, imbalance
    return fitted, None, fitted.classes_, fit_seconds, imbalance


def _fit_calibrator(raw_model, X_calibration, y_calibration) -> tuple[object, float]:
    calibrator = CalibratedClassifierCV(
        FrozenEstimator(raw_model), method="sigmoid"
    )
    start = time.perf_counter()
    calibrator.fit(X_calibration, y_calibration)
    return calibrator, time.perf_counter() - start


def _binary_explanation(explanation):
    values = np.asarray(explanation.values)
    if values.ndim == 2:
        return explanation
    base_values = np.asarray(explanation.base_values)
    if base_values.ndim > 1:
        base_values = base_values[:, 1]
    return shap.Explanation(
        values=values[:, :, 1],
        base_values=base_values,
        data=explanation.data,
        feature_names=explanation.feature_names,
    )


def _binary_global_shap(explanation, feature_names: list[str]) -> pd.DataFrame:
    values = np.asarray(explanation.values)
    if values.ndim == 2:
        values = np.abs(values)
    else:
        values = np.abs(values[:, :, 1])
    importance = values.mean(axis=0)
    frame = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": importance}
    )
    return frame.sort_values(
        "mean_abs_shap", ascending=False
    ).reset_index(drop=True)


def _multiclass_global_shap(
    explanation,
    feature_names: list[str],
    class_names: list[str],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    values = np.asarray(explanation.values)
    if values.ndim != 3:
        raise ValueError("SHAP multi-classe attendu en 3 dimensions")
    importance = np.abs(values).mean(axis=0)
    class_frame = pd.DataFrame(
        importance, index=feature_names, columns=class_names
    )
    global_importance = class_frame.mean(axis=1).sort_values(ascending=False)

    rows = []
    for class_name in class_names:
        for feature in feature_names:
            rows.append(
                {
                    "class": str(class_name),
                    "feature": str(feature),
                    "mean_abs_shap": float(
                        class_frame.loc[feature, class_name]
                    ),
                }
            )
    return class_frame, global_importance, pd.DataFrame(rows)


def _binary_error_analysis(
    y_test,
    predictions,
    probabilities,
    raw_test: pd.DataFrame,
    threshold: float,
) -> tuple[dict, pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame, np.ndarray, np.ndarray]:
    y_test = np.asarray(y_test).astype(int)
    predictions = np.asarray(predictions).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    attack_cat = raw_test["attack_cat"].astype(str).to_numpy()

    fp_mask = (y_test == 0) & (predictions == 1)
    fn_mask = (y_test == 1) & (predictions == 0)
    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    fn_rows = []
    for category in sorted(set(attack_cat)):
        if category == "Normal":
            continue
        mask = (attack_cat == category) & (y_test == 1)
        support = int(mask.sum())
        missed = int((mask & fn_mask).sum())
        fn_rows.append(
            {
                "attack_cat": str(category),
                "support": support,
                "false_negatives": missed,
                "miss_rate": float(missed / support) if support > 0 else None,
            }
        )
    fn_frame = pd.DataFrame(fn_rows)

    fp_tables = {}
    for column in ("proto", "service", "state"):
        values = raw_test.loc[fp_mask, column].astype(str)
        counts = values.value_counts().head(8)
        fp_tables[column] = pd.DataFrame(
            [
                {
                    "value": str(value),
                    "false_positives": int(count),
                    "share_of_false_positives": float(
                        count / int(fp_mask.sum())
                    )
                    if int(fp_mask.sum()) > 0
                    else 0.0,
                }
                for value, count in counts.items()
            ]
        )

    fp_indices = np.flatnonzero(fp_mask)
    fp_indices = fp_indices[
        np.argsort(probabilities[fp_indices, 1])[::-1]
    ][:5]
    fn_indices = np.flatnonzero(fn_mask)
    fn_indices = fn_indices[
        np.argsort(probabilities[fn_indices, 1])
    ][:5]

    representative_rows = []
    for rank, index in enumerate(fp_indices, start=1):
        row = {
            "error_type": "false_positive",
            "rank": rank,
            "test_index": int(index),
        }
        for column in RAW_FEATURE_COLUMNS:
            row[column] = _python_scalar(raw_test.iloc[index][column])
        row["true_label"] = "Normal"
        row["attack_cat"] = str(attack_cat[index])
        row["predicted_attack_probability"] = float(probabilities[index, 1])
        row["threshold"] = float(threshold)
        representative_rows.append(row)

    for rank, index in enumerate(fn_indices, start=1):
        row = {
            "error_type": "false_negative",
            "rank": rank,
            "test_index": int(index),
        }
        for column in RAW_FEATURE_COLUMNS:
            row[column] = _python_scalar(raw_test.iloc[index][column])
        row["true_label"] = "Attack"
        row["attack_cat"] = str(attack_cat[index])
        row["predicted_attack_probability"] = float(probabilities[index, 1])
        row["threshold"] = float(threshold)
        representative_rows.append(row)

    summary = {
        "n_test": int(len(y_test)),
        "threshold": float(threshold),
        "confusion": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "false_positive_count": int(fp_mask.sum()),
        "false_negative_count": int(fn_mask.sum()),
        "fpr_normal": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        "miss_rate_attack": float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0,
        "fn_by_attack_cat": fn_rows,
        "fp_by_protocol": fp_tables["proto"].to_dict(orient="records"),
        "fp_by_service": fp_tables["service"].to_dict(orient="records"),
        "fp_by_state": fp_tables["state"].to_dict(orient="records"),
    }
    return (
        summary,
        fn_frame,
        fp_tables,
        pd.DataFrame(representative_rows),
        fp_indices,
        fn_indices,
    )


def _multiclass_error_analysis(
    metrics: dict,
    y_test,
    predictions,
    probabilities,
    raw_test: pd.DataFrame,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y_test = np.asarray(y_test).astype(str)
    predictions = np.asarray(predictions).astype(str)
    probabilities = np.asarray(probabilities, dtype=float)

    per_class = (
        pd.DataFrame.from_dict(metrics["per_class"], orient="index")
        .reset_index()
        .rename(columns={"index": "class"})
    )
    confusions = pd.DataFrame(
        metrics["top_confusions"], columns=["true", "predicted", "count"]
    )

    error_mask = y_test != predictions
    confidence = probabilities.max(axis=1)
    error_indices = np.flatnonzero(error_mask)
    error_indices = error_indices[
        np.argsort(confidence[error_indices])[::-1]
    ][:5]

    rows = []
    for rank, index in enumerate(error_indices, start=1):
        row = {
            "rank": rank,
            "test_index": int(index),
            "true_class": str(y_test[index]),
            "predicted_class": str(predictions[index]),
            "confidence": float(confidence[index]),
        }
        for column in RAW_FEATURE_COLUMNS:
            row[column] = _python_scalar(raw_test.iloc[index][column])
        rows.append(row)

    summary = {
        "n_test": int(len(y_test)),
        "n_errors": int(error_mask.sum()),
        "error_rate": float(error_mask.mean()),
        "most_confident_errors": rows,
    }
    return summary, per_class, confusions, pd.DataFrame(rows)


def _binary_representative_shap(
    raw_model,
    prepared: dict,
    raw_test: pd.DataFrame,
    probabilities_attack,
    threshold: float,
    fp_indices,
    fn_indices,
    report_dir: Path,
) -> list[str]:
    selected = [
        ("false_positive", int(index), rank)
        for rank, index in enumerate(fp_indices[:3], start=1)
    ] + [
        ("false_negative", int(index), rank)
        for rank, index in enumerate(fn_indices[:3], start=1)
    ]
    if not selected:
        return []

    indices = [index for _, index, _ in selected]
    X_rows = _to_dense(prepared["X_test"][indices])
    feature_names = [str(name) for name in prepared["feature_names"]]
    frame = pd.DataFrame(X_rows, columns=feature_names)
    explainer = shap.TreeExplainer(raw_model)
    explanation = _binary_explanation(explainer(frame))
    attack_cat = raw_test["attack_cat"].astype(str).to_numpy()
    probabilities_attack = np.asarray(probabilities_attack, dtype=float)

    paths = []
    for position, (error_type, index, rank) in enumerate(selected):
        if error_type == "false_positive":
            title = (
                f"Faux positif {rank} — Normal prédit Attack "
                f"(p={probabilities_attack[index]:.3f})"
            )
            filename = f"s6_shap_waterfall_fp_{rank}.png"
        else:
            title = (
                f"Faux négatif {rank} — {attack_cat[index]} prédit Normal "
                f"(p={probabilities_attack[index]:.3f})"
            )
            filename = f"s6_shap_waterfall_fn_{rank}.png"
        path = Path(report_dir) / filename
        _plot_waterfall(explanation[position], path, title)
        paths.append(str(path))
    return paths


def _binary_shap_analysis(
    raw_model,
    prepared: dict,
    y_test,
    report_dir: Path,
    random_state: int,
) -> dict:
    n_test = prepared["X_test"].shape[0]
    sample_size = min(SHAP_SAMPLE_BINARY, n_test)
    rng = np.random.default_rng(random_state)
    indices = np.sort(rng.choice(n_test, size=sample_size, replace=False))
    feature_names = [str(name) for name in prepared["feature_names"]]
    X_sample = _to_dense(prepared["X_test"][indices])
    frame = pd.DataFrame(X_sample, columns=feature_names)

    explainer = shap.TreeExplainer(raw_model)
    start = time.perf_counter()
    explanation = _binary_explanation(explainer(frame))
    seconds = time.perf_counter() - start

    importance = _binary_global_shap(explanation, feature_names)
    csv_path = Path(report_dir) / "s6_shap_global_label.csv"
    importance.to_csv(csv_path, index=False)

    bar_path = Path(report_dir) / "s6_shap_global_label.png"
    _plot_global_bar(
        importance,
        bar_path,
        "SHAP global — XGBoost label (échantillon test)",
    )
    beeswarm_path = Path(report_dir) / "s6_shap_beeswarm_label.png"
    _plot_beeswarm(
        explanation,
        beeswarm_path,
        "SHAP beeswarm — XGBoost label (échantillon test)",
    )

    y_sample = np.asarray(y_test)[indices]
    composition = {
        "Normal": int((y_sample == 0).sum()),
        "Attack": int((y_sample == 1).sum()),
    }
    return {
        "method": "TreeSHAP (shap.TreeExplainer) sur XGBoost brut",
        "n_samples": int(sample_size),
        "seconds": float(seconds),
        "sample_composition": composition,
        "top_features": [
            {
                "feature": str(row["feature"]),
                "mean_abs_shap": float(row["mean_abs_shap"]),
            }
            for _, row in importance.head(15).iterrows()
        ],
        "files": [str(csv_path), str(bar_path), str(beeswarm_path)],
    }


def _multiclass_shap_analysis(
    raw_model,
    prepared: dict,
    y_test,
    class_names: list[str],
    report_dir: Path,
    random_state: int,
) -> dict:
    n_test = prepared["X_test"].shape[0]
    sample_size = min(SHAP_SAMPLE_MULTI, n_test)
    rng = np.random.default_rng(random_state)
    indices = np.sort(rng.choice(n_test, size=sample_size, replace=False))
    feature_names = [str(name) for name in prepared["feature_names"]]
    X_sample = _to_dense(prepared["X_test"][indices])
    frame = pd.DataFrame(X_sample, columns=feature_names)

    explainer = shap.TreeExplainer(raw_model)
    start = time.perf_counter()
    explanation = explainer(frame)
    seconds = time.perf_counter() - start

    class_frame, global_importance, long_frame = _multiclass_global_shap(
        explanation, feature_names, class_names
    )
    long_frame.insert(0, "target", "attack_cat")
    csv_path = Path(report_dir) / "s6_shap_global_attack_cat.csv"
    long_frame.to_csv(csv_path, index=False)

    top_features = global_importance.head(15).index.tolist()
    heatmap_path = Path(report_dir) / "s6_shap_global_attack_cat_heatmap.png"
    _plot_heatmap(
        class_frame.loc[top_features, class_names],
        heatmap_path,
        "SHAP global par classe — XGBoost attack_cat (test)",
    )

    y_sample = np.asarray(y_test).astype(str)[indices]
    composition = {
        str(label): int(count)
        for label, count in pd.Series(y_sample).value_counts().items()
    }
    return {
        "method": "TreeSHAP (shap.TreeExplainer) sur XGBoost brut",
        "n_samples": int(sample_size),
        "seconds": float(seconds),
        "sample_composition": composition,
        "top_global_features": [
            {"feature": str(feature), "mean_abs_shap": float(value)}
            for feature, value in global_importance.head(15).items()
        ],
        "top_features_per_class": {
            str(class_name): [
                {
                    "feature": str(feature),
                    "mean_abs_shap": float(
                        class_frame.loc[feature, class_name]
                    ),
                }
                for feature in class_frame[class_name]
                .sort_values(ascending=False)
                .head(5)
                .index
            ]
            for class_name in class_names
        },
        "files": [str(csv_path), str(heatmap_path)],
    }


def _print_target_summary(target_report: dict) -> None:
    target = target_report["target"]
    protocol = target_report["validation_protocol"]
    calibration = target_report["calibration_metrics"]
    test_calibration = calibration["test_calibrated"]
    test_uncalibrated = calibration["test_uncalibrated"]
    test_metrics = target_report["test_evaluation"]

    print(f"\n=== S6 | XGBoost {target} ===")
    print(
        f"Calibration sigmoïde | cal={protocol['n_calibration']:,} flux | "
        f"seuil={protocol['n_threshold_selection']:,} flux | "
        f"fit={protocol['calibration_fit_seconds']:.2f}s"
    )
    print(
        f"Test log loss brut={test_uncalibrated['log_loss']:.4f} -> "
        f"calibré={test_calibration['log_loss']:.4f} | "
        f"Brier={test_uncalibrated['brier']:.4f} -> "
        f"{test_calibration['brier']:.4f} | "
        f"ECE={test_uncalibrated['ece']:.4f} -> "
        f"{test_calibration['ece']:.4f}"
    )

    if target == TARGET_BINARY:
        selection = target_report["threshold_selection"]
        print(
            f"Seuil retenu={selection['threshold']:.4f} | "
            f"budget FPR={selection['fpr_budget']:.0%} | "
            f"val recall={selection['recall_attack']:.4f} | "
            f"val FPR={selection['fpr_attack']:.4f}"
        )
        print(
            f"TEST seuil figé | Macro-F1={test_metrics['macro_f1']:.4f} | "
            f"Recall attaque={test_metrics['per_class']['Attack']['recall']:.4f} | "
            f"FPR attaque={test_metrics['fpr_attack']:.4f} | "
            f"PR-AUC attaque={test_metrics['pr_auc_attack']:.4f}"
        )
        errors = target_report["error_analysis"]
        print(
            f"Erreurs test | FP={errors['false_positive_count']} "
            f"FN={errors['false_negative_count']} | "
            f"taux de manquement attaque={errors['miss_rate_attack']:.4f}"
        )
        top_fn = sorted(
            errors["fn_by_attack_cat"],
            key=lambda row: row["false_negatives"],
            reverse=True,
        )[:3]
        if top_fn:
            print(
                "Top FN par type : "
                + ", ".join(
                    f"{row['attack_cat']}={row['false_negatives']}"
                    for row in top_fn
                )
            )
    else:
        print(
            f"TEST argmax calibré | Macro-F1={test_metrics['macro_f1']:.4f} | "
            f"Recall macro={test_metrics['macro_recall']:.4f} | "
            f"FPR macro={test_metrics['macro_fpr']:.4f} | "
            f"PR-AUC macro={test_metrics['macro_pr_auc']:.4f}"
        )
        errors = target_report["error_analysis"]
        print(
            f"Erreurs test | {errors['n_errors']} erreurs "
            f"({errors['error_rate']:.4f})"
        )

    shap_report = target_report["shap"]
    if target == TARGET_BINARY:
        top = shap_report["top_features"][:5]
    else:
        top = shap_report["top_global_features"][:5]
    print(
        "SHAP top features : "
        + ", ".join(
            f"{row['feature']}={row['mean_abs_shap']:.4f}" for row in top
        )
    )


def run_target(
    target: str,
    processed_dir: Path = PROCESSED_DIR,
    report_dir: Path = REPORT_DIR,
    random_state: int = RANDOM_STATE,
    fpr_budget: float = FPR_BUDGET,
) -> tuple[dict, list[str]]:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    s4_path = report_dir / "s4_supervised.json"
    if not s4_path.exists():
        raise FileNotFoundError(
            "Rapport S4 absent. Lancez d'abord : python -m src.train_ml_anomaly"
        )
    s4_report = json.loads(s4_path.read_text(encoding="utf-8"))
    s4_target = s4_report[target]["XGBoost"]
    config = s4_target["selected_config"]

    prepared = prepare_data(target=target, processed_dir=processed_dir)
    data = load_processed(processed_dir)
    raw_test = data["test"].replace([np.inf, -np.inf], np.nan)
    y_val = prepared["y_val"].reset_index(drop=True)
    y_test = prepared["y_test"].reset_index(drop=True)

    raw_model, encoder, classes, fit_seconds, imbalance = (
        _fit_selected_xgboost(target, prepared, config, random_state)
    )

    if target == TARGET_MULTI:
        y_val_str = y_val.astype(str)
        y_test_str = y_test.astype(str)
        stratify = y_val_str
    else:
        y_val_str = None
        y_test_str = None
        stratify = y_val

    calibration_idx, threshold_idx = train_test_split(
        np.arange(len(y_val)),
        test_size=CALIBRATION_FRACTION,
        random_state=random_state,
        stratify=stratify,
    )

    X_calibration = prepared["X_val"][calibration_idx]
    X_threshold = prepared["X_val"][threshold_idx]

    if target == TARGET_BINARY:
        y_calibration = y_val.iloc[calibration_idx].to_numpy().astype(int)
        y_threshold = y_val.iloc[threshold_idx].to_numpy().astype(int)
        y_test_eval = y_test.to_numpy().astype(int)
    else:
        y_calibration = encoder.transform(y_val_str.iloc[calibration_idx])
        y_threshold = encoder.transform(y_val_str.iloc[threshold_idx])
        y_test_eval = encoder.transform(y_test_str)

    calibrator, calibration_fit_seconds = _fit_calibrator(
        raw_model, X_calibration, y_calibration
    )
    raw_threshold_probs = raw_model.predict_proba(X_threshold)
    calibrated_threshold_probs = calibrator.predict_proba(X_threshold)
    raw_test_probs = raw_model.predict_proba(prepared["X_test"])
    calibrated_test_probs = calibrator.predict_proba(prepared["X_test"])

    if target == TARGET_BINARY:
        calibration_metrics = {
            "val_threshold_half_uncalibrated": _binary_calibration_metrics(
                y_threshold, raw_threshold_probs[:, 1]
            ),
            "val_threshold_half_calibrated": _binary_calibration_metrics(
                y_threshold, calibrated_threshold_probs[:, 1]
            ),
            "test_uncalibrated": _binary_calibration_metrics(
                y_test_eval, raw_test_probs[:, 1]
            ),
            "test_calibrated": _binary_calibration_metrics(
                y_test_eval, calibrated_test_probs[:, 1]
            ),
        }
        calibration_path = report_dir / "s6_calibration_label.png"
        _plot_reliability(
            calibration_metrics["test_uncalibrated"],
            calibration_metrics["test_calibrated"],
            calibration_path,
            "Fiabilité test — XGBoost label",
        )
    else:
        calibration_metrics = {
            "val_threshold_half_uncalibrated": (
                _multiclass_calibration_metrics(
                    y_threshold, raw_threshold_probs
                )
            ),
            "val_threshold_half_calibrated": (
                _multiclass_calibration_metrics(
                    y_threshold, calibrated_threshold_probs
                )
            ),
            "test_uncalibrated": _multiclass_calibration_metrics(
                y_test_eval, raw_test_probs
            ),
            "test_calibrated": _multiclass_calibration_metrics(
                y_test_eval, calibrated_test_probs
            ),
        }
        calibration_path = report_dir / "s6_calibration_attack_cat.png"
        _plot_reliability(
            calibration_metrics["test_uncalibrated"],
            calibration_metrics["test_calibrated"],
            calibration_path,
            "Confiance vs précision — XGBoost attack_cat (test)",
        )

    files = [str(calibration_path)]

    if target == TARGET_BINARY:
        threshold_selection, scan_rows = _select_threshold(
            y_threshold, calibrated_threshold_probs[:, 1], fpr_budget
        )
        scan_path = report_dir / "s6_threshold_scan_val.csv"
        pd.DataFrame(scan_rows).to_csv(scan_path, index=False)
        threshold_path = report_dir / "s6_threshold_label.png"
        _plot_threshold_scan(scan_rows, threshold_selection, threshold_path)
        files.extend([str(scan_path), str(threshold_path)])

        threshold = float(threshold_selection["threshold"])
        val_predictions = (
            calibrated_threshold_probs[:, 1] >= threshold
        ).astype(int)
        val_metrics = compute_metrics(
            y_threshold,
            val_predictions,
            calibrated_threshold_probs,
            BINARY_CLASSES,
            TARGET_BINARY,
        )
        test_predictions = (
            calibrated_test_probs[:, 1] >= threshold
        ).astype(int)
        test_metrics = compute_metrics(
            y_test_eval,
            test_predictions,
            calibrated_test_probs,
            BINARY_CLASSES,
            TARGET_BINARY,
        )

        (
            error_summary,
            fn_frame,
            fp_tables,
            representative_frame,
            fp_indices,
            fn_indices,
        ) = _binary_error_analysis(
            y_test_eval,
            test_predictions,
            calibrated_test_probs,
            raw_test,
            threshold,
        )

        fn_path = report_dir / "s6_binary_fn_by_attack_cat.csv"
        fn_frame.to_csv(fn_path, index=False)
        files.append(str(fn_path))
        for column, table in fp_tables.items():
            path = report_dir / f"s6_binary_fp_by_{column}.csv"
            table.to_csv(path, index=False)
            files.append(str(path))
        representative_path = (
            report_dir / "s6_representative_errors_binary.csv"
        )
        representative_frame.to_csv(representative_path, index=False)
        files.append(str(representative_path))

        shap_report = _binary_shap_analysis(
            raw_model, prepared, y_test_eval, report_dir, random_state
        )
        waterfall_paths = _binary_representative_shap(
            raw_model,
            prepared,
            raw_test,
            calibrated_test_probs[:, 1],
            threshold,
            fp_indices,
            fn_indices,
            report_dir,
        )
        shap_report["representative_waterfalls"] = waterfall_paths
        shap_report["files"].extend(waterfall_paths)
        files.extend(shap_report["files"])

        s4_test = s4_target["evaluation"]["test"]
        s4_reference = {
            "decision_rule": "seuil 0.5 (S4)",
            "macro_f1": float(s4_test["macro_f1"]),
            "recall_attack": float(
                s4_test["per_class"]["Attack"]["recall"]
            ),
            "fpr_attack": float(s4_test["fpr_attack"]),
            "pr_auc_attack": float(s4_test["pr_auc_attack"]),
        }
        s4_delta = {
            "macro_f1": float(
                test_metrics["macro_f1"] - s4_reference["macro_f1"]
            ),
            "recall_attack": float(
                test_metrics["per_class"]["Attack"]["recall"]
                - s4_reference["recall_attack"]
            ),
            "fpr_attack": float(
                test_metrics["fpr_attack"] - s4_reference["fpr_attack"]
            ),
            "pr_auc_attack": float(
                test_metrics["pr_auc_attack"] - s4_reference["pr_auc_attack"]
            ),
        }
        test_budget_status = {
            "fpr_budget": float(fpr_budget),
            "test_fpr_attack": float(test_metrics["fpr_attack"]),
            "within_budget": bool(
                test_metrics["fpr_attack"] <= fpr_budget
            ),
        }

        target_report = {
            "target": target,
            "model": "XGBoost",
            "selected_config": config,
            "training": {
                "fit_seconds": float(fit_seconds),
                "n_train": int(prepared["X_train"].shape[0]),
                "n_features": int(prepared["X_train"].shape[1]),
                "class_imbalance": imbalance,
            },
            "validation_protocol": {
                "split": "val scindé 50/50 stratifié",
                "n_calibration": int(len(calibration_idx)),
                "n_threshold_selection": int(len(threshold_idx)),
                "calibration_method": "sigmoid (Platt)",
                "calibration_fit_seconds": float(calibration_fit_seconds),
                "fpr_budget": float(fpr_budget),
                "test_usage": "test évalué une seule fois avec le seuil figé",
            },
            "calibration_metrics": calibration_metrics,
            "calibration_figure": str(calibration_path),
            "threshold_selection": threshold_selection,
            "val_metrics_at_selected_threshold": val_metrics,
            "test_evaluation": test_metrics,
            "test_fpr_budget_status": test_budget_status,
            "s4_reference_test": s4_reference,
            "delta_vs_s4_test": s4_delta,
            "decision_rule": (
                "attaque si probabilité calibrée >= seuil retenu sur val"
            ),
            "error_analysis": error_summary,
            "error_files": [
                str(fn_path),
                *[
                    str(report_dir / f"s6_binary_fp_by_{column}.csv")
                    for column in fp_tables
                ],
                str(representative_path),
            ],
            "shap": shap_report,
        }
        return target_report, files

    val_predictions = encoder.inverse_transform(
        calibrated_threshold_probs.argmax(axis=1)
    )
    val_metrics = compute_metrics(
        y_val_str.iloc[threshold_idx],
        val_predictions,
        calibrated_threshold_probs,
        classes,
        TARGET_MULTI,
    )
    test_predictions = encoder.inverse_transform(
        calibrated_test_probs.argmax(axis=1)
    )
    test_metrics = compute_metrics(
        y_test_str,
        test_predictions,
        calibrated_test_probs,
        classes,
        TARGET_MULTI,
    )

    (
        error_summary,
        per_class_frame,
        confusion_frame,
        representative_frame,
    ) = _multiclass_error_analysis(
        test_metrics,
        y_test_str,
        test_predictions,
        calibrated_test_probs,
        raw_test,
    )

    per_class_path = report_dir / "s6_multiclass_class_errors.csv"
    per_class_frame.to_csv(per_class_path, index=False)
    confusion_path = report_dir / "s6_multiclass_top_confusions.csv"
    confusion_frame.to_csv(confusion_path, index=False)
    representative_path = (
        report_dir / "s6_representative_errors_attack_cat.csv"
    )
    representative_frame.to_csv(representative_path, index=False)
    confusion_figure_path = report_dir / "s6_confusion_attack_cat.png"
    _plot_confusion_matrix(
        test_metrics,
        confusion_figure_path,
        "Matrice de confusion test — XGBoost attack_cat calibré",
    )
    files.extend(
        [
            str(per_class_path),
            str(confusion_path),
            str(representative_path),
            str(confusion_figure_path),
        ]
    )

    shap_report = _multiclass_shap_analysis(
        raw_model,
        prepared,
        y_test_str,
        [str(label) for label in classes],
        report_dir,
        random_state,
    )
    files.extend(shap_report["files"])

    s4_test = s4_target["evaluation"]["test"]
    s4_reference = {
        "decision_rule": "argmax (S4)",
        "macro_f1": float(s4_test["macro_f1"]),
        "macro_recall": float(s4_test["macro_recall"]),
        "macro_fpr": float(s4_test["macro_fpr"]),
        "macro_pr_auc": float(s4_test["macro_pr_auc"]),
    }
    s4_delta = {
        "macro_f1": float(
            test_metrics["macro_f1"] - s4_reference["macro_f1"]
        ),
        "macro_recall": float(
            test_metrics["macro_recall"] - s4_reference["macro_recall"]
        ),
        "macro_fpr": float(
            test_metrics["macro_fpr"] - s4_reference["macro_fpr"]
        ),
        "macro_pr_auc": float(
            test_metrics["macro_pr_auc"] - s4_reference["macro_pr_auc"]
        ),
    }

    target_report = {
        "target": target,
        "model": "XGBoost",
        "selected_config": config,
        "training": {
            "fit_seconds": float(fit_seconds),
            "n_train": int(prepared["X_train"].shape[0]),
            "n_features": int(prepared["X_train"].shape[1]),
            "class_imbalance": imbalance,
        },
        "validation_protocol": {
            "split": "val scindé 50/50 stratifié",
            "n_calibration": int(len(calibration_idx)),
            "n_threshold_selection": int(len(threshold_idx)),
            "calibration_method": "sigmoid (Platt)",
            "calibration_fit_seconds": float(calibration_fit_seconds),
            "fpr_budget": None,
            "test_usage": "test évalué une seule fois après calibration",
        },
        "calibration_metrics": calibration_metrics,
        "calibration_figure": str(calibration_path),
        "threshold_selection": None,
        "val_metrics_calibrated": val_metrics,
        "test_evaluation": test_metrics,
        "s4_reference_test": s4_reference,
        "delta_vs_s4_test": s4_delta,
        "decision_rule": "argmax des probabilités calibrées",
        "error_analysis": error_summary,
        "error_files": [
            str(per_class_path),
            str(confusion_path),
            str(representative_path),
        ],
        "confusion_figure": str(confusion_figure_path),
        "shap": shap_report,
    }
    return target_report, files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="S6 : calibration, seuil FPR, SHAP et erreurs UNSW-NB15"
    )
    parser.add_argument(
        "--target",
        choices=(*TARGETS, "both"),
        default="both",
        help="label, attack_cat, ou both",
    )
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--fpr-budget", type=float, default=FPR_BUDGET)
    args = parser.parse_args()

    if not 0.0 < args.fpr_budget < 1.0:
        parser.error("--fpr-budget doit être entre 0 et 1")

    targets = TARGETS if args.target == "both" else (args.target,)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    target_reports = {}
    files = []
    for target in targets:
        target_report, target_files = run_target(
            target=target,
            processed_dir=args.processed_dir,
            report_dir=report_dir,
            random_state=args.random_state,
            fpr_budget=args.fpr_budget,
        )
        target_reports[target] = target_report
        files.extend(target_files)
        _print_target_summary(target_report)

    report = {
        "dataset": "UNSW-NB15",
        "model": "XGBoost",
        "framework": "xgboost",
        "shap_version": shap.__version__,
        "matplotlib_version": matplotlib.__version__,
        "random_state": args.random_state,
        "protocol": (
            "XGBoost retenu en S4 et réentraîné sur train; val scindé 50/50 "
            "en calibration et sélection de seuil; test évalué une seule fois "
            "avec le seuil figé. SHAP et analyse d'erreurs sur test."
        ),
        "decision_rule_binary": (
            "Attaque si probabilité calibrée >= seuil maximisant le rappel "
            "sous budget FPR sur la moitié validation dédiée."
        ),
        "targets": target_reports,
        "files": files,
        "notes": [
            "La calibration sigmoïde est ajustée sur une moitié de val; "
            "le seuil est choisi sur l'autre moitié.",
            "Le seuil binaire est figé avant l'évaluation test.",
            "Le modèle attack_cat est évalué par argmax, sans seuil binaire.",
            "SHAP explique le score XGBoost brut; la calibration sigmoïde "
            "est monotone et ne change pas le classement binaire.",
            "Les explications SHAP globales utilisent un échantillon de test "
            "pour limiter le coût CPU.",
            "Le FPR test peut dépasser le budget fixé sur val en raison du "
            "décalage de distribution; le seuil reste figé et n'est pas réajusté.",
            "Les références S4 sont évaluées au seuil 0.5 pour label et par "
            "argmax pour attack_cat.",
        ],
    }
    report_path = report_dir / "s6_calibration_explain.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print(f"\nRapport : {report_path}")
    print(f"Fichiers générés : {len(files)}")


if __name__ == "__main__":
    main()
