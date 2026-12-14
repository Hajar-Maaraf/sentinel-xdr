"""S5 : MLP PyTorch pour Sentinel-XDR AI (UNSW-NB15)."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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
from src.train_baseline import compute_metrics

REPORT_DIR = PROJECT_ROOT / "reports"
WARMUP_ROWS = 100
INFERENCE_BATCH_SIZE = 4096
BINARY_CLASSES = np.array([0, 1])

DEFAULT_CONFIG = {
    "hidden_dims": (128, 64),
    "dropout": 0.2,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 512,
    "eval_batch_size": INFERENCE_BATCH_SIZE,
    "max_epochs": 80,
    "patience": 12,
    "grad_clip_norm": 5.0,
}


class MLP(nn.Module):
    """MLP tabulaire léger : Linear + ReLU + Dropout."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...],
        output_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(previous_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


def _to_dense(matrix) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.ascontiguousarray(matrix, dtype=np.float32)


def _latency_stats(n_rows: int, elapsed_seconds: float) -> dict:
    return {
        "n_rows": int(n_rows),
        "total_seconds": float(elapsed_seconds),
        "ms_per_1000_flows": float(elapsed_seconds * 1_000_000 / n_rows),
        "flows_per_second": float(n_rows / elapsed_seconds)
        if elapsed_seconds > 0
        else None,
    }


def _predict_probabilities(
    model: nn.Module,
    X: torch.Tensor,
    target: str,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, X.shape[0], batch_size):
            logits = model(X[start : start + batch_size])
            if target == TARGET_BINARY:
                chunks.append(torch.sigmoid(logits.squeeze(1)).cpu())
            else:
                chunks.append(torch.softmax(logits, dim=1).cpu())
    probabilities = torch.cat(chunks).numpy()
    if target == TARGET_BINARY:
        return np.column_stack((1.0 - probabilities, probabilities))
    return probabilities


def _timed_predict(
    model: nn.Module,
    X: torch.Tensor,
    target: str,
    batch_size: int,
) -> tuple[np.ndarray, float]:
    if X.shape[0] > WARMUP_ROWS:
        _predict_probabilities(model, X[:WARMUP_ROWS], target, batch_size)
    start = time.perf_counter()
    probabilities = _predict_probabilities(model, X, target, batch_size)
    elapsed = time.perf_counter() - start
    return probabilities, elapsed


def _measure_end_to_end(
    preprocessor,
    model: nn.Module,
    target: str,
    X_raw: pd.DataFrame,
    device: torch.device,
) -> dict:
    def scorer(X):
        processed = preprocessor.transform(X)
        tensor = torch.from_numpy(_to_dense(processed)).to(device)
        return _predict_probabilities(model, tensor, target, INFERENCE_BATCH_SIZE)

    if X_raw.shape[0] > WARMUP_ROWS:
        scorer(X_raw.iloc[:WARMUP_ROWS])
    start = time.perf_counter()
    scorer(X_raw)
    elapsed = time.perf_counter() - start
    return _latency_stats(X_raw.shape[0], elapsed)


def _val_macro_f1(probabilities, y_val, target: str, encoder) -> float:
    if target == TARGET_BINARY:
        predictions = (probabilities[:, 1] >= 0.5).astype(int)
        return float(f1_score(y_val, predictions, average="macro", zero_division=0))
    predictions = encoder.inverse_transform(probabilities.argmax(axis=1))
    return float(f1_score(y_val, predictions, average="macro", zero_division=0))


def _prepare_target(prepared: dict, target: str) -> dict:
    X_train = _to_dense(prepared["X_train"])
    X_val = _to_dense(prepared["X_val"])
    X_test = _to_dense(prepared["X_test"])

    if target == TARGET_BINARY:
        y_train = prepared["y_train"].to_numpy(dtype=np.float32)
        y_val = prepared["y_val"].to_numpy().astype(int)
        y_test = prepared["y_test"].to_numpy().astype(int)
        negatives = int((y_train == 0).sum())
        positives = int((y_train == 1).sum())
        pos_weight = float(negatives / max(positives, 1))
        return {
            "X_train": X_train,
            "X_val": X_val,
            "X_test": X_test,
            "y_train": y_train,
            "y_val": y_val,
            "y_test": y_test,
            "encoder": None,
            "classes": BINARY_CLASSES,
            "output_dim": 1,
            "criterion": nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([pos_weight], dtype=torch.float32)
            ),
            "class_imbalance": {
                "n_normal": negatives,
                "n_attack": positives,
                "pos_weight": pos_weight,
            },
        }

    y_train_str = prepared["y_train"].astype(str)
    y_val_str = prepared["y_val"].astype(str)
    y_test_str = prepared["y_test"].astype(str)
    encoder = LabelEncoder().fit(y_train_str)
    y_train_encoded = encoder.transform(y_train_str).astype(np.int64)
    class_weights = compute_class_weights(y_train_str)
    weights = torch.tensor(
        [class_weights[str(label)] for label in encoder.classes_],
        dtype=torch.float32,
    )
    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train_encoded,
        "y_val": y_val_str,
        "y_test": y_test_str,
        "encoder": encoder,
        "classes": encoder.classes_,
        "output_dim": len(encoder.classes_),
        "criterion": nn.CrossEntropyLoss(weight=weights),
        "class_imbalance": {
            "class_weights": {
                str(label): float(weight)
                for label, weight in class_weights.items()
            },
        },
    }


def _train_target(
    target: str,
    prepared: dict,
    data: dict[str, pd.DataFrame],
    config: dict,
    device: torch.device,
    random_state: int,
) -> dict:
    target_data = _prepare_target(prepared, target)

    X_val_raw, _ = split_xy(data["val"], target)
    X_test_raw, _ = split_xy(data["test"], target)
    X_val_raw = X_val_raw.replace([np.inf, -np.inf], np.nan)
    X_test_raw = X_test_raw.replace([np.inf, -np.inf], np.nan)

    torch.manual_seed(random_state)
    np.random.seed(random_state)
    random.seed(random_state)

    train_dataset = TensorDataset(
        torch.from_numpy(target_data["X_train"]),
        torch.from_numpy(target_data["y_train"]),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )

    X_val_tensor = torch.from_numpy(target_data["X_val"]).to(device)
    X_test_tensor = torch.from_numpy(target_data["X_test"]).to(device)

    model = MLP(
        input_dim=int(target_data["X_train"].shape[1]),
        hidden_dims=tuple(config["hidden_dims"]),
        output_dim=int(target_data["output_dim"]),
        dropout=float(config["dropout"]),
    ).to(device)
    criterion = target_data["criterion"].to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )

    history = []
    best_f1 = -np.inf
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    early_stopped = False
    fit_start = time.perf_counter()

    for epoch in range(1, int(config["max_epochs"]) + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(X_batch)
            if target == TARGET_BINARY:
                loss = criterion(logits.squeeze(1), y_batch)
            else:
                loss = criterion(logits, y_batch)
            loss.backward()
            if config["grad_clip_norm"] is not None:
                nn.utils.clip_grad_norm_(
                    model.parameters(), float(config["grad_clip_norm"])
                )
            optimizer.step()
            total_loss += float(loss.item()) * X_batch.shape[0]

        train_loss = total_loss / len(train_dataset)
        val_probabilities = _predict_probabilities(
            model,
            X_val_tensor,
            target,
            int(config["eval_batch_size"]),
        )
        val_f1 = _val_macro_f1(
            val_probabilities,
            target_data["y_val"],
            target,
            target_data["encoder"],
        )
        is_best = val_f1 > best_f1 + 1e-6
        if is_best:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_macro_f1": float(val_f1),
                "is_best": bool(is_best),
                "epoch_seconds": float(time.perf_counter() - epoch_start),
            }
        )

        if epoch == 1 or epoch % 5 == 0 or is_best:
            print(
                f"  [{target}] epoch {epoch:02d}/{config['max_epochs']} | "
                f"train_loss={train_loss:.4f} | val Macro-F1={val_f1:.4f}"
            )

        if epochs_without_improvement >= int(config["patience"]):
            early_stopped = True
            break

    fit_seconds = time.perf_counter() - fit_start
    model.load_state_dict(best_state)
    model.to(device)

    val_probabilities, val_model_elapsed = _timed_predict(
        model,
        X_val_tensor,
        target,
        int(config["eval_batch_size"]),
    )
    test_probabilities, test_model_elapsed = _timed_predict(
        model,
        X_test_tensor,
        target,
        int(config["eval_batch_size"]),
    )

    if target == TARGET_BINARY:
        val_predictions = (val_probabilities[:, 1] >= 0.5).astype(int)
        test_predictions = (test_probabilities[:, 1] >= 0.5).astype(int)
    else:
        encoder = target_data["encoder"]
        val_predictions = encoder.inverse_transform(
            val_probabilities.argmax(axis=1)
        )
        test_predictions = encoder.inverse_transform(
            test_probabilities.argmax(axis=1)
        )

    val_metrics = compute_metrics(
        target_data["y_val"],
        val_predictions,
        val_probabilities,
        target_data["classes"],
        target,
    )
    test_metrics = compute_metrics(
        target_data["y_test"],
        test_predictions,
        test_probabilities,
        target_data["classes"],
        target,
    )

    val_end_to_end = _measure_end_to_end(
        prepared["preprocessor"], model, target, X_val_raw, device
    )
    test_end_to_end = _measure_end_to_end(
        prepared["preprocessor"], model, target, X_test_raw, device
    )

    n_parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    return {
        "model": "MLP",
        "framework": "PyTorch",
        "target": target,
        "architecture": {
            "input_dim": int(target_data["X_train"].shape[1]),
            "hidden_dims": [int(value) for value in config["hidden_dims"]],
            "output_dim": int(target_data["output_dim"]),
            "dropout": float(config["dropout"]),
            "activation": "ReLU",
            "parameters": n_parameters,
        },
        "training_config": {
            "optimizer": "Adam",
            "learning_rate": float(config["learning_rate"]),
            "weight_decay": float(config["weight_decay"]),
            "batch_size": int(config["batch_size"]),
            "eval_batch_size": int(config["eval_batch_size"]),
            "max_epochs": int(config["max_epochs"]),
            "patience": int(config["patience"]),
            "grad_clip_norm": config["grad_clip_norm"],
            "random_state": random_state,
            "early_stopping_metric": "macro_f1_val",
            "decision_rule": "seuil 0.5 en binaire, argmax en multi-classe",
        },
        "class_imbalance": target_data["class_imbalance"],
        "training": {
            "fit_seconds": float(fit_seconds),
            "epochs_run": len(history),
            "best_epoch": int(best_epoch),
            "early_stopped": bool(early_stopped),
            "best_val_macro_f1": float(best_f1),
            "n_train": int(len(train_dataset)),
            "n_features": int(target_data["X_train"].shape[1]),
        },
        "history": history,
        "evaluation": {"val": val_metrics, "test": test_metrics},
        "inference": {
            "val": {
                "model_only": _latency_stats(
                    X_val_tensor.shape[0], val_model_elapsed
                ),
                "end_to_end": val_end_to_end,
            },
            "test": {
                "model_only": _latency_stats(
                    X_test_tensor.shape[0], test_model_elapsed
                ),
                "end_to_end": test_end_to_end,
            },
        },
    }


def run_target(
    target: str,
    processed_dir: Path = PROCESSED_DIR,
    random_state: int = 42,
    config: dict | None = None,
    device: torch.device | None = None,
) -> dict:
    config = {**DEFAULT_CONFIG, **(config or {})}
    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    prepared = prepare_data(target=target, processed_dir=processed_dir)
    data = load_processed(processed_dir)

    report = _train_target(
        target=target,
        prepared=prepared,
        data=data,
        config=config,
        device=device,
        random_state=random_state,
    )
    report["dataset"] = "UNSW-NB15"
    report["protocol"] = (
        "Prétraitement et modèle fit uniquement sur train; early stopping et "
        "suivi sur val; test évalué une seule fois sans réglage."
    )
    report["device"] = str(device)
    report["torch_version"] = torch.__version__
    report["torch_num_threads"] = torch.get_num_threads()
    return report


def _print_target_summary(report: dict) -> None:
    target = report["target"]
    training = report["training"]
    print(f"\n=== MLP PyTorch | cible : {target} ===")
    print(
        f"device={report['device']} | "
        f"paramètres={report['architecture']['parameters']:,} | "
        f"best epoch={training['best_epoch']} | "
        f"epochs={training['epochs_run']} | "
        f"fit={training['fit_seconds']:.2f}s | "
        f"early_stop={training['early_stopped']}"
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
            "     latence modèle="
            f"{timings['model_only']['ms_per_1000_flows']:.2f} ms/1000 flux | "
            "bout-en-bout="
            f"{timings['end_to_end']['ms_per_1000_flows']:.2f} ms/1000 flux"
        )

    print("Rappel par classe (test) :")
    for name, values in report["evaluation"]["test"]["per_class"].items():
        print(
            f"  {name:<15} recall={values['recall']:.3f} "
            f"fpr={values['fpr']:.3f} support={values['support']}"
        )


def _comparison_row(target, task, model, source, split, metrics, inference) -> dict:
    if target == TARGET_BINARY or task == "anomaly_detection":
        recall = (
            metrics["recall_attack"]
            if "recall_attack" in metrics
            else metrics["per_class"]["Attack"]["recall"]
        )
        fpr = (
            metrics["fpr_attack"]
            if "fpr_attack" in metrics
            else metrics["per_class"]["Attack"]["fpr"]
        )
        pr_auc = (
            metrics["pr_auc_attack"]
            if "pr_auc_attack" in metrics
            else metrics["per_class"]["Attack"]["pr_auc_ovr"]
        )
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


def build_comparison(reports: dict, report_dir: Path = REPORT_DIR) -> dict:
    report_dir = Path(report_dir)
    base_path = report_dir / "s4_comparison.json"
    if not base_path.exists():
        raise FileNotFoundError(
            "Rapport S4 absent. Lancez d'abord : python -m src.train_ml_anomaly"
        )

    comparison = json.loads(base_path.read_text(encoding="utf-8"))
    rows = list(comparison["rows"])
    for target, report in reports.items():
        for split in ("val", "test"):
            rows.append(
                _comparison_row(
                    target,
                    "classification",
                    "MLP",
                    "S5",
                    split,
                    report["evaluation"][split],
                    report["inference"][split],
                )
            )

    comparison["rows"] = rows
    comparison["protocol"] = (
        "S3/S4/S5 : sélection et early stopping sur val uniquement; test "
        "évalué une seule fois. IsolationForest est un détecteur binaire "
        "entraîné sur Normal seulement."
    )
    comparison["notes"] = [
        *comparison.get("notes", []),
        "MLP : early stopping sur Macro-F1 val; seuil 0.5 en binaire, "
        "argmax en multi-classe.",
    ]

    summary_path = report_dir / "s5_comparison.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(comparison, handle, indent=2, ensure_ascii=False)
    pd.DataFrame(rows).to_csv(
        report_dir / "s5_comparison.csv", index=False
    )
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
        description="S5 : MLP PyTorch UNSW-NB15"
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
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=int(DEFAULT_CONFIG["max_epochs"]),
    )
    args = parser.parse_args()

    if args.max_epochs < 1:
        parser.error("--max-epochs doit être >= 1")

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    random.seed(args.random_state)
    np.random.seed(args.random_state)
    torch.manual_seed(args.random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.random_state)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {**DEFAULT_CONFIG, "max_epochs": args.max_epochs}
    targets = TARGETS if args.target == "both" else (args.target,)

    print(
        f"PyTorch {torch.__version__} | device={device} | "
        f"threads={torch.get_num_threads()}"
    )

    reports = {}
    for target in targets:
        report = run_target(
            target=target,
            processed_dir=args.processed_dir,
            random_state=args.random_state,
            config=config,
            device=device,
        )
        reports[target] = report
        _print_target_summary(report)

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    combined = {
        "dataset": "UNSW-NB15",
        "model": "MLP",
        "framework": "PyTorch",
        "torch_version": torch.__version__,
        "device": str(device),
        "torch_num_threads": torch.get_num_threads(),
        "protocol": (
            "Prétraitement et modèle fit uniquement sur train; early stopping "
            "sur Macro-F1 val; test évalué une seule fois sans réglage."
        ),
        "training_config": {
            "hidden_dims": [int(value) for value in config["hidden_dims"]],
            "dropout": float(config["dropout"]),
            "optimizer": "Adam",
            "learning_rate": float(config["learning_rate"]),
            "weight_decay": float(config["weight_decay"]),
            "batch_size": int(config["batch_size"]),
            "eval_batch_size": int(config["eval_batch_size"]),
            "max_epochs": int(config["max_epochs"]),
            "patience": int(config["patience"]),
            "grad_clip_norm": config["grad_clip_norm"],
            "random_state": args.random_state,
        },
        "targets": reports,
    }
    report_path = report_dir / "s5_mlp.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(combined, handle, indent=2, ensure_ascii=False)

    comparison = build_comparison(reports, report_dir)
    _print_comparison(comparison)

    print(f"\nRapports : {report_path}")
    print(f"           {report_dir / 's5_comparison.json'}")
    print(f"           {report_dir / 's5_comparison.csv'}")


if __name__ == "__main__":
    main()
