"""S8 : tests automatisés, latence/débit et bilan FPR val vs test."""

from __future__ import annotations

import argparse
import json
import platform
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from sklearn.metrics import confusion_matrix, f1_score

from src.inference import ARTIFACT_DIR, PROJECT_ROOT, SentinelXDR

REPORT_DIR = PROJECT_ROOT / "reports"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_BATCH_SIZES = (1, 16, 64, 256, 1024)


def _run_tests() -> dict:
    """Exécute pytest et résume le résultat dans le rapport S8."""
    command = [sys.executable, "-m", "pytest", "-q"]
    start = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except Exception as error:
        return {
            "command": " ".join(command),
            "status": "error",
            "detail": str(error),
        }

    output = (completed.stdout + "\n" + completed.stderr).strip()
    match = re.search(r"(\d+) passed", output)
    failed = re.search(r"(\d+) failed", output)
    return {
        "command": " ".join(command),
        "status": "passed" if completed.returncode == 0 else "failed",
        "returncode": int(completed.returncode),
        "passed": int(match.group(1)) if match else None,
        "failed": int(failed.group(1)) if failed else 0,
        "duration_seconds": float(time.perf_counter() - start),
        "output_tail": output[-600:],
    }


def _time_call(function, repeats: int) -> dict:
    function()
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        timings.append(time.perf_counter() - start)
    median = statistics.median(timings)
    return {
        "median_ms": float(median * 1000.0),
        "min_ms": float(min(timings) * 1000.0),
        "max_ms": float(max(timings) * 1000.0),
        "median_seconds": float(median),
    }


def _rate(n_rows: int, seconds: float) -> float | None:
    return float(n_rows / seconds) if seconds > 0 else None


def _phase_latency(n_rows: int, timing: dict) -> dict:
    return {
        "median_ms": timing["median_ms"],
        "min_ms": timing["min_ms"],
        "max_ms": timing["max_ms"],
        "flows_per_second": _rate(n_rows, timing["median_seconds"]),
    }


def _fpr_block(y_true: np.ndarray, predictions: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    return {
        "n_samples": int(len(y_true)),
        "fpr": fpr,
        "recall_attack": recall,
        "macro_f1": float(
            f1_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "confusion_matrix": {
            "labels": ["Normal", "Attack"],
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        },
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _fpr_summary(engine: SentinelXDR) -> dict:
    splits = {}
    for split in ("val", "test"):
        frame = pd.read_parquet(DATA_DIR / f"{split}.parquet")
        transformed, _ = engine._prepare_input(frame)
        arrays = engine._score(transformed)
        y_true = frame["label"].astype(int).to_numpy()
        splits[split] = {
            "binary": _fpr_block(
                y_true,
                arrays["binary_predictions"],
            ),
            "anomaly": _fpr_block(
                y_true,
                arrays["anomaly_flags"].astype(int),
            ),
        }

    s6_path = REPORT_DIR / "s6_calibration_explain.json"
    s6_reference = None
    if s6_path.exists():
        s6 = json.loads(s6_path.read_text(encoding="utf-8"))
        try:
            s6_reference = {
                "val_threshold_half_fpr": float(
                    s6["targets"]["label"]["threshold_selection"][
                        "fpr_attack"
                    ]
                ),
                "test_fpr": float(
                    s6["targets"]["label"]["test_evaluation"][
                        "fpr_attack"
                    ]
                ),
            }
        except (KeyError, TypeError, ValueError):
            s6_reference = None

    binary = {
        "threshold": engine.binary_threshold,
        "fpr_budget": float(
            engine.metadata["thresholds"]["fpr_budget"]
        ),
        "val": splits["val"]["binary"],
        "test": splits["test"]["binary"],
        "delta_test_minus_val": float(
            splits["test"]["binary"]["fpr"]
            - splits["val"]["binary"]["fpr"]
        ),
        "budget_respected_on_val": bool(
            splits["val"]["binary"]["fpr"]
            <= engine.metadata["thresholds"]["fpr_budget"]
        ),
        "budget_respected_on_test": bool(
            splits["test"]["binary"]["fpr"]
            <= engine.metadata["thresholds"]["fpr_budget"]
        ),
        "s6_reference": s6_reference,
    }
    anomaly = {
        "threshold": engine.anomaly_threshold,
        "val": splits["val"]["anomaly"],
        "test": splits["test"]["anomaly"],
        "delta_test_minus_val": float(
            splits["test"]["anomaly"]["fpr"]
            - splits["val"]["anomaly"]["fpr"]
        ),
    }
    return {
        "binary": binary,
        "anomaly": anomaly,
        "notes": [
            "FPR binaire calculé avec le seuil S6 figé 0.4584.",
            "FPR anomalie calculé avec le seuil S4 figé -0.0786.",
            "Le budget FPR de 10 % est vérifié sur val et sur test sans "
            "réajustement du seuil.",
            "Le FPR test supérieur au FPR val illustre le décalage de "
            "distribution UNSW-NB15.",
        ],
    }


def _latency_table(
    engine: SentinelXDR,
    test_frame: pd.DataFrame,
    batch_sizes: tuple[int, ...],
    repeats: int,
) -> list[dict]:
    rows = []
    for batch_size in batch_sizes:
        if batch_size > len(test_frame):
            continue
        batch = test_frame.sample(
            n=batch_size,
            random_state=42 + batch_size,
        ).reset_index(drop=True)

        preprocessing = _time_call(
            lambda: engine._prepare_input(batch),
            repeats,
        )
        transformed, _ = engine._prepare_input(batch)
        scoring = _time_call(
            lambda: engine._score(transformed),
            repeats,
        )
        shap_binary = _time_call(
            lambda: engine._binary_factors(transformed),
            repeats,
        )
        end_to_end = _time_call(
            lambda: engine._score(engine._prepare_input(batch)[0]),
            repeats,
        )

        row = {
            "batch_size": int(batch_size),
            "preprocessing": _phase_latency(batch_size, preprocessing),
            "scoring": _phase_latency(batch_size, scoring),
            "shap_binary": _phase_latency(batch_size, shap_binary),
            "end_to_end": _phase_latency(batch_size, end_to_end),
        }
        rows.append(row)
        print(
            f"batch={batch_size:>5} | "
            f"prep={row['preprocessing']['median_ms']:.2f}ms | "
            f"score={row['scoring']['median_ms']:.2f}ms | "
            f"shap={row['shap_binary']['median_ms']:.2f}ms | "
            f"e2e={row['end_to_end']['median_ms']:.2f}ms"
        )
    return rows


def run(
    batch_sizes: tuple[int, ...] = DEFAULT_BATCH_SIZES,
    repeats: int = 5,
    run_tests: bool = True,
) -> dict:
    print("=== S8 | Tests, latence, débit et FPR ===")
    tests = _run_tests() if run_tests else {"status": "skipped"}
    print(f"Tests : {tests.get('status')} ({tests.get('passed')} passés)")

    engine = SentinelXDR(ARTIFACT_DIR)
    test_frame = pd.read_parquet(DATA_DIR / "test.parquet")
    latency_rows = _latency_table(
        engine,
        test_frame,
        batch_sizes,
        repeats,
    )
    fpr = _fpr_summary(engine)

    report = {
        "phase": "S8",
        "dataset": "UNSW-NB15",
        "model_version": engine.metadata["model_version"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": (
            "Tests pytest; latences médianes sur des lots du split test; "
            "FPR calculé avec les seuils figés S6/S4, sans réajustement."
        ),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "shap": shap.__version__,
        },
        "tests": tests,
        "latency": {
            "batch_sizes": list(batch_sizes),
            "repeats": int(repeats),
            "rows": latency_rows,
        },
        "fpr": fpr,
        "notes": [
            "Le SHAP mesuré en lot correspond à l'explicateur binaire; "
            "l'explication de catégorie est calculée à la demande sur un flux.",
            "Les latences incluent le prétraitement, le scoring binaire, "
            "multi-classe et IsolationForest.",
        ],
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "s8_tests_latency_fpr.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nRapport : {report_path}")
    print(
        "FPR binaire | val="
        f"{fpr['binary']['val']['fpr']:.4f} | test="
        f"{fpr['binary']['test']['fpr']:.4f} | budget test respecté="
        f"{fpr['binary']['budget_respected_on_test']}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="S8 : pytest, latence et FPR"
    )
    parser.add_argument(
        "--batch-sizes",
        default=",".join(str(value) for value in DEFAULT_BATCH_SIZES),
        help="Tailles de lots séparées par des virgules",
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    batch_sizes = tuple(
        int(value)
        for value in args.batch_sizes.split(",")
        if value.strip()
    )
    run(
        batch_sizes=batch_sizes,
        repeats=max(1, args.repeats),
        run_tests=not args.skip_tests,
    )


if __name__ == "__main__":
    main()
