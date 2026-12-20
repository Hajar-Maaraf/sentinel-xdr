"""S7 : persistance des artefacts et inférence Sentinel-XDR AI."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.preprocess import (
    PROJECT_ROOT,
    TARGET_BINARY,
    TARGET_MULTI,
    load_processed,
    prepare_data,
    split_xy,
)
from src.train_baseline import compute_metrics
from src.train_ml_anomaly import _fit_xgboost, _select_anomaly_threshold

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports"
MODEL_VERSION = "s7-v1"
RANDOM_STATE = 42
FPR_BUDGET = 0.10
CALIBRATION_FRACTION = 0.5
DEFAULT_MAX_ROWS = 1000
DEFAULT_MAX_EXPLANATIONS = 25
TOP_FACTORS = 8

SEVERITY_ORDER = ("Critique", "Élevée", "Moyenne", "Faible", "Info")
SEVERITY_RANK = {
    name: index for index, name in enumerate(reversed(SEVERITY_ORDER))
}
SEVERITY_RULES = {
    "Critique": "attaque binaire avec probabilité calibrée >= 0.95",
    "Élevée": "attaque binaire avec probabilité calibrée >= 0.80",
    "Moyenne": "attaque binaire avec probabilité calibrée >= seuil S6",
    "Faible": "anomalie IsolationForest sans attaque binaire",
    "Info": "flux non alerté",
}

ARTIFACT_FILES = {
    "preprocessor": "preprocessor.joblib",
    "binary_raw": "binary_raw.joblib",
    "binary_calibrated": "binary_calibrated.joblib",
    "multiclass_raw": "multiclass_raw.joblib",
    "multiclass_calibrated": "multiclass_calibrated.joblib",
    "anomaly_model": "anomaly_iforest.joblib",
}
METADATA_FILE = "metadata.json"
DEFAULT_XGB_CONFIG = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.1,
}


def _python_scalar(value):
    """Convertit les types numpy/pandas en types JSON natifs."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return _python_scalar(value)


def _to_dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def _select_binary_threshold(
    y_true,
    probabilities_attack,
    fpr_budget: float,
) -> dict:
    """Reproduit la sélection de seuil S6 : rappel max sous budget FPR."""
    y_true = np.asarray(y_true).astype(int)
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
            y_true, predictions, labels=[0, 1]
        ).ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        rows.append(
            {
                "threshold": float(threshold),
                "recall_attack": recall,
                "fpr_attack": fpr,
                "macro_f1": float(
                    f1_score(
                        y_true,
                        predictions,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "within_budget": bool(fpr <= fpr_budget),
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
    else:
        best = min(
            rows,
            key=lambda row: (row["fpr_attack"], -row["recall_attack"]),
        )

    selection = dict(best)
    selection["fpr_budget"] = float(fpr_budget)
    return selection


def _read_json(path: Path) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _selected_xgb_configs() -> dict[str, dict]:
    report = _read_json(REPORT_DIR / "s4_supervised.json")
    configs = {
        "label": dict(DEFAULT_XGB_CONFIG),
        "attack_cat": dict(DEFAULT_XGB_CONFIG),
    }
    if not report:
        return configs
    for target in configs:
        try:
            configs[target] = dict(
                report[target]["XGBoost"]["selected_config"]
            )
        except (KeyError, TypeError):
            pass
    return configs


def _frozen_thresholds() -> dict:
    """Récupère les seuils déjà figés en S6 et S4."""
    result = {
        "binary": None,
        "binary_source": None,
        "anomaly": None,
        "anomaly_source": None,
    }

    s6_path = REPORT_DIR / "s6_calibration_explain.json"
    s6 = _read_json(s6_path)
    if s6:
        try:
            result["binary"] = float(
                s6["targets"]["label"]["threshold_selection"]["threshold"]
            )
            result["binary_source"] = str(s6_path)
        except (KeyError, TypeError, ValueError):
            pass

    s4_path = REPORT_DIR / "s4_isolation_forest.json"
    s4 = _read_json(s4_path)
    if s4:
        try:
            result["anomaly"] = float(
                s4["threshold_selection"]["threshold"]
            )
            result["anomaly_source"] = str(s4_path)
        except (KeyError, TypeError, ValueError):
            pass

    return result


def artifacts_exist(artifact_dir: Path = ARTIFACT_DIR) -> bool:
    artifact_dir = Path(artifact_dir)
    names = [*ARTIFACT_FILES.values(), METADATA_FILE]
    return all((artifact_dir / name).exists() for name in names)


def save_artifacts(
    artifacts: dict,
    artifact_dir: Path = ARTIFACT_DIR,
) -> dict:
    """Sauvegarde les modèles et le prétraitement dans artifacts/."""
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    for key, filename in ARTIFACT_FILES.items():
        joblib.dump(
            artifacts[key],
            artifact_dir / filename,
            compress=3,
        )

    metadata_path = artifact_dir / METADATA_FILE
    metadata_path.write_text(
        json.dumps(artifacts["metadata"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "artifact_dir": str(artifact_dir),
        "metadata": str(metadata_path),
        "files": [
            str(artifact_dir / filename)
            for filename in ARTIFACT_FILES.values()
        ],
    }


def load_artifacts(artifact_dir: Path = ARTIFACT_DIR) -> dict:
    artifact_dir = Path(artifact_dir)
    if not artifacts_exist(artifact_dir):
        raise FileNotFoundError(
            "Artefacts S7 absents. Construisez-les avec : "
            "python -m src.inference build"
        )

    loaded = {
        key: joblib.load(artifact_dir / filename)
        for key, filename in ARTIFACT_FILES.items()
    }
    loaded["metadata"] = json.loads(
        (artifact_dir / METADATA_FILE).read_text(encoding="utf-8")
    )
    return loaded


def build_artifacts(
    processed_dir: Path = PROJECT_ROOT / "data" / "processed",
    artifact_dir: Path = ARTIFACT_DIR,
    random_state: int = RANDOM_STATE,
    fpr_budget: float = FPR_BUDGET,
) -> dict:
    """Entraîne le pipeline final et sauvegarde les artefacts S7."""
    print("=== S7 | Construction des artefacts ===")
    data = load_processed(processed_dir)
    prepared = prepare_data(
        target=TARGET_BINARY,
        processed_dir=processed_dir,
    )
    X_train = prepared["X_train"]
    X_val = prepared["X_val"]
    y_train_binary = prepared["y_train"].reset_index(drop=True)
    y_val_binary = prepared["y_val"].reset_index(drop=True)
    y_train_multi = data["train"]["attack_cat"].astype(str).reset_index(
        drop=True
    )
    y_val_multi = data["val"]["attack_cat"].astype(str).reset_index(drop=True)

    raw_feature_frame, _ = split_xy(data["train"], TARGET_BINARY)
    feature_columns = list(raw_feature_frame.columns)
    encoded_feature_names = [
        str(name) for name in prepared["feature_names"]
    ]

    configs = _selected_xgb_configs()
    print(
        "XGBoost label   : "
        + ", ".join(f"{key}={value}" for key, value in configs["label"].items())
    )
    print(
        "XGBoost attack_cat : "
        + ", ".join(
            f"{key}={value}" for key, value in configs["attack_cat"].items()
        )
    )

    start = time.perf_counter()
    raw_binary, binary_fit_seconds, binary_imbalance = _fit_xgboost(
        configs["label"],
        X_train,
        y_train_binary,
        TARGET_BINARY,
        random_state,
    )
    print(f"Modèle binaire brut entraîné en {binary_fit_seconds:.2f}s")

    raw_multi_wrapper, multi_fit_seconds, multi_imbalance = _fit_xgboost(
        configs["attack_cat"],
        X_train,
        y_train_multi,
        TARGET_MULTI,
        random_state,
    )
    raw_multi = raw_multi_wrapper.estimator
    encoder = LabelEncoder().fit(y_train_multi)
    attack_classes = [str(value) for value in encoder.classes_]
    print(
        f"Modèle multi-classe entraîné en {multi_fit_seconds:.2f}s | "
        f"{len(attack_classes)} classes"
    )

    calibration_idx, threshold_idx = train_test_split(
        np.arange(len(y_val_binary)),
        test_size=CALIBRATION_FRACTION,
        random_state=random_state,
        stratify=y_val_binary,
    )
    X_calibration = X_val[calibration_idx]
    X_threshold = X_val[threshold_idx]
    y_calibration_binary = (
        y_val_binary.iloc[calibration_idx].to_numpy().astype(int)
    )
    y_threshold_binary = (
        y_val_binary.iloc[threshold_idx].to_numpy().astype(int)
    )
    y_calibration_multi = encoder.transform(
        y_val_multi.iloc[calibration_idx].to_numpy()
    )

    calibration_start = time.perf_counter()
    binary_calibrated = CalibratedClassifierCV(
        FrozenEstimator(raw_binary),
        method="sigmoid",
    )
    binary_calibrated.fit(X_calibration, y_calibration_binary)

    multiclass_calibrated = CalibratedClassifierCV(
        FrozenEstimator(raw_multi),
        method="sigmoid",
    )
    multiclass_calibrated.fit(X_calibration, y_calibration_multi)
    calibration_fit_seconds = time.perf_counter() - calibration_start
    print(
        f"Calibration sigmoïde ajustée en {calibration_fit_seconds:.2f}s | "
        f"cal={len(calibration_idx):,} | seuil={len(threshold_idx):,}"
    )

    calibrated_threshold_probabilities = binary_calibrated.predict_proba(
        X_threshold
    )[:, 1]
    computed_binary_threshold = _select_binary_threshold(
        y_threshold_binary,
        calibrated_threshold_probabilities,
        fpr_budget,
    )
    frozen = _frozen_thresholds()
    binary_threshold = (
        frozen["binary"]
        if frozen["binary"] is not None
        else computed_binary_threshold["threshold"]
    )
    binary_threshold_source = (
        frozen["binary_source"] or "recalculé sur la moitié seuil de val"
    )

    normal_mask = y_train_binary.to_numpy() == 0
    anomaly_model = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination="auto",
        max_features=1.0,
        bootstrap=False,
        n_jobs=-1,
        random_state=random_state,
    )
    anomaly_start = time.perf_counter()
    anomaly_model.fit(X_train[normal_mask])
    anomaly_fit_seconds = time.perf_counter() - anomaly_start

    val_anomaly_scores = -anomaly_model.decision_function(X_val)
    computed_anomaly = _select_anomaly_threshold(
        y_val_binary.to_numpy(),
        val_anomaly_scores,
    )
    anomaly_threshold = (
        frozen["anomaly"]
        if frozen["anomaly"] is not None
        else computed_anomaly["threshold"]
    )
    anomaly_threshold_source = (
        frozen["anomaly_source"] or "recalculé sur val"
    )

    metadata = {
        "model_version": MODEL_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "input_columns": feature_columns,
        "encoded_feature_names": encoded_feature_names,
        "n_features": len(encoded_feature_names),
        "binary_classes": ["Normal", "Attack"],
        "attack_classes": attack_classes,
        "thresholds": {
            "binary_attack": float(binary_threshold),
            "binary_attack_source": binary_threshold_source,
            "binary_attack_computed": float(
                computed_binary_threshold["threshold"]
            ),
            "fpr_budget": float(fpr_budget),
            "anomaly_score": float(anomaly_threshold),
            "anomaly_score_source": anomaly_threshold_source,
            "anomaly_score_computed": float(computed_anomaly["threshold"]),
        },
        "severity_rules": SEVERITY_RULES,
        "training": {
            "n_train": int(X_train.shape[0]),
            "n_train_normal": int(normal_mask.sum()),
            "binary_fit_seconds": float(binary_fit_seconds),
            "multiclass_fit_seconds": float(multi_fit_seconds),
            "anomaly_fit_seconds": float(anomaly_fit_seconds),
            "calibration_fit_seconds": float(calibration_fit_seconds),
            "binary_config": configs["label"],
            "multiclass_config": configs["attack_cat"],
            "binary_imbalance": binary_imbalance,
            "multiclass_imbalance": multi_imbalance,
        },
        "calibration": {
            "method": "sigmoid (Platt)",
            "n_calibration": int(len(calibration_idx)),
            "n_threshold_selection": int(len(threshold_idx)),
            "validation_split": "val scindé 50/50 stratifié",
        },
        "artifacts": {
            key: filename for key, filename in ARTIFACT_FILES.items()
        },
    }

    artifacts = {
        "preprocessor": prepared["preprocessor"],
        "binary_raw": raw_binary,
        "binary_calibrated": binary_calibrated,
        "multiclass_raw": raw_multi,
        "multiclass_calibrated": multiclass_calibrated,
        "anomaly_model": anomaly_model,
        "metadata": metadata,
    }
    paths = save_artifacts(artifacts, artifact_dir)

    print(
        f"Seuil binaire = {binary_threshold:.4f} "
        f"({binary_threshold_source})"
    )
    print(
        f"Seuil anomalie = {anomaly_threshold:.4f} "
        f"({anomaly_threshold_source})"
    )
    print(f"Artefacts : {paths['artifact_dir']}")
    print(f"Métadonnées : {paths['metadata']}")
    print(f"Durée totale : {time.perf_counter() - start:.1f}s")
    return {"paths": paths, "metadata": metadata}


class SentinelXDR:
    """Charge les artefacts et score des flux réseau bruts."""

    def __init__(self, artifact_dir: Path = ARTIFACT_DIR):
        loaded = load_artifacts(artifact_dir)
        self.artifact_dir = str(artifact_dir)
        self.preprocessor = loaded["preprocessor"]
        self.binary_raw = loaded["binary_raw"]
        self.binary_calibrated = loaded["binary_calibrated"]
        self.multiclass_raw = loaded["multiclass_raw"]
        self.multiclass_calibrated = loaded["multiclass_calibrated"]
        self.anomaly_model = loaded["anomaly_model"]
        self.metadata = loaded["metadata"]

        self.feature_columns = list(self.metadata["input_columns"])
        self.encoded_feature_names = list(
            self.metadata["encoded_feature_names"]
        )
        self.attack_classes = list(self.metadata["attack_classes"])
        self.attack_indices = np.array(
            [
                index
                for index, name in enumerate(self.attack_classes)
                if name != "Normal"
            ],
            dtype=int,
        )
        if len(self.attack_indices) == 0:
            raise ValueError("Aucune classe d'attaque dans les artefacts")
        self.normal_index = (
            self.attack_classes.index("Normal")
            if "Normal" in self.attack_classes
            else None
        )
        self.binary_threshold = float(
            self.metadata["thresholds"]["binary_attack"]
        )
        self.anomaly_threshold = float(
            self.metadata["thresholds"]["anomaly_score"]
        )
        self._binary_explainer = None
        self._multiclass_explainer = None

    @staticmethod
    def read_dataframe(data: bytes, filename: str | None = None) -> pd.DataFrame:
        """Lit un CSV ou Parquet depuis les octets uploadés."""
        if not data:
            raise ValueError("Fichier vide")
        name = (filename or "").lower()
        if name.endswith(".parquet"):
            frame = pd.read_parquet(BytesIO(data))
        elif name.endswith((".csv", ".txt")):
            try:
                frame = pd.read_csv(BytesIO(data))
            except UnicodeDecodeError:
                frame = pd.read_csv(BytesIO(data), encoding="latin-1")
        else:
            try:
                frame = pd.read_parquet(BytesIO(data))
            except Exception:
                try:
                    frame = pd.read_csv(BytesIO(data))
                except UnicodeDecodeError:
                    frame = pd.read_csv(BytesIO(data), encoding="latin-1")
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError("Le fichier ne contient aucun flux")
        return frame

    def model_info(self) -> dict:
        return {
            "model_version": self.metadata["model_version"],
            "created_at": self.metadata["created_at"],
            "n_features": self.metadata["n_features"],
            "input_columns": self.feature_columns,
            "attack_classes": self.attack_classes,
            "thresholds": self.metadata["thresholds"],
            "severity_rules": self.metadata["severity_rules"],
            "explanation_note": (
                "Les contributions SHAP sont calculées sur le XGBoost brut; "
                "les probabilités affichées sont calibrées."
            ),
        }

    def _prepare_input(
        self,
        frame: pd.DataFrame,
    ) -> tuple[object, pd.DataFrame]:
        if not isinstance(frame, pd.DataFrame):
            raise ValueError("Un DataFrame est attendu")
        if frame.empty:
            raise ValueError("Le fichier ne contient aucun flux")
        missing = [
            column
            for column in self.feature_columns
            if column not in frame.columns
        ]
        if missing:
            raise ValueError(
                "Colonnes manquantes pour l'inférence : "
                + ", ".join(missing)
            )

        model_input = frame.loc[:, self.feature_columns].copy()
        model_input = model_input.replace([np.inf, -np.inf], np.nan)
        transformed = self.preprocessor.transform(model_input)
        return transformed, model_input

    def _score(self, transformed) -> dict:
        binary_probabilities = self.binary_calibrated.predict_proba(
            transformed
        )[:, 1]
        binary_predictions = (
            binary_probabilities >= self.binary_threshold
        ).astype(int)

        multiclass_probabilities = (
            self.multiclass_calibrated.predict_proba(transformed)
        )
        attack_probabilities = multiclass_probabilities[
            :, self.attack_indices
        ]
        best_attack_local = np.argmax(attack_probabilities, axis=1)
        best_attack_index = self.attack_indices[best_attack_local]
        rows = np.arange(transformed.shape[0])
        best_attack_probability = multiclass_probabilities[
            rows, best_attack_index
        ]

        anomaly_scores = -self.anomaly_model.decision_function(transformed)
        anomaly_flags = anomaly_scores >= self.anomaly_threshold
        is_attack = binary_predictions == 1
        is_alert = is_attack | anomaly_flags

        severity = np.full(len(rows), "Info", dtype=object)
        severity[anomaly_flags] = "Faible"
        severity[is_attack] = "Moyenne"
        severity[is_attack & (binary_probabilities >= 0.80)] = "Élevée"
        severity[is_attack & (binary_probabilities >= 0.95)] = "Critique"

        categories = np.where(
            is_alert,
            np.asarray(self.attack_classes, dtype=object)[best_attack_index],
            "Normal",
        )
        if self.normal_index is not None:
            normal_probability = multiclass_probabilities[
                :, self.normal_index
            ]
        else:
            normal_probability = np.zeros(len(rows))
        category_probabilities = np.where(
            is_alert,
            best_attack_probability,
            normal_probability,
        )

        anomaly_only = anomaly_flags & ~is_attack
        categories[anomaly_only] = "Anomalie non typée"
        category_probabilities[anomaly_only] = np.nan

        return {
            "binary_probabilities": binary_probabilities,
            "binary_predictions": binary_predictions,
            "multiclass_probabilities": multiclass_probabilities,
            "anomaly_scores": anomaly_scores,
            "anomaly_flags": anomaly_flags,
            "is_attack": is_attack,
            "is_alert": is_alert,
            "severity": severity,
            "categories": categories,
            "category_probabilities": category_probabilities,
            "best_attack_index": best_attack_index,
        }

    def _decisions_frame(self, arrays: dict) -> pd.DataFrame:
        n_rows = len(arrays["binary_probabilities"])
        frame = pd.DataFrame(
            {
                "row_index": np.arange(n_rows),
                "alert_id": [
                    f"XDR-{index + 1:06d}" for index in range(n_rows)
                ],
                "predicted_class": np.where(
                    arrays["is_attack"], "Attaque", "Normal"
                ),
                "attack_category": arrays["categories"],
                "attack_probability": arrays["binary_probabilities"],
                "category_probability": arrays[
                    "category_probabilities"
                ],
                "anomaly_score": arrays["anomaly_scores"],
                "anomaly_flag": arrays["anomaly_flags"],
                "severity": arrays["severity"],
                "is_alert": arrays["is_alert"],
                "severity_rank": [
                    SEVERITY_RANK[str(value)]
                    for value in arrays["severity"]
                ],
            }
        )
        return frame

    @staticmethod
    def _sorted_alerts(frame):
        return frame.loc[frame["is_alert"]].sort_values(
            ["severity_rank", "attack_probability", "anomaly_score"],
            ascending=False,
        )

    def _summary(self, arrays: dict) -> dict:
        n_rows = len(arrays["binary_probabilities"])
        severity_counts = {}
        for name in SEVERITY_ORDER:
            severity_counts[name] = int(
                (arrays["severity"] == name).sum()
            )
        alert_mask = arrays["is_alert"]
        category_counts = (
            pd.Series(arrays["categories"][alert_mask])
            .value_counts()
            .to_dict()
            if alert_mask.any()
            else {}
        )
        return {
            "n_flows": int(n_rows),
            "n_alerts": int(alert_mask.sum()),
            "n_attacks": int(arrays["is_attack"].sum()),
            "n_anomalies": int(arrays["anomaly_flags"].sum()),
            "n_anomaly_only": int(
                (arrays["anomaly_flags"] & ~arrays["is_attack"]).sum()
            ),
            "attack_rate": float(arrays["is_attack"].mean()),
            "alert_rate": float(alert_mask.mean()),
            "anomaly_rate": float(arrays["anomaly_flags"].mean()),
            "severity_counts": severity_counts,
            "category_counts": {
                str(key): int(value)
                for key, value in category_counts.items()
            },
            "thresholds": {
                "binary_attack": self.binary_threshold,
                "anomaly_score": self.anomaly_threshold,
                "fpr_budget": float(
                    self.metadata["thresholds"]["fpr_budget"]
                ),
            },
        }

    def _evaluate_labels(
        self,
        frame: pd.DataFrame,
        arrays: dict,
    ) -> dict | None:
        if "label" in frame.columns:
            raw_labels = frame["label"]
            if pd.api.types.is_numeric_dtype(raw_labels):
                if not raw_labels.isin([0, 1]).all():
                    raise ValueError("Les étiquettes doivent être binaires")
                y_true_binary = raw_labels.astype(int).to_numpy()
            else:
                normalized = (
                    raw_labels.astype(str).str.strip().str.lower()
                )
                mapping = {
                    "0": 0,
                    "1": 1,
                    "normal": 0,
                    "attack": 1,
                    "attaque": 1,
                }
                mapped = normalized.map(mapping)
                if mapped.isna().any():
                    raise ValueError(
                        "Valeurs label non reconnues; utilisez 0/1 ou "
                        "Normal/Attack"
                    )
                y_true_binary = mapped.astype(int).to_numpy()
        elif "attack_cat" in frame.columns:
            y_true_binary = (
                frame["attack_cat"].astype(str).str.strip() != "Normal"
            ).astype(int).to_numpy()
        else:
            return None

        probabilities = np.column_stack(
            [1.0 - arrays["binary_probabilities"], arrays["binary_probabilities"]]
        )
        binary_metrics = compute_metrics(
            y_true_binary,
            arrays["binary_predictions"],
            probabilities,
            np.array([0, 1]),
            TARGET_BINARY,
        )
        binary_metrics["recall_attack"] = binary_metrics["per_class"][
            "Attack"
        ]["recall"]

        alerts = arrays["is_alert"]
        positive = y_true_binary == 1
        tp = int((alerts & positive).sum())
        fp = int((alerts & ~positive).sum())
        negatives = int((~positive).sum())
        positives = int(positive.sum())
        evaluation = {
            "alert_metrics": {
                "tp": tp, "fp": fp, "tn": negatives - fp, "fn": positives - tp,
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall_attack": tp / positives if positives else None,
                "fpr_attack": fp / negatives if negatives else None,
            },
            "binary_metrics": binary_metrics,
            "typing_metrics": None,
            "per_class_typing": [],
            "top_confusions": [],
        }

        if "attack_cat" not in frame.columns:
            return evaluation

        true_categories = (
            frame["attack_cat"].astype(str).str.strip().to_numpy()
        )
        true_attack_mask = y_true_binary == 1
        detected_mask = true_attack_mask & (
            arrays["binary_predictions"] == 1
        )
        typing_correct = detected_mask & (
            arrays["categories"] == true_categories
        )

        per_class = []
        for category in self.attack_classes:
            if category == "Normal":
                continue
            support = int((true_categories == category).sum())
            detected = int(
                ((true_categories == category) & detected_mask).sum()
            )
            correct = int(
                (
                    (true_categories == category)
                    & typing_correct
                ).sum()
            )
            wrong_mask = (
                (true_categories == category)
                & detected_mask
                & ~typing_correct
            )
            wrong_predictions = pd.Series(
                arrays["categories"][wrong_mask]
            ).value_counts()
            top_wrong = (
                str(wrong_predictions.index[0])
                if len(wrong_predictions) > 0
                else None
            )
            per_class.append(
                {
                    "attack_category": category,
                    "support": support,
                    "detected": detected,
                    "missed_by_binary": support - detected,
                    "typing_correct": correct,
                    "typing_wrong": detected - correct,
                    "detection_rate": (
                        float(detected / support) if support else None
                    ),
                    "typing_accuracy_on_detected": (
                        float(correct / detected) if detected else None
                    ),
                    "end_to_end_accuracy": (
                        float(correct / support) if support else None
                    ),
                    "top_wrong_prediction": top_wrong,
                }
            )

        n_true_attacks = int(true_attack_mask.sum())
        n_detected = int(detected_mask.sum())
        n_correct = int(typing_correct.sum())
        wrong_detected = detected_mask & ~typing_correct
        confusion_frame = pd.DataFrame(
            {
                "true_category": true_categories[wrong_detected],
                "predicted_category": arrays["categories"][wrong_detected],
            }
        )
        if len(confusion_frame) > 0:
            top_confusions = (
                confusion_frame.groupby(
                    ["true_category", "predicted_category"]
                )
                .size()
                .reset_index(name="count")
                .sort_values("count", ascending=False)
                .head(15)
                .to_dict(orient="records")
            )
        else:
            top_confusions = []

        evaluation["typing_metrics"] = {
            "n_true_attacks": n_true_attacks,
            "n_detected_by_binary": n_detected,
            "n_typing_correct": n_correct,
            "binary_recall": (
                float(n_detected / n_true_attacks)
                if n_true_attacks
                else None
            ),
            "typing_accuracy_on_detected": (
                float(n_correct / n_detected) if n_detected else None
            ),
            "end_to_end_typing_accuracy": (
                float(n_correct / n_true_attacks)
                if n_true_attacks
                else None
            ),
        }
        evaluation["per_class_typing"] = per_class
        evaluation["top_confusions"] = top_confusions
        return evaluation

    def _get_binary_explainer(self):
        if self._binary_explainer is None:
            self._binary_explainer = shap.TreeExplainer(self.binary_raw)
        return self._binary_explainer

    def _get_multiclass_explainer(self):
        if self._multiclass_explainer is None:
            self._multiclass_explainer = shap.TreeExplainer(
                self.multiclass_raw
            )
        return self._multiclass_explainer

    def _factors_from_values(
        self,
        values: np.ndarray,
        transformed_row: np.ndarray,
        n: int = TOP_FACTORS,
    ) -> list[dict]:
        order = np.argsort(-np.abs(values))[:n]
        factors = []
        for index in order:
            contribution = float(values[index])
            factors.append(
                {
                    "feature": str(self.encoded_feature_names[index]),
                    "contribution": contribution,
                    "direction": (
                        "augmente" if contribution >= 0 else "diminue"
                    ),
                    "feature_value": float(transformed_row[index]),
                }
            )
        return factors

    def _binary_factors(self, transformed, n: int = TOP_FACTORS) -> list[list[dict]]:
        explainer = self._get_binary_explainer()
        explanation = explainer(transformed)
        values = np.asarray(explanation.values)
        if values.ndim == 3:
            values = values[:, :, 1]
        dense = _to_dense(transformed)
        return [
            self._factors_from_values(values[index], dense[index], n)
            for index in range(values.shape[0])
        ]

    def _multiclass_factors(
        self,
        transformed,
        class_index: int,
        n: int = TOP_FACTORS,
    ) -> list[list[dict]]:
        explainer = self._get_multiclass_explainer()
        explanation = explainer(transformed)
        values = np.asarray(explanation.values)
        if values.ndim != 3:
            raise ValueError("SHAP multi-classe attendu en 3 dimensions")
        dense = _to_dense(transformed)
        return [
            self._factors_from_values(
                values[index, :, class_index],
                dense[index],
                n,
            )
            for index in range(values.shape[0])
        ]

    def predict_dataframe(
        self,
        frame: pd.DataFrame,
        max_rows: int | None = DEFAULT_MAX_ROWS,
        explain: bool = True,
        max_explanations: int = DEFAULT_MAX_EXPLANATIONS,
        *,
        audit_input: tuple[str, bytes] | None = None,
    ) -> dict:
        start = time.perf_counter()
        transformed, _ = self._prepare_input(frame)
        arrays = self._score(transformed)
        decisions = self._decisions_frame(arrays)
        alerts = self._sorted_alerts(decisions)
        total_alerts = int(len(alerts))
        if max_rows is not None:
            alerts_view = alerts.head(max(0, int(max_rows))).copy()
        else:
            alerts_view = alerts.copy()

        if explain and max_explanations > 0 and len(alerts_view) > 0:
            explanation_rows = alerts_view.head(
                int(max_explanations)
            )
            indices = explanation_rows["row_index"].to_numpy()
            factors = self._binary_factors(transformed[indices])
            alerts_view["top_factors"] = pd.Series(
                factors,
                index=explanation_rows.index,
            )
        elif len(alerts_view) > 0:
            alerts_view["top_factors"] = [[] for _ in range(len(alerts_view))]

        records = alerts_view.drop(
            columns=["severity_rank"],
            errors="ignore",
        ).to_dict(orient="records")
        evaluation = self._evaluate_labels(frame, arrays)

        result = {
            "model_version": self.metadata["model_version"],
            "input_rows": int(len(frame)),
            "artifact_dir": self.artifact_dir,
            "thresholds": {
                "binary_attack": self.binary_threshold,
                "anomaly_score": self.anomaly_threshold,
                "fpr_budget": float(
                    self.metadata["thresholds"]["fpr_budget"]
                ),
            },
            "summary": self._summary(arrays),
            "total_alerts": total_alerts,
            "returned_alerts": int(len(records)),
            "alerts": records,
            "labels_available": evaluation is not None,
            "evaluation": evaluation,
            "explanation_note": (
                "SHAP est calculé sur le XGBoost brut; les probabilités "
                "affichées sont calibrées."
            ),
        }
        result = _json_safe(result)
        if audit_input is not None:
            from src.decisions import record
            result["analysis_id"] = record(
                *audit_input, result, decisions, time.perf_counter() - start
            )
        return result

    def explain_flow(self, frame: pd.DataFrame, row_index: int) -> dict:
        if row_index < 0 or row_index >= len(frame):
            raise ValueError("row_index hors des flux fournis")
        subset = frame.iloc[[row_index]]
        transformed, model_input = self._prepare_input(subset)
        arrays = self._score(transformed)

        binary_factors = self._binary_factors(transformed)[0]
        category_factors = []
        category = str(arrays["categories"][0])
        if arrays["is_alert"][0] and category in self.attack_classes:
            class_index = self.attack_classes.index(category)
            category_factors = self._multiclass_factors(
                transformed,
                class_index,
            )[0]

        flow = {
            column: _python_scalar(model_input.iloc[0][column])
            for column in self.feature_columns
        }
        return _json_safe(
            {
                "row_index": int(row_index),
                "alert_id": f"XDR-{row_index + 1:06d}",
                "flow": flow,
                "predicted_class": (
                    "Attaque" if arrays["is_attack"][0] else "Normal"
                ),
                "attack_probability": float(
                    arrays["binary_probabilities"][0]
                ),
                "attack_category": category,
                "category_probability": float(
                    arrays["category_probabilities"][0]
                ),
                "anomaly_score": float(arrays["anomaly_scores"][0]),
                "anomaly_flag": bool(arrays["anomaly_flags"][0]),
                "severity": str(arrays["severity"][0]),
                "binary_top_factors": binary_factors,
                "category_top_factors": category_factors,
                "explanation_note": (
                    "Contributions SHAP sur le XGBoost brut; "
                    "probabilités calibrées."
                ),
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="S7 : artefacts et inférence Sentinel-XDR AI"
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("build", "info"),
        default="info",
        help="build pour entraîner et sauvegarder, info pour afficher les artefacts",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
    )
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--fpr-budget", type=float, default=FPR_BUDGET)
    args = parser.parse_args()

    if args.command == "build":
        build_artifacts(
            processed_dir=args.processed_dir,
            artifact_dir=args.artifact_dir,
            random_state=args.random_state,
            fpr_budget=args.fpr_budget,
        )
        return

    engine = SentinelXDR(args.artifact_dir)
    print(json.dumps(engine.model_info(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
