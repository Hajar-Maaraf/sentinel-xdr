"""Prétraitement UNSW-NB15 avec scikit-learn pour Sentinel-XDR AI (S2)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TARGET_BINARY = "label"
TARGET_MULTI = "attack_cat"
TARGETS = (TARGET_BINARY, TARGET_MULTI)
ID_COL = "id"


def load_processed(processed_dir: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Charge les splits nettoyés produits par src.audit_split."""
    processed_dir = Path(processed_dir)
    paths = {name: processed_dir / f"{name}.parquet" for name in ("train", "val", "test")}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Splits absents. Lancez d'abord : python -m src.audit_split\n"
            + "\n".join(missing)
        )
    return {name: pd.read_parquet(path) for name, path in paths.items()}


def split_xy(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Sépare X et y en excluant systématiquement les deux cibles et id."""
    if target not in TARGETS:
        raise ValueError(f"target doit être parmi {TARGETS}, reçu : {target}")
    drop_columns = [column for column in (*TARGETS, ID_COL) if column in df.columns]
    X = df.drop(columns=drop_columns)
    y = df[target]
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Construit l'imputation + encodage + standardisation des features."""
    numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def compute_class_weights(y: pd.Series) -> dict:
    """Calcule des poids équilibrés pour les modèles sklearn."""
    counts = y.value_counts()
    n_classes = len(counts)
    n_samples = len(y)
    return {
        label: float(n_samples / (n_classes * count))
        for label, count in counts.items()
    }


def prepare_data(
    target: str = TARGET_BINARY,
    processed_dir: Path = PROCESSED_DIR,
) -> dict:
    """Fit le prétraitement sur train uniquement, puis transforme val et test."""
    data = load_processed(processed_dir)

    X_train, y_train = split_xy(data["train"], target)
    X_val, y_val = split_xy(data["val"], target)
    X_test, y_test = split_xy(data["test"], target)

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_val = X_val.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    preprocessor = build_preprocessor(X_train)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    return {
        "X_train": X_train_processed,
        "y_train": y_train.reset_index(drop=True),
        "X_val": X_val_processed,
        "y_val": y_val.reset_index(drop=True),
        "X_test": X_test_processed,
        "y_test": y_test.reset_index(drop=True),
        "preprocessor": preprocessor,
        "feature_names": preprocessor.get_feature_names_out(),
        "class_weights": compute_class_weights(y_train),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prétraitement UNSW-NB15")
    parser.add_argument(
        "--target",
        choices=TARGETS,
        default=TARGET_BINARY,
        help="label pour binaire, attack_cat pour multi-classe",
    )
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()

    prepared = prepare_data(target=args.target, processed_dir=args.processed_dir)

    print(f"=== Prétraitement (cible : {args.target}) ===")
    print(
        f"X_train={prepared['X_train'].shape} | "
        f"X_val={prepared['X_val'].shape} | "
        f"X_test={prepared['X_test'].shape}"
    )
    print(f"Features après encodage : {len(prepared['feature_names'])}")
    print(f"Classes train : {prepared['y_train'].value_counts().to_dict()}")
    print(
        "Poids de classes : "
        + ", ".join(
            f"{label}={weight:.3f}"
            for label, weight in prepared["class_weights"].items()
        )
    )


if __name__ == "__main__":
    main()
