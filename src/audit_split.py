"""Audit et préparation du dataset UNSW-NB15 pour Sentinel-XDR AI (S1/S2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "archive"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

TARGET_BINARY = "label"
TARGET_MULTI = "attack_cat"
ID_COL = "id"

ATTACK_CLASSES = [
    "Normal",
    "Generic",
    "Exploits",
    "Fuzzers",
    "DoS",
    "Reconnaissance",
    "Analysis",
    "Backdoor",
    "Shellcode",
    "Worms",
]


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Retourne les colonnes utilisables comme features (sans cibles ni id)."""
    excluded = {TARGET_BINARY, TARGET_MULTI, ID_COL}
    return [column for column in df.columns if column not in excluded]


def load_raw(data_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge les splits officiels train et test au format Parquet."""
    train = pd.read_parquet(Path(data_dir) / "UNSW_NB15_training-set.parquet")
    test = pd.read_parquet(Path(data_dir) / "UNSW_NB15_testing-set.parquet")
    return train, test


def _count_infinite(df: pd.DataFrame) -> dict[str, int]:
    numeric = df.select_dtypes(include=[np.number])
    infinite = np.isinf(numeric)
    return {
        column: int(infinite[column].sum())
        for column in numeric.columns
        if infinite[column].any()
    }


def _ambiguous_groups(df: pd.DataFrame) -> dict[str, int]:
    features = get_feature_columns(df)
    grouped = df.groupby(features, observed=True, dropna=False).agg(
        n_labels=(TARGET_BINARY, "nunique"),
        n_categories=(TARGET_MULTI, "nunique"),
        n_rows=(TARGET_BINARY, "size"),
    )
    binary_conflicts = grouped[grouped["n_labels"] > 1]
    multi_conflicts = grouped[grouped["n_categories"] > 1]
    return {
        "binary_conflict_groups": int(len(binary_conflicts)),
        "binary_conflict_rows": int(binary_conflicts["n_rows"].sum()),
        "multiclass_conflict_groups": int(len(multi_conflicts)),
        "multiclass_conflict_rows": int(multi_conflicts["n_rows"].sum()),
    }


def _distribution(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts(dropna=False).items()}


def audit_dataframe(df: pd.DataFrame, name: str) -> dict:
    """Produit un rapport d'audit sérialisable pour un DataFrame."""
    features = get_feature_columns(df)
    report = {
        "name": name,
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": list(df.columns),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missing": {
            column: int(count) for column, count in df.isna().sum().items() if count > 0
        },
        "infinite": _count_infinite(df),
        "duplicates_exact": int(df.duplicated().sum()),
        "duplicates_features_only": int(df.duplicated(subset=features).sum()),
        "label_distribution": _distribution(df[TARGET_BINARY]),
        "attack_cat_distribution": _distribution(df[TARGET_MULTI]),
        "categorical_cardinality": {
            column: int(df[column].nunique())
            for column in df.select_dtypes(exclude=[np.number]).columns
        },
    }
    report.update(_ambiguous_groups(df))
    return report


def _compact_categories(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for column in result.select_dtypes(include="category").columns:
        result[column] = result[column].cat.remove_unused_categories()
    return result


def clean_split(
    df: pd.DataFrame,
    drop_binary_conflicts: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Nettoie un split : id, inf, doublons exacts et conflits binaires si demandé."""
    result = df.copy()
    rows_before = len(result)

    removed_id = int(ID_COL in result.columns)
    if removed_id:
        result = result.drop(columns=[ID_COL])

    numeric = result.select_dtypes(include=[np.number])
    infinite_mask = np.isinf(numeric)
    infinite_values = int(infinite_mask.sum().sum())
    infinite_rows = int(infinite_mask.any(axis=1).sum())
    result = result.replace([np.inf, -np.inf], np.nan)

    rows_before_dedup = len(result)
    result = result.drop_duplicates().reset_index(drop=True)
    removed_duplicates = rows_before_dedup - len(result)

    removed_binary_conflicts = 0
    if drop_binary_conflicts:
        features = get_feature_columns(result)
        counts = result.groupby(
            features, observed=True, dropna=False
        )[TARGET_BINARY].nunique()
        conflicting_keys = counts[counts > 1].index.to_frame(index=False)
        rows_before_conflicts = len(result)
        result = result.merge(
            conflicting_keys, on=features, how="left", indicator=True
        )
        result = (
            result[result["_merge"] == "left_only"]
            .drop(columns="_merge")
            .reset_index(drop=True)
        )
        removed_binary_conflicts = rows_before_conflicts - len(result)

    result = _compact_categories(result)

    return result, {
        "rows_before": int(rows_before),
        "rows_after": int(len(result)),
        "removed_id_column": removed_id,
        "infinite_values_replaced": infinite_values,
        "infinite_rows_replaced": infinite_rows,
        "removed_duplicates": int(removed_duplicates),
        "removed_binary_conflicts": int(removed_binary_conflicts),
    }


def _feature_keys(df: pd.DataFrame) -> pd.DataFrame:
    features = get_feature_columns(df)
    keys = df[features].copy()
    for column in keys.select_dtypes(exclude=[np.number]).columns:
        keys[column] = keys[column].astype(str)
    return keys


def remove_test_overlap(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    """Retire du test les lignes dont les features existent déjà dans le train."""
    train_keys = _feature_keys(train).drop_duplicates().assign(_in_train=1)
    test_keys = _feature_keys(test).reset_index().rename(columns={"index": "_row"})
    merged = test_keys.merge(train_keys, on=list(train_keys.columns[:-1]), how="left")
    kept_rows = merged.loc[merged["_in_train"].isna(), "_row"].to_numpy()
    cleaned_test = test.loc[kept_rows].reset_index(drop=True)
    return _compact_categories(cleaned_test), int(len(test) - len(cleaned_test))


def split_train_validation(
    train: pd.DataFrame,
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split stratifié par classe et groupé par empreinte de features."""
    features = get_feature_columns(train)
    groups = train.groupby(
        features, observed=True, dropna=False
    ).ngroup().to_numpy()
    n_splits = max(2, int(round(1 / val_size)))
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    train_index, val_index = next(
        splitter.split(train, y=train[TARGET_MULTI], groups=groups)
    )
    return (
        _compact_categories(train.iloc[train_index].reset_index(drop=True)),
        _compact_categories(train.iloc[val_index].reset_index(drop=True)),
    )


def run(
    data_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    report_dir: Path = REPORT_DIR,
    val_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Exécute l'audit, le nettoyage, le split et sauvegarde les artefacts."""
    train_raw, test_raw = load_raw(data_dir)

    report: dict = {
        "config": {
            "val_size": val_size,
            "random_state": random_state,
            "split_strategy": "StratifiedGroupKFold sur les features",
            "attack_classes": ATTACK_CLASSES,
        },
        "raw": {
            "train": audit_dataframe(train_raw, "train_raw"),
            "test": audit_dataframe(test_raw, "test_raw"),
        },
    }

    train_clean, train_cleaning = clean_split(
        train_raw, drop_binary_conflicts=True
    )
    test_clean, test_cleaning = clean_split(
        test_raw, drop_binary_conflicts=False
    )
    test_clean, removed_overlap = remove_test_overlap(train_clean, test_clean)

    train_part, val_part = split_train_validation(
        train_clean, val_size=val_size, random_state=random_state
    )

    report["cleaning"] = {
        "train": train_cleaning,
        "test": test_cleaning,
        "test_train_overlap_removed": removed_overlap,
    }
    report["final"] = {
        "train": audit_dataframe(train_part, "train"),
        "val": audit_dataframe(val_part, "val"),
        "test": audit_dataframe(test_clean, "test"),
    }

    processed_dir = Path(processed_dir)
    report_dir = Path(report_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    train_part.to_parquet(processed_dir / "train.parquet", index=False)
    val_part.to_parquet(processed_dir / "val.parquet", index=False)
    test_clean.to_parquet(processed_dir / "test.parquet", index=False)

    report_path = report_dir / "audit_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print("=== UNSW-NB15 : audit et préparation ===")
    print(
        f"Brut      : train={len(train_raw):,} | test={len(test_raw):,}"
    )
    print(
        f"Doublons  : train={train_cleaning['removed_duplicates']:,} | "
        f"test={test_cleaning['removed_duplicates']:,}"
    )
    print(
        f"Conflits  : {train_cleaning['removed_binary_conflicts']:,} lignes "
        "binaires ambiguës retirées du train"
    )
    print(
        f"Fuite     : {removed_overlap:,} lignes de test dupliquées dans le train retirées"
    )
    print(
        f"Final     : train={len(train_part):,} | val={len(val_part):,} | "
        f"test={len(test_clean):,}"
    )
    print(
        "Classes   : "
        + ", ".join(
            f"{label}={count:,}"
            for label, count in train_part[TARGET_MULTI]
            .value_counts()
            .reindex(ATTACK_CLASSES)
            .items()
        )
    )
    print(f"Rapport   : {report_path}")
    print(f"Données   : {processed_dir}")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit et split UNSW-NB15")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    run(
        data_dir=args.data_dir,
        processed_dir=args.processed_dir,
        report_dir=args.report_dir,
        val_size=args.val_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
