"""Évalue les décisions de la version déployée, sans réajuster les seuils."""
import json

import pandas as pd

from src.inference import SentinelXDR
from src.preprocess import PROCESSED_DIR


def evaluate():
    engine = SentinelXDR()
    report = {"model_version": engine.metadata["model_version"]}
    for split in ("val", "test"):
        frame = pd.read_parquet(PROCESSED_DIR / f"{split}.parquet")
        result = engine.predict_dataframe(frame, max_rows=0, explain=False)
        evaluation = result["evaluation"]
        report[split] = {
            "summary": result["summary"],
            "binary": evaluation["binary_metrics"]["confusion_matrix"],
            "combined": evaluation["alert_metrics"],
        }
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
