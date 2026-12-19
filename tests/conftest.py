"""Fixtures partagées pour les tests S8."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault(
    "SENTINEL_AUDIT_LOG",
    str(Path(tempfile.gettempdir()) / "sentinel_xdr_pytest_audit.jsonl"),
)

from src.inference import SentinelXDR

DEMO_PATH = PROJECT_ROOT / "data" / "demo_unseen_sample.parquet"


@pytest.fixture(scope="session")
def engine() -> SentinelXDR:
    return SentinelXDR()


@pytest.fixture(scope="session")
def demo_frame() -> pd.DataFrame:
    return pd.read_parquet(DEMO_PATH)


@pytest.fixture(scope="session")
def demo_result(engine: SentinelXDR, demo_frame: pd.DataFrame) -> dict:
    return engine.predict_dataframe(
        demo_frame,
        max_rows=20,
        explain=True,
        max_explanations=3,
    )
