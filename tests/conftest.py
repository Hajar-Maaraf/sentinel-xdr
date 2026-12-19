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

SAMPLE_PATH = PROJECT_ROOT / "data" / "sample_flows.parquet"


@pytest.fixture(scope="session")
def engine() -> SentinelXDR:
    return SentinelXDR()


@pytest.fixture(scope="session")
def sample_frame() -> pd.DataFrame:
    return pd.read_parquet(SAMPLE_PATH)


@pytest.fixture(scope="session")
def sample_result(engine: SentinelXDR, sample_frame: pd.DataFrame) -> dict:
    return engine.predict_dataframe(
        sample_frame,
        max_rows=20,
        explain=True,
        max_explanations=3,
    )
