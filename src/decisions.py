"""Journal local commun à Streamlit et FastAPI. Aucun flux brut conservé."""
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

import pandas as pd

DEFAULT_DB = Path(__file__).resolve().parents[1] / "var" / "audit.sqlite3"


def _connect():
    path = Path(os.environ.get("SENTINEL_AUDIT_DB", DEFAULT_DB))
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS analyses (
            id TEXT PRIMARY KEY, utc TEXT, source TEXT, sha256 TEXT, modele TEXT,
            seuil_binaire REAL, seuil_anomalie REAL, flux INTEGER,
            alertes INTEGER, duree_ms REAL
        );
        CREATE TABLE IF NOT EXISTS decisions (
            analyse TEXT REFERENCES analyses(id), ligne INTEGER, classe TEXT,
            categorie TEXT, p_attaque REAL, p_categorie REAL, score_anomalie REAL,
            anomalie INTEGER, severite TEXT, alerte INTEGER,
            PRIMARY KEY(analyse, ligne)
        );
    """)
    return db


def record(source, data, result, decisions, elapsed):
    identifier = uuid4().hex
    limits = result["thresholds"]
    fields = ["row_index", "predicted_class", "attack_category",
              "attack_probability", "category_probability", "anomaly_score",
              "anomaly_flag", "severity", "is_alert"]
    with closing(_connect()) as db, db:
        db.execute("INSERT INTO analyses VALUES (?,?,?,?,?,?,?,?,?,?)", (
            identifier, datetime.now(timezone.utc).isoformat(), source,
            sha256(data).hexdigest(), result["model_version"],
            limits["binary_attack"], limits["anomaly_score"],
            result["input_rows"], result["total_alerts"], round(elapsed * 1000, 2),
        ))
        db.executemany("INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?)", (
            (identifier, *row)
            for row in decisions[fields].itertuples(index=False, name=None)
        ))
    return identifier


def recent():
    with closing(_connect()) as db:
        return pd.read_sql_query(
            "SELECT * FROM analyses ORDER BY utc DESC LIMIT 50", db
        )


def details(identifier):
    with closing(_connect()) as db:
        return pd.read_sql_query(
            "SELECT * FROM decisions WHERE analyse=? ORDER BY ligne",
            db, params=(identifier,),
        )
