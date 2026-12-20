"""API FastAPI du projet Sentinel-XDR AI (S7)."""

from __future__ import annotations

import sqlite3
import time

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile as StarletteUploadFile

from src.audit import audit_log_path, log_event, read_events
from src.inference import (
    ARTIFACT_DIR,
    DEFAULT_MAX_EXPLANATIONS,
    DEFAULT_MAX_ROWS,
    SentinelXDR,
    artifacts_exist,
)

app = FastAPI(
    title="Sentinel-XDR AI API",
    version="0.1.0",
    description=(
        "Inférence XDR sur flux réseau UNSW-NB15 : XGBoost binaire calibré, "
        "XGBoost multi-classe calibré et IsolationForest."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine: SentinelXDR | None = None


@app.middleware("http")
async def audit_requests(request: Request, call_next):
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log_event(
            "api_request",
            method=request.method,
            path=request.url.path,
            status_code=500,
            duration_ms=round((time.perf_counter() - start) * 1000, 2),
            client=request.client.host if request.client else None,
        )
        raise
    log_event(
        "api_request",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        duration_ms=round((time.perf_counter() - start) * 1000, 2),
        client=request.client.host if request.client else None,
    )
    return response


def get_engine() -> SentinelXDR:
    global _engine
    if _engine is None:
        _engine = SentinelXDR()
    return _engine


def _as_int(value, default: int, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(minimum, min(maximum, number))


def _as_bool(value, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in {"0", "false", "no", "non"}


@app.get("/")
def root() -> dict:
    return {
        "name": "Sentinel-XDR AI API",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
        "audit": "/audit",
    }


@app.get("/health")
def health() -> JSONResponse:
    if not artifacts_exist(ARTIFACT_DIR):
        return JSONResponse(
            status_code=503,
            content={
                "status": "missing_artifacts",
                "artifacts_dir": str(ARTIFACT_DIR),
                "hint": "Lancez : python -m src.inference build",
            },
        )
    try:
        engine = get_engine()
    except Exception as error:
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "detail": str(error),
            },
        )

    metadata = engine.metadata
    return JSONResponse(
        content={
            "status": "ok",
            "model_version": metadata["model_version"],
            "created_at": metadata["created_at"],
            "n_features": metadata["n_features"],
            "attack_classes": engine.attack_classes,
            "thresholds": metadata["thresholds"],
            "artifacts_dir": str(ARTIFACT_DIR),
        }
    )


@app.get("/audit")
def audit(limit: int = 50, event: str | None = None) -> dict:
    """Retourne les derniers événements du journal d'audit."""
    limit = max(1, min(500, int(limit)))
    events = read_events(limit=limit, event=event)
    return {
        "log_path": str(audit_log_path()),
        "count": len(events),
        "events": events,
    }


@app.post("/predict")
async def predict(request: Request) -> JSONResponse:
    try:
        engine = get_engine()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    content_type = request.headers.get("content-type", "").lower()
    limit = DEFAULT_MAX_ROWS
    explain = True
    max_explanations = DEFAULT_MAX_EXPLANATIONS
    source_name = "json"

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if not isinstance(upload, StarletteUploadFile):
            raise HTTPException(
                status_code=400,
                detail="Champ 'file' requis au format CSV ou Parquet",
            )
        raw = await upload.read()
        source_name = upload.filename or "upload"
        try:
            frame = engine.read_dataframe(raw, upload.filename)
        except Exception as error:
            raise HTTPException(
                status_code=400,
                detail=f"Lecture du fichier impossible : {error}",
            ) from error
        limit = _as_int(
            form.get("limit"),
            DEFAULT_MAX_ROWS,
            0,
            10000,
        )
        explain = _as_bool(form.get("explain"), True)
        max_explanations = _as_int(
            form.get("max_explanations"),
            DEFAULT_MAX_EXPLANATIONS,
            0,
            200,
        )
    elif "application/json" in content_type:
        try:
            raw = await request.body()
            payload = await request.json()
        except Exception as error:
            raise HTTPException(
                status_code=400,
                detail="JSON invalide",
            ) from error
        if isinstance(payload, list):
            flows = payload
            options = {}
        elif isinstance(payload, dict):
            flows = (
                payload.get("flows")
                or payload.get("records")
                or payload.get("data")
            )
            options = payload
        else:
            raise HTTPException(
                status_code=400,
                detail="JSON attendu : liste de flux ou objet avec 'flows'",
            )
        if not flows:
            raise HTTPException(
                status_code=400,
                detail="Aucun flux fourni dans le JSON",
            )
        try:
            frame = pd.DataFrame(flows)
        except Exception as error:
            raise HTTPException(
                status_code=400,
                detail=f"Flux JSON invalides : {error}",
            ) from error
        limit = _as_int(
            options.get("limit"),
            DEFAULT_MAX_ROWS,
            0,
            10000,
        )
        explain = _as_bool(options.get("explain"), True)
        max_explanations = _as_int(
            options.get("max_explanations"),
            DEFAULT_MAX_EXPLANATIONS,
            0,
            200,
        )
    else:
        raise HTTPException(
            status_code=415,
            detail=(
                "Content-Type non supporté. Utilisez application/json "
                "ou multipart/form-data avec un champ 'file'."
            ),
        )

    start = time.perf_counter()
    try:
        result = engine.predict_dataframe(
            frame,
            max_rows=limit,
            explain=explain,
            max_explanations=max_explanations,
            audit_input=("API", raw),
        )
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=503, detail="Journal indisponible") from error
    except ValueError as error:
        log_event(
            "prediction_error",
            source=source_name,
            detail=str(error),
        )
        raise HTTPException(status_code=400, detail=str(error)) from error
    duration_ms = round((time.perf_counter() - start) * 1000, 2)

    log_event(
        "prediction",
        analysis_id=result["analysis_id"],
        source=source_name,
        model_version=result["model_version"],
        input_rows=result["input_rows"],
        total_alerts=result["total_alerts"],
        returned_alerts=result["returned_alerts"],
        n_attacks=result["summary"]["n_attacks"],
        n_anomalies=result["summary"]["n_anomalies"],
        labels_available=result["labels_available"],
        thresholds=result["thresholds"],
        explain=explain,
        max_explanations=max_explanations,
        limit=limit,
        duration_ms=duration_ms,
    )

    return JSONResponse(content=result)
