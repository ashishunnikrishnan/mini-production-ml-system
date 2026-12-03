"""FastAPI online path.  Run:  uvicorn src.serving.app:app --port 8000"""
from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from src.serving.predictor import Predictor
from src.serving.schemas import PredictionResponse, Transaction

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("api")
STATE = {"predictor": None, "lat": deque(maxlen=2000), "n": 0, "errors": 0, "fallbacks": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["predictor"] = Predictor(os.getenv("ARTIFACTS_DIR", "artifacts"))
    yield


app = FastAPI(title="Fraud Scoring API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    STATE["errors"] += 1
    log.exception("unhandled error")
    return JSONResponse(status_code=500, content={"error": "internal_error"})


@app.get("/health")
def health():
    if STATE["predictor"] is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ok", "threshold": STATE["predictor"].threshold}


@app.get("/metrics")
def metrics():
    lat = np.array(STATE["lat"]) if STATE["lat"] else np.array([0.0])
    return {"requests": STATE["n"], "errors": STATE["errors"], "fallback_responses": STATE["fallbacks"],
            "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
            "p99_ms": float(np.percentile(lat, 99))}


@app.post("/predict", response_model=PredictionResponse)
def predict(txn: Transaction):
    t0 = time.perf_counter()
    row = pd.DataFrame([txn.model_dump()])
    res = STATE["predictor"].predict(row).iloc[0]
    ms = (time.perf_counter() - t0) * 1000
    STATE["n"] += 1
    STATE["lat"].append(ms)
    if res["model_used"] != "primary":
        STATE["fallbacks"] += 1
    log.info(json.dumps({"txn_id": txn.txn_id, "score": round(float(res["fraud_score"]), 5),
                         "model": res["model_used"], "ms": round(ms, 2)}))
    return PredictionResponse(txn_id=txn.txn_id, fraud_score=float(res["fraud_score"]),
                              is_fraud=bool(res["is_fraud"]), threshold=float(res["threshold"]),
                              model_used=res["model_used"], n_missing_features=int(res["n_missing_features"]),
                              latency_ms=round(ms, 3))
