"""Pydantic input/output schemas. Malformed payloads are rejected with HTTP 422."""
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

V_FIELDS = {f"V{i}": (Optional[float], Field(default=None, allow_inf_nan=False)) for i in range(1, 29)}

# V1..V28 are optional (missing -> median-imputed, flagged in response); Amount and txn_id are required.
Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid"),
    txn_id=(str, Field(..., min_length=1, max_length=64)),
    Amount=(float, Field(..., ge=0, le=1e7, allow_inf_nan=False)),
    **V_FIELDS,
)


class PredictionResponse(BaseModel):
    txn_id: str
    fraud_score: float
    is_fraud: bool
    threshold: float
    model_used: str  # primary | baseline | prior (degraded)
    n_missing_features: int
    latency_ms: float
