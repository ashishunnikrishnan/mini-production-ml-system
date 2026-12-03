"""Batch CLI: python -m src.serving.predict_batch --input in.csv --output out.csv"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from src.data_pipeline import ID_COL
from src.serving.predictor import Predictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("batch")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--chunk-size", type=int, default=50_000)
    a = ap.parse_args(argv)
    try:
        pred = Predictor(a.artifacts)
    except Exception:  # noqa: BLE001
        log.exception("could not load artifacts")
        return 2
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    t0, total, first = time.perf_counter(), 0, True
    for i, chunk in enumerate(pd.read_csv(a.input, chunksize=a.chunk_size)):
        ids = chunk[ID_COL].astype(str) if ID_COL in chunk else pd.Series(chunk.index.astype(str), index=chunk.index)
        out = pred.predict(chunk)
        out.insert(0, ID_COL, ids.values)
        out.to_csv(a.output, mode="w" if first else "a", header=first, index=False)
        first, total = False, total + len(chunk)
        log.info("chunk %d scored: %d rows (model=%s)", i, len(chunk), out["model_used"].iloc[0])
    dt = time.perf_counter() - t0
    log.info("DONE rows=%d seconds=%.2f throughput=%.0f rec/s -> %s", total, dt, total / max(dt, 1e-9), a.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
