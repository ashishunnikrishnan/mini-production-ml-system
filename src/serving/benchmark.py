"""Empirical profiling.
  API  :  python -m src.serving.benchmark api --url http://127.0.0.1:8000 --data data/creditcard.csv -n 2000
  Batch:  python -m src.serving.benchmark batch --data data/creditcard.csv
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.data_pipeline import V_COLS, load_data, temporal_split


def payloads(df, n):
    rows = df.sample(n, replace=True, random_state=0)
    return [{"txn_id": str(r.txn_id), "Amount": float(r.Amount), **{c: float(getattr(r, c)) for c in V_COLS}}
            for r in rows.itertuples()]


def pct(lat):
    return {f"p{q}_ms": round(float(np.percentile(lat, q)), 3) for q in (50, 95, 99)} | {
        "mean_ms": round(float(np.mean(lat)), 3), "max_ms": round(float(np.max(lat)), 3)}


def bench_api(a, df):
    import httpx
    ps = payloads(df, a.n)
    out = {}
    with httpx.Client(base_url=a.url, timeout=10) as c:
        for p in ps[:50]:  # warm-up
            c.post("/predict", json=p)
        lat, errs = [], 0
        for p in ps:
            t = time.perf_counter()
            r = c.post("/predict", json=p)
            lat.append((time.perf_counter() - t) * 1000)
            errs += r.status_code != 200
        out["sequential"] = {**pct(lat), "n": len(lat), "errors": errs}

    # ONE shared client (httpx.Client is thread-safe) so connection/SSL setup is not part of the measurement
    with httpx.Client(base_url=a.url, timeout=30,
                      limits=httpx.Limits(max_connections=a.concurrency * 2)) as shared:
        def one(p):
            t = time.perf_counter(); r = shared.post("/predict", json=p)
            return (time.perf_counter() - t) * 1000, r.status_code

        t0 = time.perf_counter()
        with ThreadPoolExecutor(a.concurrency) as ex:
            res = list(ex.map(one, ps[: a.n]))
        wall = time.perf_counter() - t0
    out[f"concurrent_{a.concurrency}"] = {**pct([r[0] for r in res]), "n": len(res),
                                          "errors": sum(r[1] != 200 for r in res),
                                          "requests_per_sec": round(len(res) / wall, 1)}
    return out


def bench_batch(a, df):
    from src.serving.predictor import Predictor
    pred = Predictor(a.artifacts)
    pred.predict(df.head(1000))  # warm-up
    out = {}
    for size in (1, 100, 1000, 10_000, 50_000):
        d = df.sample(size, replace=True, random_state=0)
        reps = 200 if size == 1 else 5
        times = []
        for _ in range(reps):
            t = time.perf_counter(); pred.predict(d); times.append(time.perf_counter() - t)
        out[f"batch_{size}"] = {"median_sec": round(float(np.median(times)), 4),
                                "records_per_sec": round(size / float(np.median(times)), 0)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["api", "batch"])
    ap.add_argument("--data", default="data/creditcard.csv")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("-n", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    _, _, test = temporal_split(load_data(a.data))
    res = bench_api(a, test) if a.mode == "api" else bench_batch(a, test)
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/benchmark_{a.mode}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
