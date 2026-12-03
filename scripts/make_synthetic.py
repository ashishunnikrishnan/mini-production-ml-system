"""Generate a synthetic creditcard-like CSV for DEVELOPMENT/SMOKE TESTS ONLY.
Report numbers must come from the real Kaggle dataset (data/creditcard.csv)."""
import argparse
import numpy as np
import pandas as pd


def make(n=60000, fraud_rate=0.004, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.normal(size=(n, 28))
    shift = np.zeros(28)
    shift[[0, 2, 3, 9, 13, 16]] = [-2.5, -2.0, 1.8, -2.2, -2.5, -1.5]
    X[y == 1] += shift + rng.normal(scale=0.8, size=(int(y.sum()), 28))
    amount = np.round(rng.lognormal(3.2, 1.4, n), 2)
    amount[y == 1] *= rng.choice([0.2, 1, 3], size=int(y.sum()))
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172800, n)).round(0))
    df["Amount"] = amount
    df["Class"] = y
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic.csv")
    ap.add_argument("--n", type=int, default=60000)
    a = ap.parse_args()
    make(a.n).to_csv(a.out, index=False)
    print("wrote", a.out)
