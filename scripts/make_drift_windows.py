"""Create drift-check inputs.
 data/recent_window.csv   = temporal TEST split  (real later-in-time data vs. train reference)
 data/drift_simulated.csv = test split with an injected incident (Amount x3, V1 +1.5, V4 x1.5)"""
import argparse
from src.data_pipeline import load_data, temporal_split

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/creditcard.csv"); a = ap.parse_args()
_, _, test = temporal_split(load_data(a.data))
test.to_csv("data/recent_window.csv", index=False)
sim = test.copy(); sim["Amount"] *= 3; sim["V1"] += 1.5; sim["V4"] *= 1.5
sim.to_csv("data/drift_simulated.csv", index=False)
print("wrote data/recent_window.csv and data/drift_simulated.csv")
