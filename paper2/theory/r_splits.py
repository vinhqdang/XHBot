"""Calibrated attribute separation r on MGTAB over twelve random 70/15/15 splits (fit, threshold, error), and the
range of the largest SNR ratio (exact criterion, eta = c*rho) over the resulting r values.

Usage: python r_splits.py --npz /path/to/mgtab.npz
"""
import argparse, json
import numpy as np
import mgtab

ap = argparse.ArgumentParser(); ap.add_argument("--npz", required=True)
ap.add_argument("--out", default="r_splits.json"); a = ap.parse_args()
d = np.load(a.npz); X, y = d["X"], d["label_bot"]
rs = [mgtab.calibrated_r_heldout(X, y, s) for s in range(12)]
r = np.array([v for v, _ in rs]); c = float(y.sum() / (y == 0).sum())
stats = [mgtab.per_relation(mgtab.undirected(d["edge_index"], d["edge_type"] == t), y) for t in range(7)]
top = [max(float(mgtab.snr_ratio(s["rho_mean"], c, s["D_median_bot"], v)) for s in stats) for v in r]
out = dict(r=r.tolist(), balanced_error=[e for _, e in rs], mean=float(r.mean()),
           sd=float(r.std(ddof=1)), range=float(np.ptp(r)),
           largest_snr_ratio_min=min(top), largest_snr_ratio_max=max(top))
json.dump(out, open(a.out, "w"), indent=2); print(out)
