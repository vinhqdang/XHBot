"""Attribute separation r on the review networks, from held-out balanced error of a least-squares linear score.
Three ways to choose the threshold: on the fitting part (70/30 split), on the evaluation part (70/30), and on a separate
15% as for MGTAB (70/15/15). Twelve random splits each.

Usage: python review_r.py --dir FOLDER      (YelpChi.mat and Amazon.mat of CARE-GNN) writes review_r.json
"""
import argparse, json, os
import numpy as np
from scipy.stats import norm
import mgtab
from real_data import load_mat


def r_train_threshold(X, y, seed):
    n = len(y); idx = np.random.default_rng(seed).permutation(n); tr, te = idx[:int(.7 * n)], idx[int(.7 * n):]
    Xs = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-9)
    w = np.linalg.pinv(np.c_[Xs[tr], np.ones(len(tr))]) @ (2 * y[tr] - 1); s = np.c_[Xs, np.ones(n)] @ w
    err = lambda i, t: .5 * ((s[i][y[i] == 1] <= t).mean() + (s[i][y[i] == 0] > t).mean())
    t = min(np.quantile(s[tr], np.linspace(.001, .999, 999)), key=lambda t: err(tr, t))
    return float(-2 * norm.ppf(err(te, t)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); a = ap.parse_args(); out = {}
    for f in ("YelpChi", "Amazon"):
        X, y, _ = load_mat(os.path.join(a.dir, f + ".mat"), [])
        # the first 3305 Amazon accounts carry no label in the release
        for tag, k in ((f, 0),) + (((f + " labelled", 3305),) if f == "Amazon" else ()):
            Z, v = X[k:], y[k:]
            q = {"train": [r_train_threshold(Z, v, s) for s in range(12)],
                 "evaluation": [mgtab.calibrated_r(Z, v, s)[0] for s in range(12)],
                 "separate": [mgtab.calibrated_r_heldout(Z, v, s)[0] for s in range(12)]}
            out[tag] = dict(n=len(v), c=float(v.sum() / (v == 0).sum()), **{m: dict(r=x, mean=float(np.mean(x)), sd=float(np.std(x, ddof=1))) for m, x in q.items()})
            print(tag, len(v), {m: (round(np.mean(x), 3), round(np.std(x, ddof=1), 3), round(x[0], 3)) for m, x in q.items()}, flush=True)
    json.dump(out, open("review_r.json", "w"), indent=1)
