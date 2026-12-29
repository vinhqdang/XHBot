"""Threshold tie scoring on the two review networks, with ties removed by the score itself.
review_tolerance.py uses the mean-field approximation; this script simulates the rule in the model
  equal       D_B = D_H = D (median degree of fraud accounts) and eta = c rho, the assumptions of the approximation
  compatible  D_B = D, D_H from the measured ratio of mean degrees, and eta = c (D_B / D_H) rho
  accounts    with the observed degree and composition of every account, as in the account-level error for MGTAB
Attributes are drawn from the model in all cases. The classification threshold and the fraction pruned are chosen on one set
of draws, and errors are measured on an independent set.

Usage: python review_pruning.py INDEX SPEC --dir FOLDER   (0 YelpChi, 1 Amazon) writes review_pruning_INDEX_SPEC.json
"""
import argparse, json, os
import numpy as np
from scipy.stats import chi2, norm
from corrections import roc_ec
from directed_degree import account_error
from finite_mixture import choose_threshold, error, fixed_error, pruned_draws
from real_data import load_mat
from review_tolerance import NETS, exact_ratio


def account_average(sign, deg, cross, r, d, cut, rng):
    """Average over surviving alters for readers of class sign with deg alters, cross of them from the other class."""
    n = len(deg); o = np.repeat(np.arange(n), deg); start = np.repeat(np.cumsum(deg) - deg, deg)
    x = sign * r / 2 + rng.normal(size=n); z2 = rng.chisquare(d - 1, size=n)
    a = sign * r / 2 * np.where(np.arange(len(o)) - start < cross[o], -1, 1) + rng.normal(size=len(o))
    keep = (a - x[o]) ** 2 + rng.noncentral_chisquare(d - 1, z2[o]) <= cut
    k = np.bincount(o[keep], minlength=n); s = np.bincount(o[keep], weights=a[keep], minlength=n)
    return np.where(k > 0, s / np.maximum(k, 1), x)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("index", type=int); ap.add_argument("spec", choices=["equal", "compatible", "accounts"]); ap.add_argument("--dir", required=True); a = ap.parse_args()
    i = a.index; N = NETS[i]; c, D, r, d, p = (N[k] for k in ("c", "D", "r", "d", "rho_hat"))
    k = (0, 3305)[i]                                       # unlabelled Amazon accounts are left out
    _, y, R = load_mat(os.path.join(a.dir, ("YelpChi.mat", "Amazon.mat")[i]), ["homo"])
    A = R["homo"].tocsr()[k:, k:]; y = y[k:]; A.setdiag(0); A.eliminate_zeros(); A.data[:] = 1
    deg = np.asarray(A.sum(1)).ravel().astype(int); fraud = np.asarray(A @ y).ravel().astype(int)
    B, H = np.flatnonzero((y == 1) & (deg > 0)), np.flatnonzero((y == 0) & (deg > 0)); cross = np.where(y == 1, deg - fraud, fraud)
    DH = round(D * deg[y == 0].mean() / deg[y == 1].mean()); spec = dict(equal=(c * p, D), compatible=(c * D / DH * p, DH))
    rng = np.random.default_rng(10 + i); q = 1 - 2 * cross / np.maximum(deg, 1)
    def draws(name, e_w, n=20000):
        if name != "accounts":
            v = pruned_draws(p, spec[name][0], D, spec[name][1], r, d, e_w, n, rng); return v[0][0], v[1][0]
        m = [rng.choice(g, n) for g in (B, H)]
        return tuple(account_average(s, deg[g], cross[g], r, d, 2 * chi2.isf(e_w, d), rng) for s, g in zip((1, -1), m))
    res = dict(dataset=N["dataset"], rho_hat=p, c=c, D_B=D, r=r, own_attributes=float(norm.cdf(-r / 2)))
    for name in (a.spec,):
        if name == "accounts":
            out = dict(unpruned=account_error(q[B] * r / 2, deg[B], -q[H] * r / 2, deg[H], r))
        else:
            eta, D2 = spec[name]; out = dict(eta=eta, D_H=D2, unpruned=error(p, eta, D, D2, r))
        out["rows"] = []
        for e_w in (.01, .02, .05, .1, .2, .3, .4, .5, .6, .7, .8):
            e_c = roc_ec(e_w, r, d); t, flip, sel = choose_threshold(*draws(name, e_w), r)
            out["rows"].append(dict(e_w=e_w, e_c=e_c, threshold=float(t), flip=bool(flip), selection=sel))
            if name == "equal": out["rows"][-1]["mean_field"] = float(norm.cdf(-exact_ratio(p, c, D, r, e_w, e_c) * r / 2))
        b = min(out["rows"], key=lambda v: v["selection"])
        test = [fixed_error(*draws(name, b["e_w"]), b["threshold"], b["flip"]) for _ in range(5)]
        out.update(best_e_w=b["e_w"], test=float(np.mean(test)), test_se=float(np.std(test, ddof=1) / 5 ** .5)); res[name] = out
        print(N["dataset"], name, "eta,D_H", spec.get(name), "own", round(res["own_attributes"], 4), "unpruned", round(out["unpruned"], 4),
              "pruned", round(out["test"], 4), "+-", round(out["test_se"], 4), "at", b["e_w"], [round(v["selection"], 3) for v in out["rows"]], flush=True)
    json.dump(res, open(f"review_pruning_{i}_{a.spec}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
