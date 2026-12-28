"""Exact finite-degree error of the best threshold on neighbour averages, and a test of the mean-field
approximation used for pruning.

The projected average of a node with D alters is a binomial mixture of D + 1 Gaussians. Its two distribution
functions are finite sums, so the balanced error of the best threshold, in either orientation, needs no simulation.
 A  error at the settings of the deflation table
 B  crossover with equal and unequal class degrees
 C  crossover when cross-class ties carry a fixed weight a and within-class ties carry weight 1
 D  Monte Carlo of threshold pruning on the score s_uv = |x_u - x_v|^2 itself, ties removed for real

Usage: python finite_mixture.py            writes finite_mixture.json
"""
import json
import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom, chi2, norm
from corrections import roc_ec, tolerance_soft
from review_tolerance import exact_ratio, exact_tol


def error(rho, eta, DB, DH, r, a=1.0, grid=4001):
    """Balanced error of the best threshold; sigma = 1, class means +-r/2, cross-class weight a."""
    t = np.linspace(-r / 2 - 6 / min(DB, DH) ** .5, r / 2 + 6 / min(DB, DH) ** .5, grid)
    def cdf(p, D, sign):
        k = np.arange(D + 1); W = a * k + D - k
        m = sign * r / 2 * (D - k - a * k) / W; s = np.sqrt(a * a * k + D - k) / W
        return binom.pmf(k, D, p) @ norm.cdf((t[None] - m[:, None]) / s[:, None])
    e = .5 * (cdf(rho, DB, 1) + 1 - cdf(eta, DH, -1))
    return float(min(e.min(), (1 - e).min()))


def crossover(kappa, DB, DH, r, a=1.0):
    f = lambda p: error(p, kappa * p, DB, DH, r, a) - norm.cdf(-r / 2)
    x = np.linspace(.02, min(1, 1 / kappa) - 1e-6, 60); v = [f(p) for p in x]
    i = next(i for i in range(len(x)) if v[i] > 0)
    return float(brentq(f, x[i - 1], x[i], xtol=1e-7))


def pruned_error(rho, c, D, r, d, e_w, n, rng, eta=None, DH=None):
    """Draw ego and alters, delete ties with s_uv above the (1 - e_w) quantile of the within-class law, average the
    survivors. A node left without ties uses its own attributes. Also returns the unpruned error on the same draws.
    By default eta = c rho and both classes have D alters."""
    cut = 2 * chi2.isf(e_w, d) if e_w > 0 else np.inf
    out = []
    for p, sign, D_ in ((rho, 1, D), (c * rho if eta is None else eta, -1, DH or D)):
        x1 = sign * r / 2 + rng.normal(size=n)
        a1 = sign * r / 2 * (1 - 2 * (rng.random((n, D_)) < p)) + rng.normal(size=(n, D_))
        # The d - 1 directions without class signal enter the score only. Given the ego's coordinates z there, the
        # squared distances to its alters are independent noncentral chi-square with noncentrality |z|^2.
        z2 = rng.chisquare(d - 1, size=(n, 1))
        s = (a1 - x1[:, None]) ** 2 + rng.noncentral_chisquare(d - 1, z2, size=(n, D_))
        keep = s <= cut; k = keep.sum(1)
        out.append((np.where(k > 0, (a1 * keep).sum(1) / np.maximum(k, 1), x1), a1.mean(1)))
    res = []
    for j in (0, 1):
        B, H = np.sort(out[0][j]), np.sort(out[1][j]); t = np.linspace(-r / 2 - 2, r / 2 + 2, 2001)
        e = .5 * (np.searchsorted(B, t) / n + 1 - np.searchsorted(H, t) / n); res.append(float(min(e.min(), (1 - e).min())))
    return res


def main():
    c, D, r = 3 / 7, 16, 2.0; raw = norm.cdf(-r / 2); out = {}
    s = lambda p: np.sqrt((1 + p * (1 - p) * r * r) / D)
    out["error"] = [dict(rho=p, gaussian=float(norm.cdf(-abs(1 - (1 + c) * p) * r / (s(p) + s(c * p)))),
                         mixture=error(p, c * p, D, D, r)) for p in (0, .1, .2, .3, .4, .5, .6)]
    out["crossover"] = [dict(DB=b, DH=h, mixture=crossover(c * b / h, b, h, r)) for b, h in ((16, 16), (8, 40), (4, 20), (32, 16))]
    out["fixed_weights"] = [dict(e_c=e, mean_field=tolerance_soft(c, D, 1 - e), mixture_low_r=crossover(c, D, D, .2, 1 - e),
                                 mixture_r2=crossover(c, D, D, r, 1 - e)) for e in (0, .25, .5, .75, .9)]
    rng = np.random.default_rng(0); out["threshold_pruning"] = []
    for d in (8, 32):
        for e_w in (0, .05, .2, .5):
            e_c = roc_ec(e_w, r, d) if e_w else 0.0; approx = exact_tol(c, D, r, e_w, e_c)
            x = np.arange(.40, .701, .03); e = [pruned_error(p, c, D, r, d, e_w, 60000, rng) for p in x]
            diff = np.array([v[0] for v in e]) - raw; i = np.flatnonzero(diff > 0)
            sim = None if len(i) == 0 else float(x[0]) if i[0] == 0 else float(np.interp(0, diff[i[0] - 1:i[0] + 1], x[i[0] - 1:i[0] + 1]))
            q = 6  # rho = 0.58
            out["threshold_pruning"].append(dict(d=d, e_w=e_w, e_c=e_c, approx_crossover=float(approx), sim_crossover=sim, rho=float(x[q]),
                approx_error=float(norm.cdf(-exact_ratio(x[q], c, D, r, e_w, e_c) * r / 2)), sim_error=e[q][0], sim_error_unpruned=e[q][1]))
    for k, v in out.items():
        print(k)
        for q in v: print("  ", {a: round(b, 5) if isinstance(b, float) else b for a, b in q.items()})
    json.dump(out, open("finite_mixture.json", "w"), indent=1)


if __name__ == "__main__":
    main()
