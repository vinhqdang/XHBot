"""Size of the mixture-variance correction to the critical camouflage ratio, its dependence on (D, c, r), and a
Monte-Carlo check of the threshold with unequal class degrees. Writes shift_table.json."""
import json
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

def M(rho, kappa, r, DB, DH):
    v = lambda p: p * (1 - p)
    return .5 * (np.sqrt((1 + v(rho) * r * r) / DB) + np.sqrt((1 + v(kappa * rho) * r * r) / DH))

def star(kappa, r, DB, DH):
    f = lambda p: 1 - (1 + kappa) * p - M(p, kappa, r, DB, DH)
    x = np.linspace(0, min(1, 1 / (1 + kappa)), 4001); s = np.array([f(p) for p in x])
    roots = [brentq(f, x[i], x[i + 1]) for i in range(len(x) - 1) if s[i] > 0 >= s[i + 1] or s[i] <= 0 < s[i + 1]]
    return roots

out = dict(rows=[], multiple_roots=0)
for r in (0.5, 1, 2, 2.24, 3, 4):
    for c in (0.05, 0.111, 0.25, 0.369, 3 / 7, 1):
        for D in (4, 9, 16, 25, 64, 256):
            z = star(c, r, D, D); lim = (1 - D ** -.5) / (1 + c); out["multiple_roots"] += len(z) > 1
            m = M(z[0], c, r, 1, 1)
            out["rows"].append(dict(r=r, c=c, D=D, closed=lim, exact=z[0], shift=1 - z[0] / lim, identity=(m - 1) / (D ** .5 - 1)))
dev = max(abs(q["shift"] - q["identity"]) for q in out["rows"])
print("multiple roots in", out["multiple_roots"], "cells; identity max dev %.1e" % dev)
for r in (1, 2, 3):
    for c in (0.111, 3 / 7, 1):
        print(r, round(c, 3), [f"{q['exact']:.3f} ({100*q['shift']:.1f})" for q in out["rows"] if q["r"] == r and q["c"] == c])
# Monte Carlo with unequal degrees: kappa = c DB / DH
rng = np.random.default_rng(1); r, c, n = 2.0, 3 / 7, 1_000_000; out["mc"] = []
def err(p, DB, DH, k):
    B = r / 2 * (1 - 2 * rng.binomial(DB, p, n) / DB) + rng.normal(size=n) / DB ** .5
    H = -r / 2 * (1 - 2 * rng.binomial(DH, k * p, n) / DH) + rng.normal(size=n) / DH ** .5
    t = np.linspace(-1.5, 1.5, 1501); B.sort(); H.sort()
    return float((.5 * (np.searchsorted(B, t) / n + 1 - np.searchsorted(H, t) / n)).min())
for DB, DH in ((16, 16), (8, 40), (4, 20), (32, 16)):
    k = c * DB / DH; z = star(k, r, DB, DH)[0]; lim = (1 - .5 * (DB ** -.5 + DH ** -.5)) / (1 + k)
    g = np.arange(round(z - .06, 3), z + .1, .02); e = [err(min(p, 1 / (k or 1)), DB, DH, k) - norm.cdf(-r / 2) for p in g]
    i = next(i for i in range(len(e) - 1) if e[i] <= 0 < e[i + 1]); mc = g[i] - e[i] * (g[i + 1] - g[i]) / (e[i + 1] - e[i])
    out["mc"].append(dict(DB=DB, DH=DH, kappa=k, closed=lim, exact=z, simulated=float(mc), equal_degree_formula=(1 - DB ** -.5) / (1 + c)))
    print(out["mc"][-1])
json.dump(out, open("shift_table.json", "w"), indent=1)
