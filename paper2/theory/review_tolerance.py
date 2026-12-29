"""
Tolerance of threshold tie scoring on the two review networks, at the attribute
separation r calibrated from the held-out balanced error of a linear discriminant
(YelpChi 1.05, Amazon 2.61; review_r.py, separate threshold) rather than from the moments (1.17, 2.85).
Amazon is restricted to its labelled accounts.

Reports the noise-dominated criterion and the exact one, which keeps the mixture
variance rho(1-rho) r^2. Inputs come from real_data.py (c, D, rho) and review_r.py (r).

Run with: python review_tolerance.py
"""
import json
import numpy as np
from scipy.optimize import minimize_scalar
from corrections import best_hard, lowest_crossing, roc_ec, tolerance_hard

NETS = [dict(dataset="YelpChi homo", c=0.16999770858263105, D=158, r=1.05, d=32,
             rho_hat=0.805287599753901),
        dict(dataset="Amazon homo", c=0.10501407009465337, D=112, r=2.61, d=25,
             rho_hat=0.862473967694569)]


def exact_ratio(rho, c, D, r, e_w, e_c):
    """SNR_agg / SNR_raw after hard thresholding, mixture variance included."""
    kw, kc, eta = 1 - e_w, 1 - e_c, c * rho
    nB, nH = (1 - rho) * kw + rho * kc, (1 - eta) * kw + eta * kc
    if min(nB, nH) <= 0:
        return 0.0
    p, q = rho * kc / nB, eta * kc / nH
    sB = np.sqrt((1 + p * (1 - p) * r * r) / (D * nB))
    sH = np.sqrt((1 + q * (1 - q) * r * r) / (D * nH))
    return 2 * abs(1 - p - q) / (sB + sH)


def exact_tol(c, D, r, e_w, e_c):
    return lowest_crossing(lambda x: exact_ratio(x, c, D, r, e_w, e_c) - 1.0)


def main():
    out = []
    for n in NETS:
        c, D, r, d = n["c"], n["D"], n["r"], n["d"]

        def neg(z):
            e_w = 1 / (1 + np.exp(-z))
            return -exact_tol(c, D, r, e_w, roc_ec(e_w, r, d))
        grid = np.linspace(-15, 6, 43)
        z0 = grid[int(np.argmin([neg(z) for z in grid]))]
        opt = minimize_scalar(neg, bounds=(z0 - .5, z0 + .5), method="bounded")
        row = dict(n, mixture_term=n["rho_hat"] * (1 - n["rho_hat"]) * r * r,
                   noise_dom_unpruned=float(tolerance_hard(c, D, 0., 0.)),
                   noise_dom_pruned=best_hard(c, D, r, d)["tolerance"],
                   exact_unpruned=float(exact_tol(c, D, r, 0., 0.)),
                   exact_pruned=float(-opt.fun))
        out.append(row)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    with open("review_tolerance_results.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
