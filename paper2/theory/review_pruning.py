"""Threshold tie scoring at the measured settings of the two review networks, with ties removed by the score itself.
review_tolerance.py uses the mean-field approximation; this script simulates the rule in the model, once with equal
degrees and eta = c rho, and once with the measured eta and the measured ratio of mean degrees.

Usage: python review_pruning.py INDEX      (0 YelpChi, 1 Amazon) writes review_pruning_INDEX.json
"""
import json, sys
import numpy as np
from scipy.stats import norm
from corrections import roc_ec
from finite_mixture import error, pruned_error
from review_tolerance import NETS, exact_ratio

i = int(sys.argv[1]); N = NETS[i]; c, D, r, d, p = (N[k] for k in ("c", "D", "r", "d", "rho_hat"))
homo = json.load(open("real_data_results.json"))[i]["relations"][0]; assert homo["relation"] == "homo"
rng = np.random.default_rng(10 + i); res = dict(dataset=N["dataset"], rho_hat=p, own_attributes=float(norm.cdf(-r / 2)))
for name, eta, DH in (("equal", c * p, D), ("measured", homo["eta_mean"], round(D / homo["deg_ratio"]))):
    rows = []
    for e_w in (.1, .2, .3, .4, .5, .6, .7, .8):
        e_c = roc_ec(e_w, r, d); reps = [pruned_error(p, c, D, r, d, e_w, 10000, rng, eta, DH)[0] for _ in range(4)]
        rows.append(dict(e_w=e_w, e_c=e_c, sim_error=float(np.mean(reps)), sim_se=float(np.std(reps, ddof=1) / 2)))
        if name == "equal": rows[-1]["mean_field_error"] = float(norm.cdf(-exact_ratio(p, c, D, r, e_w, e_c) * r / 2))
        print(N["dataset"], name, {k: round(v, 4) for k, v in rows[-1].items()}, flush=True)
    res[name] = dict(eta=eta, D_B=D, D_H=DH, unpruned=error(p, eta, D, DH, r), rows=rows)
    print(N["dataset"], name, "unpruned", round(res[name]["unpruned"], 4), "own", round(res["own_attributes"], 4), flush=True)
json.dump(res, open(f"review_pruning_{i}.json", "w"), indent=1)
