"""Threshold tie scoring at the measured settings of the two review networks, with ties removed by the score itself.
review_tolerance.py uses the mean-field approximation; this script simulates the rule in the model.

Usage: python review_pruning.py INDEX      (0 YelpChi, 1 Amazon) writes review_pruning_INDEX.json
"""
import json, sys
import numpy as np
from scipy.stats import norm
from corrections import roc_ec
from finite_mixture import error, pruned_error
from review_tolerance import NETS, exact_ratio

i = int(sys.argv[1]); N = NETS[i]; c, D, r, d, p = (N[k] for k in ("c", "D", "r", "d", "rho_hat"))
rng = np.random.default_rng(10 + i); rows = []
for e_w in (.1, .2, .3, .4, .5, .6, .7, .8):
    e_c = roc_ec(e_w, r, d); reps = [pruned_error(p, c, D, r, d, e_w, 10000, rng)[0] for _ in range(4)]
    rows.append(dict(e_w=e_w, e_c=e_c, sim_error=float(np.mean(reps)), sim_se=float(np.std(reps, ddof=1) / 2),
                     mean_field_error=float(norm.cdf(-exact_ratio(p, c, D, r, e_w, e_c) * r / 2))))
    print(N["dataset"], {k: round(v, 4) for k, v in rows[-1].items()}, flush=True)
json.dump(dict(dataset=N["dataset"], rho_hat=p, own_attributes=float(norm.cdf(-r / 2)), unpruned=error(p, c * p, D, D, r), rows=rows),
          open(f"review_pruning_{i}.json", "w"), indent=1)
