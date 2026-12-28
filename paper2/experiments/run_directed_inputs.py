"""One linear classifier on own attributes (own), the mean over alters (nbr), or both side by side (cat),
with alters read in one direction only. Same split, fit and scores as run_inputs.py; each view uses the accounts
that have at least one alter in it. Exploratory: written for the revision, after the undirected results.

Usage: python run_directed_inputs.py mgtab.npz out.jsonl view[,view...]   with view = relation:out|in|recip|union
"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "theory"))
import models as M
from directed_degree import views, NAMES
from fit_inputs import fit
torch.set_num_threads(1); torch.set_flush_denormal(True)

data = M.load_population(sys.argv[1]); out = sys.argv[2]; y, n = data["y"], len(data["y"])
for spec in sys.argv[3].split(","):
    rel, v = spec.split(":")  # rel "follow" joins the two records of following
    ei, et = data["edge_index"], data["edge_type"]
    parts = [ei[::-1, et == t] if t == 0 else ei[:, et == t] for t in ([0, 1] if rel == "follow" else [NAMES.index(rel)])]
    s, q = np.concatenate(parts, axis=1)
    rd, al = views(s, q, n, True)[v]
    has = np.bincount(rd, minlength=n) > 0; A = M.row_mean_op(rd, al, n)
    for seed in range(10):
        sp = M.make_split(y, seed); X = torch.from_numpy(M.standardise(data["X"], sp[0]))
        nb = torch.sparse.mm(A, X); tr, va, te = [i[has[i]] for i in sp]
        rec = dict(rel=rel, view=v, seed=seed, n_test=len(te), n_test_pos=int(y[te].sum()))
        for k, Z in dict(own=X, nbr=nb, cat=torch.cat([X, nb], 1)).items():
            f, b = fit(Z, y, tr, va, te, seed, "linear"); rec[k + "_f1"], rec[k + "_bacc"] = round(100 * f, 4), round(100 * b, 4)
        with open(out, "a") as fh: fh.write(json.dumps(rec) + "\n")
