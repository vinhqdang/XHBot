"""Check for Amendment 7: does re-standardising the neighbour mean on training accounts change the linear result?"""
import json, os, sys, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import models as M
from fit_inputs import fit
torch.set_num_threads(1)
torch.set_flush_denormal(True)
pop, out = sys.argv[1], sys.argv[2]
data = M.load_population(os.path.join(os.environ.get("DATA_DIR", "data"), pop + ".npz"))
y, n = data["y"], len(data["y"])
for r, name in enumerate(data["rel_names"]):
    recv, send, _ = M.sym_entries(data, data["edge_type"] == r)
    has = np.bincount(recv, minlength=n) > 0
    A = M.row_mean_op(recv, send, n)
    for s in range(10):
        sp = M.make_split(y, s)
        X = torch.from_numpy(M.standardise(data["X"], sp[0]))
        tr, va, te = [i[has[i]] for i in sp]
        nb = torch.from_numpy(M.standardise(torch.sparse.mm(A, X).numpy(), tr))
        rec = dict(pop=pop, rel=name, seed=s)
        for k, Z in (("nbr", nb), ("cat", torch.cat([X, nb], 1))):
            f, b = fit(Z, y, tr, va, te, s, "linear")
            rec[f"{k}_f1"], rec[f"{k}_bacc"] = round(100 * f, 4), round(100 * b, 4)
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
