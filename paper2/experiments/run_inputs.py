"""Amendment 7: one classifier, four fixed inputs (own, neighbour mean, mixed mean, side by side)."""
import os, sys, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as M
from sklearn.metrics import f1_score, balanced_accuracy_score
torch.set_num_threads(1)
torch.set_flush_denormal(True)  # speed only


def fit(Z, y, tr, va, te, seed, kind):
    torch.manual_seed(seed)
    d = Z.shape[1]
    net = M.MLP(d) if kind == "mlp" else torch.nn.Linear(d, 2)
    opt = torch.optim.Adam(net.parameters(), lr=M.LR, weight_decay=M.WD)
    w = M._cw_weights(y[tr])
    Zt, Zv, Zs, yt = Z[tr], Z[va], Z[te], torch.from_numpy(y[tr])
    best, out = -1.0, None
    for ep in range(1, M.EPOCHS + 1):
        net.train(); opt.zero_grad()
        F.cross_entropy(net(Zt), yt, weight=w).backward(); opt.step()
        if ep % M.EVAL_EVERY == 0:
            net.eval()
            with torch.no_grad():
                f = f1_score(y[va], net(Zv).argmax(1).numpy(), average="macro")
                if f > best:
                    best, out = f, net(Zs).argmax(1).numpy()
    return f1_score(y[te], out, average="macro"), balanced_accuracy_score(y[te], out)


pop, rels, out = sys.argv[1], [int(r) for r in sys.argv[2].split(",")], sys.argv[3]
data = M.load_population(os.path.join(os.environ.get("DATA_DIR", "data"), pop + ".npz"))
y, n = data["y"], len(data["y"])
done = {(j["pop"], j["rel"], j["seed"]) for j in map(json.loads, open(out))} if os.path.exists(out) else set()
seeds = range(*[int(v) for v in sys.argv[4].split(":")]) if len(sys.argv) > 4 else range(10)
for r in rels:
    mask = data["edge_type"] == r
    recv, send, _ = M.sym_entries(data, mask)
    has = np.bincount(recv, minlength=n) > 0
    rs, ss, _ = M.sym_entries(data, mask, self_loop=True)
    A, As = M.row_mean_op(recv, send, n), M.row_mean_op(rs, ss, n)
    for s in seeds:
        if (pop, data["rel_names"][r], s) in done:
            continue
        sp = M.make_split(y, s)
        X = torch.from_numpy(M.standardise(data["X"], sp[0]))
        nb = torch.sparse.mm(A, X)
        inputs = {"own": X, "nbr": nb, "mix": torch.sparse.mm(As, X), "cat": torch.cat([X, nb], 1)}
        tr, va, te = [i[has[i]] for i in sp]
        rec = dict(pop=pop, rel=data["rel_names"][r], seed=s, n_test=len(te), n_test_pos=int(y[te].sum()))
        for kind in ("linear", "mlp"):
            for k, Z in inputs.items():
                f, b = fit(Z, y, tr, va, te, s, kind)
                rec[f"{kind}_{k}_f1"], rec[f"{kind}_{k}_bacc"] = round(100 * f, 4), round(100 * b, 4)
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
