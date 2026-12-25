"""Defence pilot and runs; see DESIGN_DEFENCE.md.  usage: defence.py POP REL SEED_FROM SEED_TO OUT [MODEL,...]"""
import json, os, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as M
from sklearn.metrics import f1_score, roc_auc_score
torch.set_num_threads(1); torch.set_flush_denormal(True)
H = M.HIDDEN; NAMES = ("mlp", "sage", "sage_aug", "sum", "max", "mono", "mono2")


_C = {}


def spsum(r, s, x):
    """sum over entries (receiver r, sender s) of x[s]; the sparse operator is cached per entry list"""
    k = (id(r), id(s))
    if k not in _C:
        if len(_C) > 8: _C.clear()
        _C[k] = (torch.sparse_coo_tensor(torch.stack([r, s]), torch.ones(len(r)), (len(x), len(x))).coalesce().to_sparse_csr(), r, s)
    return torch.sparse.mm(_C[k][0], x)


def drop(x, m): return F.dropout(x, M.DROP, m.training)


class Mono(nn.Module):
    """rounds=1 or 2. free=True removes the sign constraints (the `sum` baseline)."""
    def __init__(self, d, rounds=1, free=False):
        super().__init__()
        self.rounds, self.free = rounds, free
        self.f = M.MLP(d)
        self.phi = nn.Linear(d, H)
        self.w = nn.Linear(d, H); nn.init.constant_(self.w.bias, -3.0)
        if rounds == 2:
            self.phi2, self.P = nn.Linear(d, H), nn.Parameter(torch.full((H, H), -5.0))
            self.w2 = nn.Linear(d, H); nn.init.constant_(self.w2.bias, -3.0)
    def pos(self, t): return t if self.free else F.softplus(t)
    def agg(self, r, s, z, n):
        t = spsum(r, s, z)
        return torch.sign(t) * torch.log1p(t.abs()) if self.free else torch.log1p(t)
    def forward(self, X, r, s):
        n = len(X); Xd = drop(X, self)
        m = self.agg(r, s, F.relu(self.phi(Xd)) if not self.free else self.phi(Xd), n)
        e = (self.pos(self.w(Xd)) * drop(m, self)).sum(1)
        if self.rounds == 2:
            z = F.relu(self.phi2(Xd)) + drop(m, self) @ F.softplus(self.P)
            e = e + (self.pos(self.w2(Xd)) * drop(self.agg(r, s, z, n), self)).sum(1)
        o = self.f(X)
        return o[:, 1] - o[:, 0] + e


class Sage(nn.Module):
    def __init__(self, d, how="mean"):
        super().__init__(); self.how = how; self.l1, self.l2 = nn.Linear(2 * d, H), nn.Linear(2 * H, 2)
    def agg(self, r, s, x):
        n = len(x)
        if self.how == "max":
            return torch.zeros_like(x).scatter_reduce_(0, r[:, None].expand(-1, x.shape[1]), x[s], "amax", include_self=False)
        c = torch.bincount(r, minlength=n).clamp(min=1).float()[:, None]
        return spsum(r, s, x) / c
    def forward(self, X, r, s):
        h = F.relu(self.l1(torch.cat([drop(X, self), drop(self.agg(r, s, X), self)], 1))); hd = drop(h, self)
        o = self.l2(torch.cat([hd, self.agg(r, s, hd)], 1)); return o[:, 1] - o[:, 0]


class Both(nn.Module):
    def __init__(self, d):
        super().__init__(); self.phi = nn.Linear(d, H); self.l1 = nn.Linear(2 * d + H, H); self.l2 = nn.Linear(3 * H, 2)
    def forward(self, X, r, s):
        c = torch.bincount(r, minlength=len(X)).clamp(min=1).float()[:, None]
        x = drop(X, self); z = F.relu(self.phi(x))
        h = F.relu(self.l1(torch.cat([x, drop(spsum(r, s, X) / c, self), drop(torch.log1p(spsum(r, s, z)), self)], 1)))
        hd = drop(h, self); t = spsum(r, s, hd)
        o = self.l2(torch.cat([hd, t / c, torch.log1p(t)], 1)); return o[:, 1] - o[:, 0]


class Own(nn.Module):
    def __init__(self, d): super().__init__(); self.m = M.MLP(d)
    def forward(self, X, r, s): o = self.m(X); return o[:, 1] - o[:, 0]


def build(name, d):
    return {"mlp": lambda: Own(d), "sage": lambda: Sage(d), "sage_aug": lambda: Sage(d), "max": lambda: Sage(d, "max"),
            "sum": lambda: Mono(d, 1, True), "mono": lambda: Mono(d, 1), "mono2": lambda: Mono(d, 2),
            "both": lambda: Both(d), "both_aug": lambda: Both(d)}[name]()


def inject(nodes, deg, k, pool, rng):
    """one-way entries (receiver = node, sender = pool member)"""
    m = np.maximum(1, np.round(k * deg[nodes])).astype(int) if np.isscalar(k) else np.round(k * np.maximum(deg[nodes], 1)).astype(int)
    m = np.minimum(m, len(pool))
    return np.repeat(nodes, m), np.concatenate([rng.choice(pool, i, replace=False) for i in m]) if m.sum() else np.zeros(0, int)


def fit(name, X, y, r, s, sp, seed, deg):
    tr, va, _ = sp; torch.manual_seed(seed); net = build(name, X.shape[1])
    w = M._cw_weights(y[tr]); w = w / w.min() ; yt = torch.from_numpy(y).float(); trT = torch.from_numpy(tr)
    sw = torch.where(yt[trT] > 0, w[1], w[0]); sw = sw / sw.mean()
    opt = torch.optim.Adam(net.parameters(), lr=M.LR, weight_decay=M.WD); best, state = -1, None
    R, S = torch.from_numpy(r), torch.from_numpy(s); gpool = tr[y[tr] == 0]
    for ep in range(1, M.EPOCHS + 1):
        net.train(); a, b = R, S
        if name.endswith("_aug"):
            g = np.random.default_rng([seed, ep]); q = tr[g.random(len(tr)) < .5]
            p1, p2 = inject(q, deg, g.uniform(0, 4, len(q)), gpool, g)
            a, b = torch.cat([R, torch.from_numpy(p1)]), torch.cat([S, torch.from_numpy(p2)])
        opt.zero_grad(); F.binary_cross_entropy_with_logits(net(X, a, b)[trT], yt[trT], weight=sw).backward(); opt.step()
        if ep % M.EVAL_EVERY == 0:
            net.eval()
            with torch.no_grad(): p = net(X, R, S).numpy()
            v = f1_score(y[va], p[va] > 0, average="macro")
            if v > best: best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state); net.eval(); return net


def main():
    pop, rel, s0, s1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    data = M.load_population(os.path.join(os.environ.get("DATA_DIR", "data"), pop + ".npz")); y, n = data["y"], len(data["y"])
    r, s, _ = M.sym_entries(data, data["edge_type"] == rel); deg = np.bincount(r, minlength=n)
    for seed in range(s0, s1):
        sp = M.make_split(y, seed); tr, va, te = sp; B, G = te[y[te] == 1], te[y[te] == 0]
        X = torch.from_numpy(np.ascontiguousarray(M.standardise(data["X"], tr))); gen = np.where(y == 0)[0]
        nets = {k: fit(k, X, y, r, s, sp, seed, deg) for k in ("mlp",) + tuple(sys.argv[6].split(",") if len(sys.argv) > 6 else NAMES[1:])}
        with torch.no_grad(): own = nets["mlp"](X, None, None).numpy()
        hard = gen[np.argsort(own[gen])[: len(gen) // 10]]
        rng = lambda i: np.random.default_rng([seed, 4242, i]); app = lambda p: (np.r_[r, p[0]], np.r_[s, p[1]])
        att = {"clean": (r, s)}
        for i, k in enumerate((1, 4, 16)): att[f"one{k}"] = app(inject(B, deg, k, gen, rng(i)))
        att["hard4"] = app(inject(B, deg, 4, hard, rng(8)))
        p = inject(B, deg, 4, gen, rng(1)); att["two4"] = app((np.r_[p[0], p[1]], np.r_[p[1], p[0]]))
        tb = np.zeros(n, bool); tb[B] = True; cut = (tb[r] & (y[s] == 1)) | (tb[s] & (y[r] == 1)); att["cut"] = (r[~cut], s[~cut])
        for k, net in nets.items():
            rec = dict(pop=pop, rel=data["rel_names"][rel], seed=seed, model=k); thr = None; base = None
            for a, (u, v) in att.items():
                with torch.no_grad(): q = net(X, torch.from_numpy(u), torch.from_numpy(v)).numpy()
                if a == "clean":
                    thr = np.quantile(q[va][y[va] == 0], .95); base = q
                    rec.update(f1=100 * f1_score(y[te], q[te] > 0, average="macro"), auc=100 * roc_auc_score(y[te], q[te]))
                rec[f"rec_{a}"], rec[f"fpr_{a}"] = 100 * (q[B] > thr).mean(), 100 * (q[G] > thr).mean()
                rec[f"mindiff_{a}"] = float((q - base).min())
            with open(out, "a") as fh: fh.write(json.dumps({a: (round(float(b), 5) if isinstance(b, (float, np.floating)) else b) for a, b in rec.items()}) + "\n")


if __name__ == "__main__": main()
