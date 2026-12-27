"""Reimplementations of three 2026 bot detectors for the paper 3 comparison (see DESIGN_FULL.md).

mps  MPS-Bot (WWW 2026): simplex message passing over triangles, gated relation update, attention across networks.
     fit_mps, score_mps.
rem  ReMiBot (IEEE TCSS 2026): the dual-branch model of paper 2 (models.DualNet) at a configurable width, trained on
     at most REM_CAP sampled ties per (receiver, network) and epoch. fit_rem, score_rem.
otp  OTPCL (KDD 2026): contrastive backbone, entropy-regularised optimal-transport pseudo-labels, edge purification,
     OT-weighted second stage. fit_otp, score_otp.

cfg is "study" (this study's protocol) or "paper" (the paper's settings where its text gives them).
Inputs: X float tensor [K, d] (standardised); NET: list of 5 (recv, send) int64 arrays of symmetrised unique entries;
y numpy 0/1; tr, va index arrays. Scores are logit(operation) - logit(genuine), float64 numpy [K].
Everything is deterministic given seed. Torch thread count is not changed here.
"""
import math
import os
import sys

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import logsumexp
from torch.utils.checkpoint import checkpoint
from sklearn.metrics import f1_score

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "paper2", "experiments")))
import models as M  # noqa: E402

TRI_BLOCK_PATHS = 2 * 10 ** 7       # 2-paths per row block when forming A @ A (keeps scipy memory small)
REM_CAP = 15                        # ReMiBot: entries drawn per (receiver, network) and epoch in training
REM_EVAL_EVERY = 10                 # ReMiBot: validation every 10 epochs (blocked scoring is slow)
REM_BLOCK = 1 << 17                 # ReMiBot: entries per block in blocked scoring
REM_TRAIN_BLOCK = 1 << 17           # ReMiBot: entries per checkpointed block in training
CON_BATCH = 1024                    # OTPCL: contrastive batch size when the training set is larger
EPS_GRID = (0.01, 0.05, 0.1, 0.5, 1.0)
THETA_GRID = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))     # 0.50 ... 0.95
OT_ITERS = 2000
OT_TOL = 1e-9

# Settings. Entries marked UNSTATED are not given in the paper text available to us; the values are our choice.
CFG = {
    "study": {
        "mps": dict(hidden=64, dropout=0.5, lr=0.01, wd=5e-4, opt="adam", epochs=200),
        "rem": dict(hidden=64, dropout=0.5, lr=0.01, wd=5e-4, opt="adam", epochs=200),
        "otp": dict(hidden=64, dropout=0.5, lr=0.01, wd=5e-4, opt="adam", epochs=200,
                    tau=0.5, lam_c=0.5, beta=0.5),                   # tau, lam_c, beta: UNSTATED
    },
    "paper": {
        # MPS Table 1, MGTAB column: Adam, hidden 32, dropout 0.1, lr 1e-3, l2 3e-5, 200 epochs.
        "mps": dict(hidden=32, dropout=0.1, lr=1e-3, wd=3e-5, opt="adam", epochs=200),
        # ReMiBot Table III, MGTAB column: AdamW, hidden 256, dropout 0.3, lr 1e-3, weight decay 5e-4, 200 epochs.
        # Loss weights (lambda_edge 0.20, lambda_bal 0.05, lambda_aux 0.05, lambda_gate 0.05) and the priors 0.80, 0.85
        # are the same column and are the values in models.train.
        "rem": dict(hidden=256, dropout=0.3, lr=1e-3, wd=5e-4, opt="adamw", epochs=200),
        # OTPCL: the text gives no optimiser, width, dropout, learning rate, tau, lam_c or beta, so there are no settings of
        # the paper. The second setting differs from "study" in the weight of the contrastive loss only.
        "otp": dict(hidden=64, dropout=0.5, lr=0.01, wd=5e-4, opt="adam", epochs=200,
                    tau=0.5, lam_c=0.1, beta=0.5),
    },
}


# ----------------------------------------------------------------------------- helpers

def _cfg(cfg, name):
    if cfg not in CFG:
        raise ValueError(f"cfg must be 'study' or 'paper', got {cfg!r}")
    return CFG[cfg][name]


def _make_opt(params, c):
    if c["opt"] == "adamw":
        return torch.optim.AdamW(params, lr=c["lr"], weight_decay=c["wd"])
    return torch.optim.Adam(params, lr=c["lr"], weight_decay=c["wd"])


def _f1(y_true, pred):
    return f1_score(y_true, pred, average="macro")


def _checkpoint(net, best, state, v):
    """Keep the state with the best validation macro-F1 (strictly better replaces, as in pilot.fit)."""
    if v > best:
        return v, {k: t.detach().clone() for k, t in net.state_dict().items()}
    return best, state


def _pick(copies, G0, rng):
    """Copy schedule of pilot.fit: with probability 1/2 a random training copy replaces the clean graph."""
    if copies is not None and len(copies) > 0 and rng.random() >= 0.5:
        return copies[int(rng.integers(len(copies)))]
    return G0


def _bce_weights(y, tr):
    """Per-training-node weights of pilot.fit (class weights, mean 1)."""
    w = M._cw_weights(y[tr])
    w = w / w.min()
    yt = torch.from_numpy(y).float()
    trT = torch.from_numpy(tr)
    sw = torch.where(yt[trT] > 0, w[1], w[0])
    return sw / sw.mean()


def row_ops(NET, K):
    """Row-normalised mean operators, one per network (as pilot.multi_graph)."""
    return [M.row_mean_op(r, s, K) for r, s in NET]


# ----------------------------------------------------------------------------- MPS: triangle operators

def tri_ops(NET, K):
    """Per network: S = D^-1 T (sparse, float32 COO), T (triangles shared by i and j, CSR float64),
    D (triangles at i, float64) and has = (D > 0). Triangle (i, j, k) requires the three edges, so T is
    (A @ A) masked by A, computed in row blocks."""
    out = []
    for r, s in NET:
        r = np.asarray(r, np.int64)
        s = np.asarray(s, np.int64)
        A = sp.csr_matrix((np.ones(r.size), (r, s)), shape=(K, K))
        A.sum_duplicates()
        A.setdiag(0)
        A.eliminate_zeros()
        A.data[:] = 1.0
        deg = np.diff(A.indptr).astype(np.float64)
        cost = np.cumsum(np.asarray(A @ deg).ravel())          # 2-paths starting at each row, cumulated
        rows, start, base = [], 0, 0.0
        while start < K:
            end = int(np.searchsorted(cost, base + TRI_BLOCK_PATHS, side="right"))
            end = min(K, max(end, start + 1))
            Ab = A[start:end]
            rows.append(Ab.multiply(Ab @ A).tocsr())
            base = cost[end - 1]
            start = end
        T = sp.vstack(rows).tocsr()
        D = np.asarray(T.sum(1)).ravel() / 2.0
        has = D > 0
        inv = np.zeros(K)
        inv[has] = 1.0 / D[has]
        S = (sp.diags(inv) @ T).tocoo()
        idx = torch.from_numpy(np.vstack([S.row, S.col]).astype(np.int64))
        val = torch.from_numpy(S.data.astype(np.float32))
        S_t = torch.sparse_coo_tensor(idx, val, (K, K)).coalesce()
        out.append({"S": S_t, "T": T, "D": D, "has": torch.from_numpy(has)})
    return out


# ----------------------------------------------------------------------------- MPS: model

class SimplexLayer(nn.Module):
    """HeteroSimplexLayer, eqs (3)-(9). Per network: z = X W_n, m = (z + S z) / 3 with z W_t applied (eqs 3-5,
    exact for nodes with triangles, no nonlinearity in the paper's equations). Nodes without triangles use
    dropout(relu(x_proj)). Gated relation update: g = sigmoid(Linear([x_proj, m])), x_r = g m + (1 - g) x_proj,
    with x_proj = X W_p. Attention across the R relations per account (eqs 7-8), mean over relations (eq 9)."""

    def __init__(self, din, H, R, p):
        super().__init__()
        self.H, self.p = H, p
        self.Wn = nn.ModuleList([nn.Linear(din, H, bias=False) for _ in range(R)])
        self.Wt = nn.ModuleList([nn.Linear(H, H, bias=False) for _ in range(R)])
        self.Wp = nn.ModuleList([nn.Linear(din, H) for _ in range(R)])
        self.gate = nn.ModuleList([nn.Linear(2 * H, H) for _ in range(R)])
        self.WQ = nn.Linear(H, H, bias=False)
        self.WK = nn.Linear(H, H, bias=False)
        self.WV = nn.Linear(H, H, bias=False)

    def forward(self, x, ops):
        rels = []
        for r, op in enumerate(ops):
            has = op["has"].to(x.dtype).unsqueeze(1)
            Z = self.Wt[r](self.Wn[r](x))
            m = (Z + torch.sparse.mm(op["S"], Z)) / 3.0 * has
            P = self.Wp[r](x)
            g = torch.sigmoid(self.gate[r](torch.cat([P, m], 1)))
            rel = has * (g * m + (1.0 - g) * P) + (1.0 - has) * F.relu(P)
            rels.append(F.dropout(rel, self.p, self.training))
        Xr = torch.stack(rels, 1)                                   # N x R x H
        a = torch.softmax(self.WQ(Xr) @ self.WK(Xr).transpose(1, 2) / math.sqrt(self.H), dim=-1)
        return (a @ self.WV(Xr)).mean(1)                            # eqs (7)-(9)


class MPSNet(nn.Module):
    def __init__(self, d, H, R, p):
        super().__init__()
        self.p = p
        self.l1 = SimplexLayer(d, H, R, p)
        self.l2 = SimplexLayer(H, H, R, p)
        self.c1 = nn.Linear(H, H)
        self.c2 = nn.Linear(H, 2)

    def forward(self, X, ops):
        h = self.l2(self.l1(X, ops), ops)
        o = self.c2(F.dropout(F.relu(self.c1(h)), self.p, self.training))    # eq (11)
        return o[:, 1] - o[:, 0]


def fit_mps(X, y, tr, va, ops, seed, cfg, copies=None, epochs=None):
    """Training protocol of pilot.fit: full batch, class-weighted BCE on the margin, best validation macro-F1."""
    c = _cfg(cfg, "mps")
    E = c["epochs"] if epochs is None else epochs
    torch.manual_seed(seed)
    net = MPSNet(X.shape[1], c["hidden"], len(ops), c["dropout"])
    opt = _make_opt(net.parameters(), c)
    sw = _bce_weights(y, tr)
    yt = torch.from_numpy(y).float()
    trT = torch.from_numpy(tr)
    rng = np.random.default_rng([seed, 77])
    best, state = -1.0, None
    for ep in range(1, E + 1):
        net.train()
        g = _pick(copies, ops, rng)
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(net(X, g)[trT], yt[trT], weight=sw)
        loss.backward()
        opt.step()
        if ep % M.EVAL_EVERY == 0:
            best, state = _checkpoint(net, best, state, _f1(y[va], score_mps(net, X, ops)[va] > 0))
    if state is None:
        best, state = _checkpoint(net, best, state, _f1(y[va], score_mps(net, X, ops)[va] > 0))
    net.load_state_dict(state)
    net.eval()
    return net


def score_mps(net, X, ops):
    net.eval()
    with torch.no_grad():
        return net(X, ops).double().numpy().astype(np.float64)


# ----------------------------------------------------------------------------- ReMiBot (DualNet, width H)

class RemNet(nn.Module):
    """models.DualNet with scorer, mismatch branch and fusion on, at width H (H = 64 reproduces models.DualNet).
    Same attribute names as models.DualNet, so state dicts are interchangeable at H = 64."""

    def __init__(self, d, R, H, p):
        super().__init__()
        self.R, self.H, self.p = R, H, p
        self.h0 = nn.Linear(d, H)
        self.emb = nn.Embedding(R, 16)
        self.wq = nn.Linear(H, 32)
        self.me = nn.Sequential(nn.Linear(4 * 32 + 16, 32), nn.LeakyReLU(), nn.Linear(32, 1))
        self.b_r = nn.Parameter(torch.zeros(R))
        self.l_r = nn.Parameter(torch.zeros(R))
        self.c1 = M.RelLayer(H, H, R)
        self.c2 = M.RelLayer(H, H, R)
        self.zc = nn.Linear(H, 2)
        self.wp = nn.Linear(H, 32)
        self.ms = nn.Sequential(nn.Linear(4 * 32 + 16, 32), nn.LeakyReLU(), nn.Linear(32, H))
        self.w0s = nn.Linear(H, H)
        self.zs = nn.Linear(H, 2)
        self.delta = nn.Linear(H, 2)
        self.eta = nn.Parameter(torch.zeros(1))
        self.mg = nn.Sequential(nn.Linear(4 * H, 32), nn.LeakyReLU(), nn.Linear(32, 1))

    def _score_in(self, ht, recv, send, rt):
        src, tgt = ht[send], ht[recv]
        return self.me(torch.cat([src, tgt, src - tgt, src * tgt, self.emb(rt)], 1)).squeeze(1)

    def _q(self, s, rt):
        tau = torch.clamp(torch.exp(self.l_r), 0.25, 4.0)
        return torch.sigmoid(s / tau[rt] + self.b_r[rt])

    def _mis_in(self, p, recv, send, rt):
        p_t, p_s = p[recv], p[send]
        return torch.cat([p_t, p_s, p_t - p_s, p_t * p_s, self.emb(rt)], 1)

    def forward(self, X, recv, send, rt, n):
        """Reference forward on the given entries (all entries in one pass). infer equals it in eval mode."""
        T = self.training
        hd = F.dropout(F.leaky_relu(self.h0(F.dropout(X, self.p, T))), self.p, T)
        ht = F.leaky_relu(self.wq(hd))
        q = self._q(self._score_in(ht, recv, send, rt), rt)
        sumq = q.new_zeros(n).index_add(0, recv, q).clamp_min(1.0)
        hc = self.c1(hd, recv, send, rt, q, sumq, n)
        hc = self.c2(F.dropout(hc, self.p, T), recv, send, rt, q, sumq, n)
        zc = self.zc(hc)
        p = F.leaky_relu(self.wp(hd))
        one_m = 1.0 - q
        msg = one_m.unsqueeze(1) * self.ms(self._mis_in(p, recv, send, rt))
        sum1 = one_m.new_zeros(n).index_add(0, recv, one_m).clamp_min(1.0)
        a_s = msg.new_zeros(n, self.H).index_add(0, recv, msg) / sum1.unsqueeze(1)
        hs = F.leaky_relu(a_s + self.w0s(hd))
        zs = self.zs(hs)
        g = torch.sigmoid(self.mg(torch.cat([hc, hs, (hc - hs).abs(), hc * hs], 1))).squeeze(1)
        z = zc + (1.0 - g).unsqueeze(1) * torch.sigmoid(self.eta) * self.delta(hs)
        return {"q": q, "zc": zc, "zs": zs, "g": g, "z": z}

    def forward_blocked(self, X, recv, send, rt, n, block=REM_TRAIN_BLOCK):
        """Training forward, same maths and the same dropout draws as forward, computed block by block over entries.
        Each block is checkpointed (recomputed in the backward pass), so the peak memory is one block of entries
        at a time instead of all sampled entries at once."""
        T = self.training
        E = recv.shape[0]
        bounds = [(a, min(E, a + block)) for a in range(0, E, block)]
        hd = F.dropout(F.leaky_relu(self.h0(F.dropout(X, self.p, T))), self.p, T)
        ht = F.leaky_relu(self.wq(hd))
        q = torch.cat([checkpoint(lambda h, a=a, b=b: self._q(self._score_in(h, recv[a:b], send[a:b], rt[a:b]),
                                                              rt[a:b]), ht, use_reentrant=False)
                       for a, b in bounds])
        sumq = q.new_zeros(n).index_add(0, recv, q).clamp_min(1.0)

        def clean(h, layer):
            Hr = torch.stack([lin(h) for lin in layer.lins], 0)
            agg = h.new_zeros(n, Hr.shape[2])
            for a, b in bounds:
                agg = checkpoint(lambda ag, hr, a=a, b=b: ag.index_add(
                    0, recv[a:b], q[a:b, None] * hr[rt[a:b], send[a:b]]), agg, Hr, use_reentrant=False)
            return F.leaky_relu(agg / sumq[:, None] + layer.w0(h))

        hc = clean(hd, self.c1)
        hc = clean(F.dropout(hc, self.p, T), self.c2)
        zc = self.zc(hc)
        p = F.leaky_relu(self.wp(hd))
        one_m = 1.0 - q
        sum1 = one_m.new_zeros(n).index_add(0, recv, one_m).clamp_min(1.0)
        agg_s = hd.new_zeros(n, self.H)
        for a, b in bounds:
            agg_s = checkpoint(lambda ag, pp, om, a=a, b=b: ag.index_add(
                0, recv[a:b], om[a:b, None] * self.ms(self._mis_in(pp, recv[a:b], send[a:b], rt[a:b]))),
                agg_s, p, one_m, use_reentrant=False)
        hs = F.leaky_relu(agg_s / sum1[:, None] + self.w0s(hd))
        zs = self.zs(hs)
        g = torch.sigmoid(self.mg(torch.cat([hc, hs, (hc - hs).abs(), hc * hs], 1))).squeeze(1)
        z = zc + (1.0 - g).unsqueeze(1) * torch.sigmoid(self.eta) * self.delta(hs)
        return {"q": q, "zc": zc, "zs": zs, "g": g, "z": z}

    @torch.no_grad()
    def infer(self, X, recv, send, rt, n, block=REM_BLOCK):
        """Eval-mode scores on all entries, computed in blocks of entries. Peak memory is the node tables plus
        one block, not the full entry-wise tensors. Equal to forward(...)['z'] in eval mode."""
        self.eval()
        E = recv.shape[0]
        bounds = [(a, min(E, a + block)) for a in range(0, E, block)]
        hd = F.leaky_relu(self.h0(X))
        ht = F.leaky_relu(self.wq(hd))
        q = torch.empty(E, dtype=X.dtype)
        sumq = torch.zeros(n, dtype=X.dtype)
        for a, b in bounds:
            qb = self._q(self._score_in(ht, recv[a:b], send[a:b], rt[a:b]), rt[a:b])
            q[a:b] = qb
            sumq.index_add_(0, recv[a:b], qb)
        sumq = sumq.clamp_min(1.0)

        def clean(h, layer):
            Hr = torch.stack([lin(h) for lin in layer.lins], 0)
            agg = torch.zeros(n, Hr.shape[2], dtype=X.dtype)
            for a, b in bounds:
                agg.index_add_(0, recv[a:b], q[a:b, None] * Hr[rt[a:b], send[a:b]])
            return F.leaky_relu(agg / sumq[:, None] + layer.w0(h))

        hc = clean(clean(hd, self.c1), self.c2)
        zc = self.zc(hc)
        p = F.leaky_relu(self.wp(hd))
        one_m = 1.0 - q
        sum1 = torch.zeros(n, dtype=X.dtype)
        agg_s = torch.zeros(n, self.H, dtype=X.dtype)
        for a, b in bounds:
            sum1.index_add_(0, recv[a:b], one_m[a:b])
        sum1 = sum1.clamp_min(1.0)
        for a, b in bounds:
            msg = one_m[a:b, None] * self.ms(self._mis_in(p, recv[a:b], send[a:b], rt[a:b]))
            agg_s.index_add_(0, recv[a:b], msg)
        hs = F.leaky_relu(agg_s / sum1[:, None] + self.w0s(hd))
        zs = self.zs(hs)
        g = torch.sigmoid(self.mg(torch.cat([hc, hs, (hc - hs).abs(), hc * hs], 1))).squeeze(1)
        z = zc + (1.0 - g)[:, None] * torch.sigmoid(self.eta) * self.delta(hs)
        return {"q": q, "zc": zc, "zs": zs, "g": g, "z": z}


def _typed(NET):
    """Typed directed entries: receiver, sender and network (relation) index of every entry."""
    recv = np.concatenate([np.asarray(r, np.int64) for r, _ in NET])
    send = np.concatenate([np.asarray(s, np.int64) for _, s in NET])
    rt = np.concatenate([np.full(np.asarray(r).size, k, np.int64) for k, (r, _) in enumerate(NET)])
    return recv, send, rt


def _sample_per_group(recv, rt, R, rng, cap=REM_CAP):
    """At most cap entries per (receiver, network): random keys, sort, rank within group."""
    key = recv * R + rt
    order = np.lexsort((rng.random(key.size), key))
    ks = key[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
    group_start = np.repeat(starts, np.diff(np.r_[starts, ks.size]))
    return np.sort(order[(np.arange(ks.size) - group_start) < cap])


def fit_rem(X, y, tr, va, NET, seed, cfg, copies=None, epochs=None):
    """Loss of models.train (edge loss on train-train entries only, balance and gate terms, auxiliary branch losses),
    applied to the entries drawn in this epoch. Validation every REM_EVAL_EVERY epochs on all entries."""
    c = _cfg(cfg, "rem")
    E = c["epochs"] if epochs is None else epochs
    n, R = X.shape[0], len(NET)
    torch.manual_seed(seed)
    net = RemNet(X.shape[1], R, c["hidden"], c["dropout"])
    opt = _make_opt(net.parameters(), c)
    w = M._cw_weights(y[tr])
    yt = torch.from_numpy(y).long()
    trT = torch.from_numpy(tr)
    trm = np.zeros(n, bool)
    trm[tr] = True
    G0 = _typed(NET)
    G0t = tuple(torch.from_numpy(a) for a in G0)
    rng_c = np.random.default_rng([seed, 77])
    rng_s = np.random.default_rng([seed, 810])
    best, state = -1.0, None

    def val_f1():
        z = net.infer(X, *G0t, n)["z"]
        return _f1(y[va], (z[:, 1] - z[:, 0]).numpy()[va] > 0)

    for ep in range(1, E + 1):
        net.train()
        NETe = _pick(copies, NET, rng_c)
        G = G0 if NETe is NET else _typed(NETe)
        idx = _sample_per_group(G[0], G[2], R, rng_s)
        r, s_, t = G[0][idx], G[1][idx], G[2][idx]
        out = net.forward_blocked(X, torch.from_numpy(r), torch.from_numpy(s_), torch.from_numpy(t), n)
        ce = F.cross_entropy(out["z"][trT], yt[trT], weight=w)
        e = np.nonzero(trm[r] & trm[s_])[0]
        if e.size:
            et = torch.from_numpy(e)
            t_e = torch.from_numpy(np.where(y[r[e]] == y[s_[e]], 0.85, 0.15).astype(np.float32))
            edge = F.binary_cross_entropy(out["q"][et].clamp(1e-6, 1 - 1e-6), t_e)
        else:
            edge = out["q"].sum() * 0.0
        bal = (out["q"].mean() - 0.80) ** 2
        aux = 0.5 * (F.cross_entropy(out["zc"][trT], yt[trT], weight=w)
                     + F.cross_entropy(out["zs"][trT], yt[trT], weight=w))
        gate = (out["g"].mean() - 0.85) ** 2
        loss = ce + 0.20 * edge + 0.05 * bal + 0.05 * aux + 0.05 * gate
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % REM_EVAL_EVERY == 0:
            best, state = _checkpoint(net, best, state, val_f1())
    if state is None:
        best, state = _checkpoint(net, best, state, val_f1())
    net.load_state_dict(state)
    net.eval()
    return net


def score_rem(net, X, NET):
    n = X.shape[0]
    recv, send, rt = (torch.from_numpy(a) for a in _typed(NET))
    z = net.infer(X, recv, send, rt, n)["z"]
    return (z[:, 1] - z[:, 0]).double().numpy().astype(np.float64)


# ----------------------------------------------------------------------------- OTPCL

class OtpNet(nn.Module):
    """Backbone of pilot.Multi (one neighbour mean per network at both layers) whose second layer outputs the
    hidden embedding h^(L); the classifier is linear on h^(L). The contrastive loss uses h^(L)."""

    def __init__(self, d, H, k, p):
        super().__init__()
        self.p = p
        self.l1 = nn.Linear(d * (1 + k), H)
        self.l2 = nn.Linear(H * (1 + k), H)
        self.clf = nn.Linear(H, 2)

    def embed(self, X, G):
        dr = lambda x: F.dropout(x, self.p, self.training)  # noqa: E731
        h1 = F.relu(self.l1(torch.cat([dr(X)] + [dr(torch.sparse.mm(A, X)) for A in G], 1)))
        hd = dr(h1)
        return F.relu(self.l2(torch.cat([hd] + [torch.sparse.mm(A, hd) for A in G], 1)))

    def classify(self, h):
        return self.clf(F.dropout(h, self.p, self.training))


def _con_loss(h, yb, tau):
    """Supervised contrastive loss, eq. (6): anchors i in the batch, positives j of the same class (j != i),
    candidates all other batch members. Sum over positives of log-probabilities averaged over positives
    per anchor (standard SupCon normalisation, UNSTATED in the extracted text); averaged over anchors."""
    z = F.normalize(h, dim=1)
    B = z.shape[0]
    eye = torch.eye(B, dtype=torch.bool)
    sim = (z @ z.t() / tau).masked_fill(eye, float("-inf"))
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (yb[:, None] == yb[None, :]) & ~eye
    per = logp.masked_fill(~pos, 0.0).sum(1) / pos.sum(1).clamp_min(1)
    return -per.sum() / B


def _con_batch(y, tr, rng):
    """Whole training set when it has at most CON_BATCH accounts; otherwise a fresh class-balanced draw per epoch."""
    if tr.size <= CON_BATCH:
        return tr
    b0, b1 = tr[y[tr] == 0], tr[y[tr] == 1]
    n1 = min(b1.size, CON_BATCH // 2)
    n0 = min(b0.size, CON_BATCH - n1)
    return np.sort(np.r_[rng.choice(b0, n0, replace=False), rng.choice(b1, n1, replace=False)])


def _otp_train(X, y, tr, va, G, seed, c, epochs, pidx=None, plab=None, pw=None):
    """Stage 1 (pidx None): class-weighted CE on training accounts + lam_c * contrastive loss.
    Stage 2: the same plus pseudo-labelled accounts with weights pw (eq. 15-17); purified graph G."""
    torch.manual_seed(seed)
    net = OtpNet(X.shape[1], c["hidden"], len(G), c["dropout"])
    opt = _make_opt(net.parameters(), c)
    wc = M._cw_weights(y[tr]).double().numpy()
    if pidx is None:
        idx, lab, wt = tr, y[tr], wc[y[tr]]
    else:
        idx = np.r_[tr, pidx]
        lab = np.r_[y[tr], plab]
        wt = np.r_[wc[y[tr]], pw * wc[plab]]
    idx_t = torch.from_numpy(idx.astype(np.int64))
    lab_t = torch.from_numpy(lab.astype(np.int64))
    w_t = torch.from_numpy(wt).float()
    yt = torch.from_numpy(y.astype(np.int64))
    crng = np.random.default_rng([seed, 1100])
    best, state = -1.0, None

    def val_f1():
        net.eval()
        with torch.no_grad():
            pred = net.classify(net.embed(X, G)).argmax(1).numpy()
        return _f1(y[va], pred[va])

    for ep in range(1, epochs + 1):
        net.train()
        opt.zero_grad()
        h = net.embed(X, G)
        ce = F.cross_entropy(net.classify(h)[idx_t], lab_t, reduction="none")
        loss = (w_t * ce).sum() / w_t.sum()
        b = torch.from_numpy(_con_batch(y, tr, crng))
        loss = loss + c["lam_c"] * _con_loss(h[b], yt[b], c["tau"])
        loss.backward()
        opt.step()
        if ep % M.EVAL_EVERY == 0:
            best, state = _checkpoint(net, best, state, val_f1())
    if state is None:
        best, state = _checkpoint(net, best, state, val_f1())
    net.load_state_dict(state)
    net.eval()
    return net


def _probs(net, X, G):
    net.eval()
    with torch.no_grad():
        return torch.softmax(net.classify(net.embed(X, G)), 1).double().numpy().astype(np.float64)


def _margin(net, X, G):
    net.eval()
    with torch.no_grad():
        lg = net.classify(net.embed(X, G))
        return (lg[:, 1] - lg[:, 0]).double().numpy().astype(np.float64)


def ot_pseudo(P, eps, prior):
    """Entropy-regularised OT, eqs (8)-(11): uniform source over accounts, class prior target, cost -log p.
    Log-domain Sinkhorn. Returns pseudo-labels (argmax of the plan row) and transport scores s_i (eq. 11)."""
    K = P.shape[0]
    logK = np.log(np.clip(P, 1e-300, None)) / eps          # log of exp(-C / eps)
    la = np.full(K, -math.log(K))
    lb = np.log(prior)
    f, g = np.zeros(K), np.zeros(2)
    for _ in range(OT_ITERS):
        f = la - logsumexp(logK + g[None, :], axis=1)
        g_new = lb - logsumexp(logK + f[:, None], axis=0)
        done = np.max(np.abs(g_new - g)) < OT_TOL
        g = g_new
        if done:
            break
    logT = logK + f[:, None] + g[None, :]
    T = np.exp(logT - logT.max())
    yhat = T.argmax(1)
    s = T[np.arange(K), yhat] / T.sum(1)
    return yhat.astype(np.int64), s


def _purify(NET, inP, yhat):
    """Eq. (14): remove an edge when both ends are in V_P and their pseudo-labels differ."""
    out = []
    for r, s in NET:
        drop = inP[r] & inP[s] & (yhat[r] != yhat[s])
        out.append((r[~drop], s[~drop]))
    return out


def fit_otp(X, y, tr, va, NET, K, seed, cfg, epochs=None):
    """Two-stage OTPCL on the five networks. eps and theta are chosen on validation accounts by eq. (12)-(13)
    (grid instead of TPE). Validation labels are used only for that choice and for checkpoint selection."""
    c = _cfg(cfg, "otp")
    E = c["epochs"] if epochs is None else epochs
    G0 = row_ops(NET, K)
    stage1 = _otp_train(X, y, tr, va, G0, seed, c, E)
    P = _probs(stage1, X, G0)
    is_tr = np.zeros(K, bool)
    is_tr[tr] = True
    pi = float(np.mean(y[np.r_[tr, va]] == 0))
    prior = np.array([pi, 1.0 - pi])
    best, fallback = None, None
    for eps in EPS_GRID:
        yhat, s = ot_pseudo(P, eps, prior)
        for th in THETA_GRID:
            sel = s[va] > th
            cnt = int(sel.sum())
            if cnt > 0.5 * va.size:
                acc = float((yhat[va][sel] == y[va][sel]).mean())
                if best is None or acc > best[0]:
                    best = (acc, eps, th, cnt)
            if fallback is None or cnt > fallback[0]:
                fallback = (cnt, eps, th)
    if best is None:                       # no setting meets the coverage rule: take the largest coverage
        eps, th = fallback[1], fallback[2]
        val_acc, cnt = float("nan"), fallback[0]
    else:
        val_acc, eps, th, cnt = best
    yhat, s = ot_pseudo(P, eps, prior)
    inP = (s > th) | is_tr
    yhat = np.where(is_tr, y, yhat).astype(np.int64)
    pu = np.nonzero((~is_tr) & (s > th))[0]
    pw = c["beta"] + (1.0 - c["beta"]) * s[pu]
    NETp = _purify(NET, inP, yhat)
    removed = [int(len(r) - len(rp)) for (r, _), (rp, _) in zip(NET, NETp)]
    stage2 = _otp_train(X, y, tr, va, row_ops(NETp, K), seed + 1, c, E, pidx=pu, plab=yhat[pu], pw=pw)
    known = np.full(K, -1, np.int64)
    known[tr] = y[tr]
    return {"stage1": stage1, "stage2": stage2, "eps": float(eps), "theta": float(th), "prior": prior,
            "known": known, "val_pseudo_acc": val_acc, "val_cover": int(cnt), "n_pseudo": int(pu.size),
            "removed_edges": removed, "cfg": cfg, "K": K}


def score_otp_s1(obj, X, NET, K):
    """First stage alone: contrastive loss, no pseudo-labels, no purification."""
    return _margin(obj["stage1"], X, row_ops(NET, K))


def score_otp(obj, X, NET, K):
    """Stage-1 probabilities on NET -> OT pseudo-labels -> purification of every network -> stage-2 margin."""
    G = row_ops(NET, K)
    P = _probs(obj["stage1"], X, G)
    yhat, s = ot_pseudo(P, obj["eps"], obj["prior"])
    known = obj["known"]
    tr_m = known >= 0
    inP = (s > obj["theta"]) | tr_m
    yhat = np.where(tr_m, known, yhat).astype(np.int64)
    return _margin(obj["stage2"], X, row_ops(_purify(NET, inP, yhat), K))
