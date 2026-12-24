"""Graph models and the shared training protocol for the relation experiments (see DESIGN.md).

Protocol (identical for every model): stratified 70/20/10 train/val/test split per seed; features
standardised on training nodes and clipped to [-5, 5] (unless raw=True); two layers, hidden width 64;
dropout 0.5; Adam (lr 0.01, weight decay 5e-4); class-weighted cross-entropy; 200 full-batch epochs;
evaluation every 5 epochs; the checkpoint with the best validation macro-F1 is kept.

Dual-branch models (cw, cw_open, remibot) follow equations (3)-(18) of ReMiBot at this study's width
(DESIGN.md, Amendment 2). Their edge losses use train-train directed entries only (asserted in code).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

DEFAULT_REL_NAMES = ["following", "friendship", "mention", "reply", "quote",
                     "shared URL", "shared hashtag"]
HIDDEN = 64
PROJ = 32
DROP = 0.5
LR = 0.01
WD = 5e-4
EPOCHS = 200
EVAL_EVERY = 5
EDGE_MODELS = ("csna", "cw", "remibot")          # models that expose edge weights
DUAL_MODELS = ("cw", "cw_open", "remibot")
MODELS = ("mlp", "gcn", "sage", "dir", "oracle", "csna", "cw", "cw_open", "remibot", "multi",
          "purge_gcn", "purge_sage", "e5_gcn_full", "e5_gcn_s10", "e5_sage_full", "e5_sage_s10")
PURGE_THRESHOLDS = (0.6, 0.7, 0.8, 0.9, 0.95)


# ----------------------------------------------------------------------------- data

def load_population(path):
    """Accepts the DESIGN.md schema (y, rel_names, optional amp) and the MGTAB file (label_bot)."""
    d = np.load(path, allow_pickle=False)
    files = set(d.files)
    y = d["y"] if "y" in files else d["label_bot"]
    rel_names = [str(r) for r in d["rel_names"]] if "rel_names" in files else list(DEFAULT_REL_NAMES)
    out = {
        "X": d["X"].astype(np.float32),
        "y": np.asarray(y).astype(np.int64),
        "edge_index": d["edge_index"].astype(np.int64),
        "edge_type": d["edge_type"].astype(np.int64),
        "rel_names": rel_names,
        "amp": d["amp"].astype(np.float64) if "amp" in files else None,
    }
    if not set(np.unique(out["y"])).issubset({0, 1}):
        raise ValueError("labels must be 0/1")
    if out["edge_type"].max() >= len(rel_names):
        raise ValueError("edge_type refers to a relation with no name")
    return out


def make_split(y, seed):
    """Stratified 70/20/10 split; returns sorted index arrays (train, val, test)."""
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.3, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=1.0 / 3.0, stratify=y[rest], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)


def standardise(X, tr):
    mu = X[tr].mean(0)
    sd = X[tr].std(0)
    Z = (X - mu) / (sd + 1e-6)
    return np.clip(Z, -5.0, 5.0).astype(np.float32)


# ----------------------------------------------------------------------------- graph helpers

def undirected_pairs(ei, mask, n):
    """Unique undirected pairs (a<b) among the masked edges, self loops removed."""
    s, t = ei[0][mask], ei[1][mask]
    a, b = np.minimum(s, t), np.maximum(s, t)
    q = a != b
    code = np.unique(a[q] * n + b[q])
    return code // n, code % n


def directed_pairs(ei, mask, n):
    """Unique directed pairs (s -> t) among the masked edges, self loops removed. No symmetrisation."""
    s, t = ei[0][mask], ei[1][mask]
    q = s != t
    code = np.unique(s[q] * n + t[q])
    return code // n, code % n


def sym_entries(data, mask, self_loop=False, same_class_only=False):
    """Symmetrised message entries (recv, send). Entries k < M are (a,b), k >= M are (b,a)."""
    n = len(data["y"])
    a, b = undirected_pairs(data["edge_index"], mask, n)
    if same_class_only:
        keep = data["y"][a] == data["y"][b]
        a, b = a[keep], b[keep]
    M = len(a)
    recv = np.r_[a, b].astype(np.int64)
    send = np.r_[b, a].astype(np.int64)
    if self_loop:
        ar = np.arange(n, dtype=np.int64)
        recv = np.r_[recv, ar]
        send = np.r_[send, ar]
    return recv, send, M


def typed_sym_entries(data, rels):
    """Symmetrised entries per relation, concatenated: each undirected edge of relation r gives two
    directed entries (recv, send, rtype). Each entry carries its own score downstream (not symmetrised)."""
    n = len(data["y"])
    A, B, T = [], [], []
    for r in rels:
        a, b = undirected_pairs(data["edge_index"], data["edge_type"] == r, n)
        A.append(a); B.append(b); T.append(np.full(len(a), r, dtype=np.int64))
    a = np.concatenate(A) if A else np.zeros(0, np.int64)
    b = np.concatenate(B) if B else np.zeros(0, np.int64)
    t = np.concatenate(T) if T else np.zeros(0, np.int64)
    recv = np.r_[a, b].astype(np.int64)
    send = np.r_[b, a].astype(np.int64)
    rtype = np.r_[t, t].astype(np.int64)
    return recv, send, rtype


def row_mean_op(recv, send, n, device="cpu"):
    """Sparse row-normalised mean operator: row i averages the entries with receiver i."""
    recv = np.asarray(recv, dtype=np.int64)
    send = np.asarray(send, dtype=np.int64)
    deg = np.bincount(recv, minlength=n).astype(np.float32)
    vals = (1.0 / np.maximum(deg[recv], 1.0)).astype(np.float32)
    idx = torch.from_numpy(np.stack([recv, send]))
    return torch.sparse_coo_tensor(idx.to(device), torch.from_numpy(vals).to(device), (n, n)).coalesce()


def entropy(p):
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


# ----------------------------------------------------------------------------- models

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.l1 = nn.Linear(d, HIDDEN)
        self.l2 = nn.Linear(HIDDEN, 2)

    def forward(self, X):
        h = F.relu(self.l1(F.dropout(X, DROP, self.training)))
        return self.l2(F.dropout(h, DROP, self.training))


class MeanNet(nn.Module):
    """gcn / oracle: first layer on the precomputed (A_self X); second layer applies A_self to hidden."""

    def __init__(self, d, AX, A):
        super().__init__()
        self.l1 = nn.Linear(d, HIDDEN)
        self.l2 = nn.Linear(HIDDEN, 2)
        self.AX = AX
        self.A = A

    def forward(self):
        h = F.relu(self.l1(F.dropout(self.AX, DROP, self.training)))
        h = F.dropout(h, DROP, self.training)
        return self.l2(torch.sparse.mm(self.A, h))


class MultiNet(nn.Module):
    """Ego representation concatenated with one neighbour mean per operator, at both layers.
    sage: one symmetric neighbour operator. dir: in- and out-neighbour operators. multi: one per relation.
    Neighbour-only operators (no self loops); a node without neighbours gets zeros."""

    def __init__(self, d, AXs, As):
        super().__init__()
        k = len(AXs)
        self.AXs = AXs
        self.As = As
        self.l1 = nn.Linear(d * (1 + k), HIDDEN)
        self.l2 = nn.Linear(HIDDEN * (1 + k), 2)

    def forward(self, X):
        parts = [F.dropout(X, DROP, self.training)]
        parts += [F.dropout(AX, DROP, self.training) for AX in self.AXs]
        h = F.relu(self.l1(torch.cat(parts, 1)))
        hd = F.dropout(h, DROP, self.training)
        parts = [hd] + [torch.sparse.mm(A, hd) for A in self.As]
        return self.l2(torch.cat(parts, 1))


class CSNALayer(nn.Module):
    """Cost-sensitive neighbour aggregation (lite). Softmax weights over the receiver's neighbours
    (self loop included): con from s_ij = sigmoid(-||W_g h_i - W_g h_j||), dis from 1 - s_ij."""

    def __init__(self, din, dout):
        super().__init__()
        self.dout = dout
        self.g = nn.Linear(din, PROJ, bias=False)
        self.con = nn.Linear(din, dout)
        self.dis = nn.Linear(din, dout)
        self.slf = nn.Linear(din, dout)
        self.gam = nn.Linear(3 * dout, 3)
        with torch.no_grad():
            self.gam.bias.copy_(torch.tensor([0.0, 0.0, 1.0]))

    def forward(self, h, recv, send, n):
        z = self.g(h)
        diff = z[recv] - z[send]
        gdist = torch.sqrt((diff * diff).sum(1) + 1e-12)
        s = torch.sigmoid(-gdist)
        e_con = torch.exp(s)
        e_dis = torch.exp(1.0 - s)
        den_con = e_con.new_zeros(n).index_add(0, recv, e_con)
        den_dis = e_dis.new_zeros(n).index_add(0, recv, e_dis)
        con = e_con / den_con[recv]
        dis = e_dis / den_dis[recv]
        h_con = h.new_zeros(n, self.dout).index_add(0, recv, con.unsqueeze(1) * self.con(h)[send])
        h_dis = h.new_zeros(n, self.dout).index_add(0, recv, dis.unsqueeze(1) * self.dis(h)[send])
        h_self = self.slf(h)
        gam = torch.softmax(self.gam(torch.cat([h_con, h_dis, h_self], 1)), 1)
        out = gam[:, :1] * h_con + gam[:, 1:2] * h_dis + gam[:, 2:] * h_self
        return out, con


class CSNANet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, HIDDEN)
        self.l1 = CSNALayer(HIDDEN, HIDDEN)
        self.l2 = CSNALayer(HIDDEN, 2)
        self.last_w = None

    def forward(self, X, recv, send, deg, n):
        h = F.relu(self.proj(F.dropout(X, DROP, self.training)))
        o1, con1 = self.l1(F.dropout(h, DROP, self.training), recv, send, n)
        # first-layer edge weight: con weight times the receiver's neighbour count (rows comparable)
        self.last_w = (con1 * deg[recv]).detach()
        o2, _ = self.l2(F.dropout(F.relu(o1), DROP, self.training), recv, send, n)
        return {"z": o2}


class RelLayer(nn.Module):
    """ReMiBot clean-branch layer, eq. (6)-(7): a_i = sum_r sum_j q_ji W_r h_j / max(sum q, 1);
    h' = LeakyReLU(a + W_0 h + b). W_r is relation-specific (one linear per relation)."""

    def __init__(self, din, dout, R):
        super().__init__()
        self.lins = nn.ModuleList([nn.Linear(din, dout, bias=False) for _ in range(R)])
        self.w0 = nn.Linear(din, dout)

    def forward(self, h, recv, send, rt, q, sumq, n):
        Hr = torch.stack([lin(h) for lin in self.lins], 0)          # R x n x dout
        msg = q.unsqueeze(1) * Hr[rt, send]
        a = Hr.new_zeros(n, Hr.shape[2]).index_add(0, recv, msg) / sumq.unsqueeze(1)
        return F.leaky_relu(a + self.w0(h))


class DualNet(nn.Module):
    """ReMiBot-style dual branch (equations (3)-(18)). Flags select the variant:
      cw_open : scorer off (q = 1), clean branch only.
      cw      : scorer + clean branch.
      remibot : scorer + clean branch + mismatch branch + gated residual fusion.
    Messages use directed entries in both directions; q is computed per entry, not symmetrised."""

    def __init__(self, d, R, scorer, suspicious, fusion):
        super().__init__()
        self.R, self.scorer, self.suspicious, self.fusion = R, scorer, suspicious, fusion
        self.h0 = nn.Linear(d, HIDDEN)
        self.emb = nn.Embedding(R, 16)
        if scorer:
            self.wq = nn.Linear(HIDDEN, 32)
            self.me = nn.Sequential(nn.Linear(4 * 32 + 16, 32), nn.LeakyReLU(), nn.Linear(32, 1))
            self.b_r = nn.Parameter(torch.zeros(R))
            self.l_r = nn.Parameter(torch.zeros(R))
        self.c1 = RelLayer(HIDDEN, HIDDEN, R)
        self.c2 = RelLayer(HIDDEN, HIDDEN, R)
        self.zc = nn.Linear(HIDDEN, 2)
        if suspicious:
            self.wp = nn.Linear(HIDDEN, 32)
            self.ms = nn.Sequential(nn.Linear(4 * 32 + 16, 32), nn.LeakyReLU(), nn.Linear(32, 64))
            self.w0s = nn.Linear(HIDDEN, 64)
            self.zs = nn.Linear(64, 2)
            self.delta = nn.Linear(64, 2)
            self.eta = nn.Parameter(torch.zeros(1))
        if fusion:
            self.mg = nn.Sequential(nn.Linear(4 * 64, 32), nn.LeakyReLU(), nn.Linear(32, 1))
        self.last_w = None

    def forward(self, X, recv, send, rt, n):
        T = self.training
        h0 = F.leaky_relu(self.h0(F.dropout(X, DROP, T)))
        hd = F.dropout(h0, DROP, T)
        E = len(recv)
        rt_t = rt
        if self.scorer:
            ht = F.leaky_relu(self.wq(hd))
            src, tgt = ht[send], ht[recv]
            desc = torch.cat([src, tgt, src - tgt, src * tgt, self.emb(rt_t)], 1)
            s = self.me(desc).squeeze(1)
            tau = torch.clamp(torch.exp(self.l_r), 0.25, 4.0)
            q = torch.sigmoid(s / tau[rt_t] + self.b_r[rt_t])
        else:
            q = X.new_ones(E)
        sumq = q.new_zeros(n).index_add(0, recv, q).clamp_min(1.0)
        hc = self.c1(hd, recv, send, rt_t, q, sumq, n)
        hc = self.c2(F.dropout(hc, DROP, T), recv, send, rt_t, q, sumq, n)
        out = {"q": q}
        zc = self.zc(hc)
        out["zc"] = zc
        if not self.suspicious:
            out["z"] = zc
            return out
        p = F.leaky_relu(self.wp(hd))
        p_t, p_s = p[recv], p[send]                                   # target first
        m = torch.cat([p_t, p_s, p_t - p_s, p_t * p_s, self.emb(rt_t)], 1)
        one_m = 1.0 - q
        msg = one_m.unsqueeze(1) * self.ms(m)
        sum1 = one_m.new_zeros(n).index_add(0, recv, one_m).clamp_min(1.0)
        a_s = msg.new_zeros(n, 64).index_add(0, recv, msg) / sum1.unsqueeze(1)
        hs = F.leaky_relu(a_s + self.w0s(hd))
        zs = self.zs(hs)
        out["zs"] = zs
        if not self.fusion:
            out["z"] = zc
            return out
        u = torch.cat([hc, hs, (hc - hs).abs(), hc * hs], 1)
        g = torch.sigmoid(self.mg(u)).squeeze(1)
        out["g"] = g
        out["z"] = zc + (1.0 - g).unsqueeze(1) * torch.sigmoid(self.eta) * self.delta(hs)
        return out


# ----------------------------------------------------------------------------- training

def _cw_weights(y_tr):
    cnt = np.bincount(y_tr, minlength=2).astype(np.float64)
    w = torch.tensor(1.0 / cnt, dtype=torch.float32)
    return w / w.sum()


def train(model_name, data, split, seed, rels=None, epochs=EPOCHS, raw=False, device="cpu"):
    """Train one model. rels: relation indices (None = all). raw=True skips standardisation.
    Returns metrics, val/test probabilities and, for edge models, per-entry weights with entries."""
    if model_name not in MODELS:
        raise ValueError(f"unknown model {model_name}")
    if model_name.startswith("purge_"):
        raise ValueError("purge models are run by run_relations.run_purge (they retrain gcn/sage on purged edges)")
    tr, va, te = [np.asarray(s) for s in split]
    y = data["y"]
    n = len(y)
    et = data["edge_type"]
    all_rels = list(range(len(data["rel_names"])))
    rels = all_rels if rels is None else [int(r) for r in rels]
    mask = np.isin(et, rels)
    R = len(data["rel_names"])

    torch.manual_seed(seed)
    Xnp = data["X"] if raw else standardise(data["X"], tr)
    X = torch.from_numpy(np.ascontiguousarray(Xnp, dtype=np.float32)).to(device)
    d = X.shape[1]
    yt = torch.from_numpy(y).to(device)
    trT = torch.from_numpy(tr).to(device)
    recv_np = send_np = None
    dual = model_name in DUAL_MODELS

    if model_name == "mlp":
        model = MLP(d)
        fwd = lambda: {"z": model(X)}
    elif model_name in ("gcn", "oracle"):
        recv, send, _ = sym_entries(data, mask, self_loop=True,
                                    same_class_only=(model_name == "oracle"))
        A = row_mean_op(recv, send, n, device)
        model = MeanNet(d, torch.sparse.mm(A, X), A)
        fwd = lambda: {"z": model()}
    elif model_name == "sage":
        recv, send, _ = sym_entries(data, mask)
        A = row_mean_op(recv, send, n, device)
        model = MultiNet(d, [torch.sparse.mm(A, X)], [A])
        fwd = lambda: {"z": model(X)}
    elif model_name == "dir":
        s, t = directed_pairs(data["edge_index"], mask, n)
        A_in = row_mean_op(t, s, n, device)     # row i averages j with j -> i
        A_out = row_mean_op(s, t, n, device)    # row i averages j with i -> j
        model = MultiNet(d, [torch.sparse.mm(A_in, X), torch.sparse.mm(A_out, X)], [A_in, A_out])
        fwd = lambda: {"z": model(X)}
    elif model_name == "multi":
        As, AXs = [], []
        for r in rels:
            recv, send, _ = sym_entries(data, et == r)
            A = row_mean_op(recv, send, n, device)
            As.append(A)
            AXs.append(torch.sparse.mm(A, X))
        model = MultiNet(d, AXs, As)
        fwd = lambda: {"z": model(X)}
    elif model_name == "csna":
        recv, send, _ = sym_entries(data, mask, self_loop=True)
        recv_np, send_np = recv, send
        deg = torch.from_numpy(np.bincount(recv, minlength=n).astype(np.float32)).to(device)
        rt_, st_ = torch.from_numpy(recv).to(device), torch.from_numpy(send).to(device)
        model = CSNANet(d)
        fwd = lambda: model(X, rt_, st_, deg, n)
    else:  # cw, cw_open, remibot
        recv, send, rtype = typed_sym_entries(data, rels)
        recv_np, send_np = recv, send
        rt_ = torch.from_numpy(recv).to(device)
        st_ = torch.from_numpy(send).to(device)
        rtt = torch.from_numpy(rtype).to(device)
        model = DualNet(d, R, scorer=(model_name != "cw_open"),
                        suspicious=(model_name == "remibot"), fusion=(model_name == "remibot"))
        fwd = lambda: model(X, rt_, st_, rtt, n)

    trm = np.zeros(n, bool); trm[tr] = True
    vam = np.zeros(n, bool); vam[va] = True
    tem = np.zeros(n, bool); tem[te] = True
    w = _cw_weights(y[tr]).to(device)

    if dual and model_name != "cw_open":
        # edge supervision: train-train directed entries only; labels of val/test nodes never enter
        eidx = np.where(trm[recv] & trm[send])[0]
        assert trm[recv[eidx]].all() and trm[send[eidx]].all(), "edge loss touches non-training nodes"
        assert not (vam[recv[eidx]] | vam[send[eidx]] | tem[recv[eidx]] | tem[send[eidx]]).any(), \
            "val/test labels entered the edge loss"
        eidx_t = torch.from_numpy(eidx).to(device)
        t_e = torch.from_numpy(np.where(y[recv[eidx]] == y[send[eidx]], 0.85, 0.15).astype(np.float32)).to(device)

    def loss_of(out):
        ce = F.cross_entropy(out["z"][trT], yt[trT], weight=w)
        if model_name not in DUAL_MODELS or model_name == "cw_open":
            return ce
        q = out["q"]
        qc = q[eidx_t].clamp(1e-6, 1 - 1e-6)
        edge = F.binary_cross_entropy(qc, t_e)
        bal = (q.mean() - 0.80) ** 2
        loss = ce + 0.20 * edge + 0.05 * bal
        if model_name == "remibot":
            aux = 0.5 * (F.cross_entropy(out["zc"][trT], yt[trT], weight=w)
                         + F.cross_entropy(out["zs"][trT], yt[trT], weight=w))
            gate = (out["g"].mean() - 0.85) ** 2
            loss = loss + 0.05 * aux + 0.05 * gate
        return loss

    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    best, best_state, best_ep = -1.0, None, -1
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_of(fwd())
        loss.backward()
        opt.step()
        if (ep + 1) % EVAL_EVERY == 0:
            model.eval()
            with torch.no_grad():
                pred = fwd()["z"].argmax(1).cpu().numpy()
            v = f1_score(y[va], pred[va], average="macro")
            if v > best:
                best = v
                best_ep = ep + 1
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out = fwd()
    logits = out["z"]
    prob = torch.softmax(logits, 1)[:, 1].cpu().numpy()
    pred = logits.argmax(1).cpu().numpy()
    res = {
        "test_macro_f1": float(f1_score(y[te], pred[te], average="macro")),
        "test_bal_acc": float(balanced_accuracy_score(y[te], pred[te])),
        "test_ap": float(average_precision_score(y[te], prob[te])),
        "val_macro_f1": float(f1_score(y[va], pred[va], average="macro")),
        "best_epoch": int(best_ep),
        "test_acc": float((pred[te] == y[te]).mean()),
        "test_bot_f1": float(f1_score(y[te], pred[te], pos_label=1)),
        "val_prob": prob[va],
        "test_prob": prob[te],
        "prob_all": prob,
    }
    if model_name == "csna":
        res["edge_recv"], res["edge_send"] = recv_np, send_np
        res["edge_w"] = model.last_w.cpu().numpy().astype(np.float64)
    elif model_name in ("cw", "remibot"):
        res["edge_recv"], res["edge_send"] = recv_np, send_np
        res["edge_w"] = out["q"].detach().cpu().numpy().astype(np.float64)
    return res


# ----------------------------------------------------------------------------- E5 (Amendment 5)
# Ego mixed (gcn) vs separate (sage), full neighbourhood vs 10 sampled neighbours per node.
# Trained on the clean graph; the graph seen at test time is supplied by the caller (see run_relations).

E5_K = 10
E5_NAMES = ("mlp", "e5_gcn_full", "e5_gcn_s10", "e5_sage_full", "e5_sage_s10")


def sample_entries(recv, send, k, rng):
    """Keep at most k random entries per receiver."""
    if len(recv) == 0:
        return recv, send
    key = rng.random(len(recv))
    order = np.lexsort((key, recv))
    r_sorted = recv[order]
    starts = np.r_[0, np.flatnonzero(np.diff(r_sorted)) + 1]
    group_start = np.repeat(starts, np.diff(np.r_[starts, len(r_sorted)]))
    rank = np.arange(len(r_sorted)) - group_start
    keep = order[rank < k]
    return recv[keep], send[keep]


def e5_operator(name, data, rel, n, rng, device="cpu"):
    recv, send, _ = sym_entries(data, data["edge_type"] == rel)
    if name.endswith("s10"):
        recv, send = sample_entries(recv, send, E5_K, rng)
    if "gcn" in name:
        ar = np.arange(n, dtype=np.int64)
        recv = np.r_[recv, ar]
        send = np.r_[send, ar]
    return row_mean_op(recv, send, n, device)


class E5Gcn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.l1 = nn.Linear(d, HIDDEN)
        self.l2 = nn.Linear(HIDDEN, 2)

    def forward(self, X, A):
        h = F.relu(self.l1(F.dropout(torch.sparse.mm(A, X), DROP, self.training)))
        return self.l2(torch.sparse.mm(A, F.dropout(h, DROP, self.training)))


class E5Sage(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.l1 = nn.Linear(2 * d, HIDDEN)
        self.l2 = nn.Linear(2 * HIDDEN, 2)

    def forward(self, X, A):
        AX = torch.sparse.mm(A, X)
        h = F.relu(self.l1(torch.cat([F.dropout(X, DROP, self.training),
                                      F.dropout(AX, DROP, self.training)], 1)))
        hd = F.dropout(h, DROP, self.training)
        return self.l2(torch.cat([hd, torch.sparse.mm(A, hd)], 1))


def e5_eval_logits(name, model, X, data, rel, seed, device="cpu"):
    """Logits for every node on the graph in `data`. The sampled variants use one fixed draw per seed."""
    model.eval()
    with torch.no_grad():
        if name == "mlp":
            return model(X)
        n = len(data["y"])
        rng = np.random.default_rng(seed + 777)
        A = e5_operator(name, data, rel, n, rng, device)
        return model(X, A)


def train_e5(name, data, split, seed, rel, epochs=EPOCHS, device="cpu"):
    """Train an E5 model on the clean graph (relation `rel`). Model selection uses the clean validation
    macro-F1 only. Returns the trained model, the standardised features and training diagnostics."""
    if name not in E5_NAMES:
        raise ValueError(name)
    tr, va, te = [np.asarray(s) for s in split]
    y = data["y"]
    n = len(y)
    torch.manual_seed(seed)
    # C order as in train(): dropout masks follow the memory layout, so the order must match
    X = torch.from_numpy(np.ascontiguousarray(standardise(data["X"], tr), dtype=np.float32)).to(device)
    d = X.shape[1]
    yt = torch.from_numpy(y).to(device)
    trT = torch.from_numpy(tr).to(device)
    if name == "mlp":
        model = MLP(d)
        fixed_A = None
    else:
        model = E5Gcn(d) if "gcn" in name else E5Sage(d)
        fixed_A = None if name.endswith("s10") else e5_operator(name, data, rel, n, None, device)
    w = _cw_weights(y[tr]).to(device)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    best, best_state, best_ep = -1.0, None, -1
    for ep in range(epochs):
        model.train()
        if name == "mlp":
            logits = model(X)
        else:
            A = fixed_A if fixed_A is not None else e5_operator(
                name, data, rel, n, np.random.default_rng(seed * 1000003 + ep), device)
            logits = model(X, A)
        opt.zero_grad()
        F.cross_entropy(logits[trT], yt[trT], weight=w).backward()
        opt.step()
        if (ep + 1) % EVAL_EVERY == 0:
            pred = e5_eval_logits(name, model, X, data, rel, seed, device).argmax(1).cpu().numpy()
            v = f1_score(y[va], pred[va], average="macro")
            if v > best:
                best, best_ep = v, ep + 1
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, X, dict(val_macro_f1=float(best), best_epoch=int(best_ep))
