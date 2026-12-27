#!/usr/bin/env python3
"""Pilot of the paper 3 actions and detectors (see DESIGN.md).

usage: pilot.py POP SEED OUT.jsonl [--selftest]
  POP: hond | uae, reads $DATA_DIR/POP_rec.npz written by records.py.
  One JSON line per (detector, attack, strength). Stage times and peak memory go to stderr.
  --selftest: no detector training (sim only); the construction checks are asserted.
"""
import argparse
import json
import math
import os
import resource
import sys
import time
import zlib

import numpy as np
import scipy.sparse as sp

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "paper2", "experiments")))
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import models as M  # noqa: E402
import defence as D  # noqa: E402
from records import build_layers  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
C_LIST = (0.5, 1.0, 2.0)
D_LIST = (0.25, 0.5, 0.75)
STRATS = ("random", "mid", "shadow")
MID_LO, MID_HI = 10, 90
ATTACKS = ([("clean", 0.0)] + [(s, c) for s in STRATS for c in C_LIST]
           + [("drop", d) for d in D_LIST] + [("edge", c) for c in C_LIST])
DET_KIND = {"mlp": "mlp", "sage_rt": "sage", "sage_crt": "sage", "multi": "multi", "multi_aug": "multi"}
LAYER = {"sage_rt": 0, "sage_crt": 3}
QS = {"fpr5": 0.95, "fpr1": 0.99}
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(HERE, "data"))


# ----------------------------------------------------------------------------- helpers
class Timer(dict):
    def __call__(self, name):
        return _Span(self, name)


class _Span:
    def __init__(self, d, n):
        self.d, self.n = d, n

    def __enter__(self):
        self.t = time.perf_counter()

    def __exit__(self, *e):
        self.d[self.n] = self.d.get(self.n, 0.0) + time.perf_counter() - self.t


def J(x):
    """JSON-safe rounded float; None for None or non-finite."""
    if x is None:
        return None
    x = float(x)
    return round(x, 6) if math.isfinite(x) else None


def split(y, seed):
    """Stratified 50/20/30 train/validation/test."""
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.5, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.6, stratify=y[rest], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)


def pair_codes(rec, pool=None):
    """Distinct (account, item) codes of retweet records, optionally restricted to pool accounts."""
    NIP = int(rec["n_items"]) + 1
    s = rec["item"] >= 0
    if pool is not None:
        s = s & pool[rec["acc"]]
    return np.unique(rec["acc"][s] * NIP + rec["item"][s])


def networks(layers, K):
    """Symmetrised unique undirected entries per layer: list of (recv, send)."""
    out = []
    for s, t in layers:
        a, b = M.undirected_pairs(np.vstack([s, t]).astype(np.int64), np.ones(s.size, bool), K)
        out.append((np.r_[a, b].astype(np.int64), np.r_[b, a].astype(np.int64)))
    return out


def sage_graph(NET, k):
    r, s = NET[k]
    return torch.from_numpy(r), torch.from_numpy(s)


def multi_graph(NET, K):
    return [M.row_mean_op(r, s, K) for r, s in NET]


def take(rec, keep):
    """Record table restricted to keep (bool over records)."""
    hl, ml = np.diff(rec["hoff"]), np.diff(rec["moff"])
    out = dict(rec)
    for k in ("acc", "rtu", "item", "reply", "time"):
        if k in rec:
            out[k] = rec[k][keep]
    out["hidx"] = rec["hidx"][np.repeat(keep, hl)]
    out["hoff"] = np.r_[0, np.cumsum(hl[keep])].astype(np.int64)
    out["midx"] = rec["midx"][np.repeat(keep, ml)]
    out["moff"] = np.r_[0, np.cumsum(ml[keep])].astype(np.int64)
    return out


def append(rec, acc, src):
    """One new retweet per entry: author acc; rtu, hashtags and mentions copied from record src."""
    hl, ml = np.diff(rec["hoff"]), np.diff(rec["moff"])
    hidx = [rec["hidx"][rec["hoff"][s]:rec["hoff"][s + 1]] for s in src]
    midx = [rec["midx"][rec["moff"][s]:rec["moff"][s + 1]] for s in src]
    out = dict(rec)
    out["acc"] = np.r_[rec["acc"], acc].astype(np.int64)
    out["rtu"] = np.r_[rec["rtu"], rec["rtu"][src]].astype(np.int64)
    out["item"] = np.r_[rec["item"], rec["item"][src]].astype(np.int64)
    out["reply"] = np.r_[rec["reply"], np.full(acc.size, -1)].astype(np.int64)
    out["hidx"] = np.concatenate([rec["hidx"]] + hidx).astype(np.int64)
    out["hoff"] = np.r_[rec["hoff"], rec["hoff"][-1] + np.cumsum(hl[src])].astype(np.int64)
    out["midx"] = np.concatenate([rec["midx"]] + midx).astype(np.int64)
    out["moff"] = np.r_[rec["moff"], rec["moff"][-1] + np.cumsum(ml[src])].astype(np.int64)
    return out


def first_source(rec, pool):
    """Record index of the first record of each item by a pool account (-1 if none)."""
    s = np.nonzero((rec["item"] >= 0) & pool[rec["acc"]])[0]
    first = np.full(int(rec["n_items"]), -1, np.int64)
    u, idx = np.unique(rec["item"][s], return_index=True)
    first[u] = s[idx]
    return first


def pick(rng, k, cand, taken):
    """Up to k distinct items from cand (with repetition in cand = weighting), skipping taken."""
    out, seen = [], set(taken)
    if cand.size == 0 or k == 0:
        return out
    for _ in range(100):
        need = k - len(out)
        if need <= 0:
            break
        for x in cand[rng.integers(0, cand.size, size=3 * need + 8)].tolist():
            if x not in seen:
                seen.add(x)
                out.append(x)
                if len(out) == k:
                    break
    return out


def shadow_pick(rng, k, taken, accs, by):
    """Copy the retweets of one random genuine account, then the next, until k extra."""
    out, seen = [], set(taken)
    for g in rng.permutation(accs).tolist():
        for x in rng.permutation(by[g]).tolist():
            if x not in seen:
                seen.add(x)
                out.append(x)
                if len(out) == k:
                    return out
    return out


def cover(rec, strat, c, att, n_pay, pool, rng):
    """Extra retweets by attackers att, each ceil(c n_i) drawn from pool accounts' retweets (strat in STRATS)."""
    NI = int(rec["n_items"])
    NIP = NI + 1
    codes = pair_codes(rec, pool)
    pa, pi = codes // NIP, codes % NIP
    own = pair_codes(rec)
    oa, oi = own // NIP, own % NIP
    m = np.isin(oa, att)
    taken = {int(i): set() for i in att.tolist()}
    for a_, x in zip(oa[m].tolist(), oi[m].tolist()):
        taken[a_].add(x)
    cand, accs, by = None, None, None
    if strat == "random":
        cand = pi
    elif strat == "mid":
        cnt = np.bincount(pi, minlength=NI)
        cand = np.nonzero((cnt >= MID_LO) & (cnt <= MID_HI))[0]
    else:
        o = np.argsort(pa, kind="stable")
        pa_s, pi_s = pa[o], pi[o]
        accs, st = np.unique(pa_s, return_index=True)
        ends = np.r_[st[1:], pa_s.size]
        by = {int(g): pi_s[s:e].tolist() for g, s, e in zip(accs, st, ends)}
    A_, I_ = [], []
    short = target = 0
    for i in att.tolist():
        k = math.ceil(c * n_pay[i])
        target += k
        if k == 0:
            continue
        picks = shadow_pick(rng, k, taken[i], accs, by) if strat == "shadow" else pick(rng, k, cand, taken[i])
        short += k - len(picks)
        A_ += [i] * len(picks)
        I_ += picks
    A_ = np.array(A_, np.int64)
    I_ = np.array(I_, np.int64)
    first = first_source(rec, pool)
    src = first[I_]
    assert (src >= 0).all()
    new = append(rec, A_, src)
    return new, {"added": int(A_.size), "short": int(short), "target": int(target),
                 "items": np.unique(I_), "src": src}


def drop(rec, d, att, n_pay, rng):
    """Each attacker stops issuing round(d n_i) of its payload pairs; all records of a dropped pair go."""
    NIP = int(rec["n_items"]) + 1
    codes = pair_codes(rec)
    a, it = codes // NIP, codes % NIP
    m = np.isin(a, att)
    pa, pi = a[m], it[m]
    dc, target = [], 0
    for i in att.tolist():
        k = int(math.floor(d * n_pay[i] + 0.5))
        target += k
        if k:
            dc += (i * NIP + rng.choice(pi[pa == i], k, replace=False)).tolist()
    dc = np.array(dc, np.int64)
    rec_code = np.where(rec["item"] >= 0, rec["acc"] * NIP + rec["item"], -1)
    keep = ~np.isin(rec_code, dc)
    return take(rec, keep), {"pairs": int(dc.size), "records": int((~keep).sum()), "target": int(target)}


def edge_entries(att, n_pay, c, gen_all, rng):
    """One-way entries (receiver = attacker, sender = random genuine account), ceil(c n_i) per attacker."""
    rv, sd = [], []
    for i in att.tolist():
        k = math.ceil(c * n_pay[i])
        if k:
            k = min(k, gen_all.size)      # cannot exceed the number of genuine accounts
            rv += [i] * k
            sd += rng.choice(gen_all, k, replace=False).tolist()
    return np.array(rv, np.int64), np.array(sd, np.int64)


def sim_score(rec, chunk=512):
    """Mean of the ten largest TF-IDF cosines between accounts' retweeted-tweet lists (0 padding)."""
    K, NI = len(rec["y"]), int(rec["n_items"])
    codes = pair_codes(rec)
    NIP = NI + 1
    a, it = codes // NIP, codes % NIP
    n_rt = np.unique(a).size
    df = np.bincount(it, minlength=NI)
    idf = np.log(n_rt / np.maximum(df, 1))
    keep = df[it] >= 2
    a, it = a[keep], it[keep]
    W = sp.csr_matrix((idf[it], (a, it)), shape=(K, NI))
    nrm = np.sqrt(np.asarray(W.multiply(W).sum(1)).ravel())
    nrm[nrm == 0] = 1.0
    Wn = (sp.diags(1.0 / nrm) @ W).tocsr()
    WT = Wn.T.tocsr()
    out = np.zeros(K)
    for s0 in range(0, K, chunk):
        s1 = min(K, s0 + chunk)
        Cb = (Wn[s0:s1] @ WT).toarray()
        Cb[np.arange(s1 - s0), np.arange(s0, s1)] = 0.0
        out[s0:s1] = np.partition(Cb, K - 10, axis=1)[:, K - 10:].sum(1) / 10.0
    return out


def nb_stats(pairs, att, y, K):
    """Mean over attackers of genuine and operation neighbours in an undirected network."""
    a, b = pairs
    e, o = np.r_[a, b], np.r_[b, a]
    m = np.zeros(K, bool)
    m[att] = True
    sel = m[e]
    g = np.bincount(e[sel & (y[o] == 0)], minlength=K)[att]
    p = np.bincount(e[sel & (y[o] == 1)], minlength=K)[att]
    return (J(g.mean()) if att.size else None), (J(p.mean()) if att.size else None)


def incidence(rec, layer):
    """Account by item (layer 3) or by hashtag (layer 4) incidence, for co-occurrence checks."""
    K = len(rec["y"])
    if layer == 3:
        s = rec["item"] >= 0
        a, b, n = rec["acc"][s], rec["item"][s], int(rec["n_items"])
    else:
        a = rec["acc"][np.repeat(np.arange(rec["acc"].size), np.diff(rec["hoff"]))]
        b, n = rec["hidx"], int(rec["n_tags"])
    return sp.csr_matrix((np.ones(a.size), (a, b)), shape=(K, n))


# ----------------------------------------------------------------------------- detectors
class Multi(nn.Module):
    """GraphSAGE with one neighbour mean per network (2 layers); dropout as defence.Sage."""

    def __init__(self, d, k=5):
        super().__init__()
        self.l1 = nn.Linear(d * (1 + k), M.HIDDEN)
        self.l2 = nn.Linear(M.HIDDEN * (1 + k), 2)

    def forward(self, X, ops):
        dr = lambda x: F.dropout(x, M.DROP, self.training)  # noqa: E731
        h = F.relu(self.l1(torch.cat([dr(X)] + [dr(torch.sparse.mm(A, X)) for A in ops], 1)))
        hd = dr(h)
        o = self.l2(torch.cat([hd] + [torch.sparse.mm(A, hd) for A in ops], 1))
        return o[:, 1] - o[:, 0]


def build(kind, d):
    return M.MLP(d) if kind == "mlp" else D.Sage(d) if kind == "sage" else Multi(d)


def margin(kind, net, X, g):
    if kind == "mlp":
        o = net(X)
        return o[:, 1] - o[:, 0]
    if kind == "sage":
        return net(X, g[0], g[1])
    return net(X, g)


def score(kind, net, X, g):
    net.eval()
    with torch.no_grad():
        return margin(kind, net, X, g).numpy()


def fit(kind, X, y, tr, va, G0, aug, seed):
    """Paper 2 protocol. aug: list of pre-built training networks; each epoch uses G0 with probability 1/2."""
    torch.manual_seed(seed)
    net = build(kind, X.shape[1])
    w = M._cw_weights(y[tr])
    w = w / w.min()
    yt = torch.from_numpy(y).float()
    trT = torch.from_numpy(tr)
    sw = torch.where(yt[trT] > 0, w[1], w[0])
    sw = sw / sw.mean()
    opt = torch.optim.Adam(net.parameters(), lr=M.LR, weight_decay=M.WD)
    rng = np.random.default_rng([seed, 77])
    best, state = -1.0, None
    for ep in range(1, M.EPOCHS + 1):
        net.train()
        g = G0
        if aug and rng.random() >= 0.5:
            g = aug[rng.integers(len(aug))]
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(margin(kind, net, X, g)[trT], yt[trT], weight=sw)
        loss.backward()
        opt.step()
        if ep % M.EVAL_EVERY == 0:
            p = score(kind, net, X, G0)
            v = f1_score(y[va], p[va] > 0, average="macro")
            if v > best:
                best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    return net


# ----------------------------------------------------------------------------- checks (selftest)
def check_cover(rec_c, rec_a, L_c, L_a, att, y, K, info, C0, NIP):
    """Construction checks for a cover attack (asserts)."""
    codes_a = pair_codes(rec_a)
    assert np.isin(C0, codes_a).all(), "cover removed a payload pair"
    assert codes_a.size - C0.size == info["target"] - info["short"], "added pairs != sum ceil - shortfall"
    gen = y == 0
    report = {}
    for k in range(5):
        s0, t0 = L_c[k]
        s1, t1 = L_a[k]
        new = np.isin(s1 * K + t1, s0 * K + t0, invert=True)
        ns, nt = s1[new], t1[new]
        if k < 3:
            assert np.isin(ns, att).all(), "new edge without an attacker source"
            continue
        gg = gen[ns] & gen[nt]
        none_att = ~np.isin(ns, att) & ~np.isin(nt, att)
        chk = np.nonzero(gg | none_att)[0]
        A = incidence(rec_c, k)
        ok = np.asarray(A[ns[chk]].multiply(A[nt[chk]]).sum(1)).ravel() > 0
        assert ok.all(), "new co-use edge without a shared item/hashtag in the clean data"
        report[f"layer{k}_new_gen_gen_all_cooccur_clean"] = int(gg.sum())
        report[f"layer{k}_new_without_attacker"] = int(none_att.sum())
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pop", choices=["hond", "uae"])
    ap.add_argument("seed", type=int)
    ap.add_argument("out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    ST, seed = a.selftest, a.seed
    TT = Timer()
    d = np.load(os.path.join(DATA_DIR, f"{a.pop}_rec.npz"))
    rec = {k: d[k] for k in d.files}
    y = rec["y"]
    K = len(y)
    NIP = int(rec["n_items"]) + 1
    tr, va, te = split(y, seed)
    is_tr = np.zeros(K, bool)
    is_tr[tr] = True
    is_va = np.zeros(K, bool)
    is_va[va] = True
    is_te = np.zeros(K, bool)
    is_te[te] = True
    op = y == 1
    test_op = te[op[te]]
    tr_op = tr[op[tr]]
    gen_te = te[~op[te]]
    gen_va = va[~op[va]]
    gen_all = np.nonzero(~op)[0]
    pool_all = ~op
    pool_tr = (~op) & is_tr
    nret = np.bincount(rec["acc"][rec["item"] >= 0], minlength=K)
    C0 = pair_codes(rec)
    n_pay = np.bincount(C0 // NIP, minlength=K)
    PAY = C0[np.isin(C0 // NIP, test_op)]
    P = PAY.size
    att = test_op[n_pay[test_op] > 0]
    print(f"[{a.pop} {seed}] K={K} train={tr.size} val={va.size} test={te.size} "
          f"test_op={test_op.size} attackers={att.size} payload={P}", file=sys.stderr)

    with TT("build_clean"):
        L = build_layers(rec, seed)
        NET = networks(L, K)
        pairs_c = M.undirected_pairs(np.vstack(L[3]).astype(np.int64), np.ones(L[3][0].size, bool), K)
    X = torch.from_numpy(M.standardise(rec["X"], tr))

    # training copies for multi_aug: train operation accounts only, cover from genuine training accounts only
    COPY_OPS, copy_info = [], []
    for k in range(4):
        with TT("copies"):
            rng = np.random.default_rng([seed, 500 + k])
            half = tr_op[(n_pay[tr_op] > 0) & (rng.random(tr_op.size) < 0.5)]
            strat = STRATS[rng.integers(len(STRATS))]
            c = C_LIST[rng.integers(len(C_LIST))]
            rk, info = cover(rec, strat, c, half, n_pay, pool_tr, rng)
            if ST:
                assert pool_tr[rec["acc"][info["src"]]].all() and not (is_va | is_te)[rec["acc"][info["src"]]].any()
            copy_info.append({"strategy": strat, "c": c, "attackers": int(half.size),
                              "added": info["added"], "short": info["short"]})
            if not ST:
                COPY_OPS.append(multi_graph(networks(build_layers(rk, seed), K), K))

    nets = {}
    if not ST:
        for name, aug in (("mlp", None), ("sage_rt", None), ("sage_crt", None),
                          ("multi", None), ("multi_aug", COPY_OPS)):
            with TT("train:" + name):
                kind = DET_KIND[name]
                G0 = None if kind == "mlp" else sage_graph(NET, LAYER[name]) if kind == "sage" else multi_graph(NET, K)
                nets[name] = fit(kind, X, y, tr, va, G0, aug, seed)

    def scores(NET_a, rec_a, sim_ok):
        out = {}
        if nets:
            ops = None
            for name, net in nets.items():
                kind = DET_KIND[name]
                if kind == "multi":
                    ops = ops or multi_graph(NET_a, K)
                    g = ops
                else:
                    g = sage_graph(NET_a, LAYER[name]) if kind == "sage" else None
                out[name] = score(kind, net, X, g)
        out["sim"] = sim_score(rec_a) if sim_ok else None
        return out

    with TT("score_clean"):
        S0 = scores(NET, rec, True)
    thr = {n: {q: float(np.quantile(s[gen_va], v)) for q, v in QS.items()} for n, s in S0.items()}
    f1c = {}
    for n, s in S0.items():
        dec = s > (thr["sim"]["fpr5"] if n == "sim" else 0.0)
        f1c[n] = f1_score(y[te], dec[te], average="macro")

    out = open(a.out, "w")
    if ST:
        print("selftest copies:", json.dumps(copy_info), file=sys.stderr)
    for aname, s in ATTACKS:
        tag = f"{aname}@{s}"
        er = es = None
        info = {}
        with TT("build_attack"):
            if aname == "clean":
                rec_a, NET_a, L_a = rec, NET, L
            elif aname == "edge":
                rng = np.random.default_rng([seed, zlib.crc32(b"edge"), int(round(s * 100))])
                er, es = edge_entries(att, n_pay, s, gen_all, rng)
                NET_a = [(np.r_[r, er], np.r_[sd, es]) if k in (0, 3) else (r, sd) for k, (r, sd) in enumerate(NET)]
                rec_a, L_a = rec, L
                info = {"edges": int(er.size), "short": int(np.ceil(s * n_pay[att]).sum() - er.size)}
                if ST:
                    assert np.isin(er, test_op).all() and (y[es] == 0).all(), "edge outside test receivers"
            else:
                rng = np.random.default_rng([seed, zlib.crc32(aname.encode()), int(round(s * 100))])
                if aname == "drop":
                    rec_a, info = drop(rec, s, att, n_pay, rng)
                else:
                    rec_a, info = cover(rec, aname, s, att, n_pay, pool_all, rng)
                L_a = build_layers(rec_a, seed)
                NET_a = networks(L_a, K)
        codes_a = pair_codes(rec_a)
        alive = np.isin(PAY, codes_a)
        alive_n = np.bincount(PAY[alive] // NIP, minlength=K)
        if ST:
            if aname == "clean":
                assert alive.all()
            if aname in STRATS:
                check_report = check_cover(rec, rec_a, L, L_a, att, y, K, info, C0, NIP)
                assert alive.all()
            if aname == "drop":
                nd = int((~alive).sum())
                assert nd == info["pairs"], "dropped pairs mismatch"
                assert abs(nd - s * P) <= 0.5 * att.size + 1e-9, "dropped share off by more than rounding"
                print(f"selftest drop {s}: dropped share {nd / P:.4f} (target {s})", file=sys.stderr)
        pay_acc, pay_item = PAY[alive] // NIP, PAY[alive] % NIP   # pushed pairs still issued
        pushed = np.unique(PAY % NIP)
        nb_b = nb_stats(pairs_c, att, y, K)
        if aname == "edge":
            pairs_a = M.undirected_pairs(np.vstack([np.r_[L[3][0], er], np.r_[L[3][1], es]]).astype(np.int64),
                                         np.ones(L[3][0].size + er.size, bool), K)
        elif aname == "clean":
            pairs_a = pairs_c
        else:
            pairs_a = M.undirected_pairs(np.vstack(L_a[3]).astype(np.int64), np.ones(L_a[3][0].size, bool), K)
        nb_a = nb_stats(pairs_a, att, y, K)
        with TT("score_attack"):
            Sa = scores(NET_a, rec_a, aname != "edge")
        for det, sc in Sa.items():
            row = {"pop": a.pop, "seed": seed, "detector": det, "attack": aname, "strength": s,
                   "n_added": info.get("added", 0), "n_dropped": info.get("records", 0),
                   "n_edges": info.get("edges", 0), "shortfall": info.get("short", 0),
                   "nb_gen_before": nb_b[0], "nb_gen_after": nb_a[0],
                   "nb_op_before": nb_b[1], "nb_op_after": nb_a[1]}
            if sc is None:
                row.update({"auc": None, "macro_f1_clean": None, "fpr5": None, "fpr1": None, "thr": None})
            else:
                with TT("metrics"):
                    row["auc"] = J(roc_auc_score(y[te], sc[te]))
                    row["macro_f1_clean"] = J(f1c[det])
                    row["thr"] = {q: J(v) for q, v in thr[det].items()}
                    # recalNN: threshold set again on genuine validation accounts in the changed networks
                    limits = {**thr[det], "recal5": float(np.quantile(sc[gen_va], 0.95)),
                              "recal1": float(np.quantile(sc[gen_va], 0.99))}
                    for q, lim in limits.items():
                        flag = sc > lim
                        unfl = ~flag
                        esc = alive_n[test_op][unfl[test_op]].sum() / P
                        if ST:
                            assert 0.0 <= esc <= 1.0, "escaped payload outside [0,1]"
                        o = {"escaped": J(esc),
                             "missed_all": J(unfl[test_op].mean()),
                             "missed_payload": J(unfl[att].mean()) if att.size else None,
                             "pushed_kept": J(np.unique(pay_item[unfl[pay_acc]]).size / pushed.size),
                             "gen_flag": J(flag[gen_te].mean()),
                             "gen_ret_flag": J((nret[gen_te] * flag[gen_te]).sum() / max(nret[gen_te].sum(), 1))}
                        row[q] = o
            out.write(json.dumps(row) + "\n")
            out.flush()
        if ST and aname in STRATS:
            print(f"selftest {tag}: added {info['added']} short {info['short']} target {info['target']} "
                  f"{check_report}", file=sys.stderr)
        if ST and aname == "edge":
            print(f"selftest {tag}: {er.size} one-way entries, all into test operation receivers", file=sys.stderr)
        print(f"done {tag} ({'sim only' if ST else 'all detectors'}) "
              f"{json.dumps({k: round(TT.get(k, 0.0), 2) for k in ('build_attack', 'score_attack', 'metrics')})}", file=sys.stderr)
        del rec_a, NET_a, codes_a

    out.close()
    report = {"stages_s": {k: round(v, 2) for k, v in TT.items()}, "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
              "selftest": ST, "detectors": sorted(S0.keys()), "copies": copy_info}
    print(json.dumps(report), file=sys.stderr)


if __name__ == "__main__":
    main()
