#!/usr/bin/env python3
"""Full run of paper 3 (DESIGN_FULL.md). Construction, split, training protocol and scoring are those of pilot.py,
which is imported and not changed; records.py supplies the layers.

usage: full.py POP SEED OUT.jsonl [--k K] [--only det1,det2] [--selftest]
  POP: hond | uae; reads $DATA_DIR/POP_rec.npz written by records.py.
  One JSON line per (detector, attack, strength). Rows go to OUT.partial, renamed to OUT when complete.
  --only: rows for these detectors only. multi is always trained: the target attack ranks accounts by its score.
  --k: ties per training operation account in each of networks 0 and 3 (adv); required when adv is run.
  --selftest: construction asserts, and a comparison with records/pilot.jsonl for the detectors shared with the pilot.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pilot as P  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402

M = P.M
C_LIST, MID_LO, MID_HI = P.C_LIST, P.MID_LO, P.MID_HI
DETECTORS = ("mlp", "sage_rt", "sage_crt", "multi", "aug_all", "aug_no_random", "aug_no_mid", "aug_no_shadow",
             "adv", "sim")
# Methods published in 2026 (sota_nets.py, sota_records.py). Suffix _p: settings of the paper; default: settings of this study.
# nul: minimum activity 10 or 3, account rule product (p),
# degree (d) or vote with training labels (v).
S_NETS = ("mps", "mps_p", "rem", "rem_p", "otp", "otp_p", "otp_s1", "otp_p_s1", "mps_aug", "mps_p_aug", "rem_aug", "rem_p_aug")
S_NUL = ("nul10p", "nul10d", "nul10v", "nul3p", "nul3d", "nul3v")
S_RECS = ("tam", "tam_f") + S_NUL   # tam_f: same method, cover retweets posted close to a genuine one
EXTRA = S_NETS + S_RECS
UNSUP = ("sim",) + S_RECS          # no decision limit of their own: clean macro-F1 uses the 5% threshold
KIND = {"mlp": "mlp", "sage_rt": "sage", "sage_crt": "sage", "multi": "multi", "adv": "multi", "sim": None,
        "aug_all": "multi", "aug_no_random": "multi", "aug_no_mid": "multi", "aug_no_shadow": "multi"}
COPY_STRATS = ("random", "random", "mid", "mid", "shadow", "shadow")
AUG = {"aug_all": (0, 1, 2, 3, 4, 5), "aug_no_random": (2, 3, 4, 5), "aug_no_mid": (0, 1, 4, 5),
       "aug_no_shadow": (0, 1, 2, 3)}
ATTACKS = ([("clean", 0.0)] + [(s, c) for s in ("random", "mid", "shadow", "target") for c in C_LIST]
           + [("shadow", 4.0), ("flat", 2.0), ("part25", 2.0), ("part50", 2.0), ("drop", 0.5)]
           + [("edge", c) for c in C_LIST])
PART_SHARE = {"part25": 0.25, "part50": 0.5}
ADV_CAND, ADV_HID, ADV_LR, ADV_BIDIR, ADV_TAU = 256, 64, 0.01, 0.10, 1.0
COVER_DELAY_MIN = 24 * 60          # a cover retweet is posted 0 to 24 hours after the earliest genuine one
SHARED = ("mlp", "sage_rt", "sage_crt", "multi", "sim")   # detectors that the pilot also ran


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- attacks
def target_pick(rng, k, taken, rank, by):
    """Copy retweets account by account in rank order (best = least suspicious first), from a random start among the
    lowest 10%, wrapping around, until k extra items. Returns the items, the start and the last position visited."""
    n = rank.size
    start = int(rng.integers(0, max(1, math.ceil(0.1 * n))))
    out, seen = [], set(taken)
    for j in range(n):
        pos = (start + j) % n
        for x in rng.permutation(by[int(rank[pos])]).tolist():
            if x not in seen:
                seen.add(x)
                out.append(x)
                if len(out) == k:
                    return out, start, pos
    return out, start, (start + n - 1) % n


def cover(rec, strat, kper, att, pool, rng, mid=(MID_LO, MID_HI), rank=None):
    """Attacker att[j] adds kper[j] retweets, drawn from retweets of pool accounts.
    strat: random, mid (uniform over tweets with mid[0] to mid[1] retweeters), shadow or target (rank = accounts,
    best first). Attackers' own tweets are skipped. Returns the new record table and the construction info."""
    NI = int(rec["n_items"])
    NIP = NI + 1
    codes = P.pair_codes(rec, pool)
    pa, pi = codes // NIP, codes % NIP
    own = P.pair_codes(rec)
    oa, oi = own // NIP, own % NIP
    m = np.isin(oa, att)
    taken = {int(i): set() for i in att.tolist()}
    for a_, x in zip(oa[m].tolist(), oi[m].tolist()):
        taken[a_].add(x)
    cand = accs = by = None
    if strat == "random":
        cand = pi
    elif strat == "mid":
        cnt = np.bincount(pi, minlength=NI)
        cand = np.nonzero((cnt >= mid[0]) & (cnt <= mid[1]))[0]
    else:
        o = np.argsort(pa, kind="stable")
        pa_s, pi_s = pa[o], pi[o]
        accs, st = np.unique(pa_s, return_index=True)
        ends = np.r_[st[1:], pa_s.size]
        by = {int(g): pi_s[s:e].tolist() for g, s, e in zip(accs, st, ends)}
    A_, I_, starts = [], [], []
    short = target = 0
    for i, k in zip(att.tolist(), np.asarray(kper).tolist()):
        target += k
        if k == 0:
            continue
        if strat == "shadow":
            picks = P.shadow_pick(rng, k, taken[i], accs, by)
        elif strat == "target":
            picks, start, last = target_pick(rng, k, taken[i], rank, by)
            starts.append((start, last))
        else:
            picks = P.pick(rng, k, cand, taken[i])
        short += k - len(picks)
        A_ += [i] * len(picks)
        I_ += picks
    A_ = np.array(A_, np.int64)
    I_ = np.array(I_, np.int64)
    src = P.first_source(rec, pool)[I_]
    assert (src >= 0).all()
    new = P.append(rec, A_, src)
    return new, {"added": int(A_.size), "short": int(short), "target": int(target),
                 "items": np.unique(I_), "src": src, "starts": starts}


def make_copy(rec, seed, k, strat, tr_op, n_pay, pool_tr, mid, K):
    """Training copy k: a random half of the training operation accounts with payload attacks with `strat`, c random."""
    rng = np.random.default_rng([seed, 500 + k])
    half = tr_op[(n_pay[tr_op] > 0) & (rng.random(tr_op.size) < 0.5)]
    c = C_LIST[rng.integers(len(C_LIST))]
    rk, info = cover(rec, strat, np.ceil(c * n_pay[half]).astype(np.int64), half, pool_tr, rng, mid=mid)
    nets = [(r.astype(np.int32), s.astype(np.int32)) for r, s in P.networks(P.build_layers(rk, seed), K)]
    info.update({"strategy": strat, "c": float(c), "attackers": int(half.size), "mid": [int(x) for x in mid],
                 "half": half, "new_acc": rk["acc"][rec["acc"].size:]})
    return nets, info


def add_times(rec, rec_a, src, pool, seed):
    """Posting times of the cover retweets (whole minutes, as in the data).
    time: the earliest retweet of that tweet by a pool account plus a uniform delay of 0 to 24 hours.
    time_f: a random retweet of that tweet by a pool account plus 0 to 10 minutes (an attacker who hides in time too)."""
    if "time" not in rec:
        return
    rng = np.random.default_rng([seed, 910, src.size])
    s = np.nonzero((rec["item"] >= 0) & pool[rec["acc"]])[0]
    s = s[np.lexsort((rec["time"][s], rec["item"][s]))]
    it = rec["item"][s]
    want = rec["item"][src]
    lo, hi = np.searchsorted(it, want, "left"), np.searchsorted(it, want, "right")
    assert (hi > lo).all()
    slow = rec["time"][s[lo]] + 60000.0 * rng.integers(0, COVER_DELAY_MIN + 1, src.size)
    fast = rec["time"][s[rng.integers(lo, hi)]] + 60000.0 * rng.integers(0, 11, src.size)
    rec_a["time"], rec_a["time_f"] = np.r_[rec["time"], slow], np.r_[rec["time"], fast]


class NetView:
    """Training copies for sota_nets: the entries, or the triangle operators (built once, kept)."""

    def __init__(self, nets, make=None):
        self.nets, self.make, self.done = nets, make, {}

    def __len__(self):
        return len(self.nets)

    def __getitem__(self, i):
        if i not in self.done:
            n = [(r.astype(np.int64), s.astype(np.int64)) for r, s in self.nets[i]]
            if self.make is None:
                return n
            self.done[i] = self.make(n)
        return self.done[i]


class CopyView:
    """Training copies as a list for pilot.fit: a copy is held as int32 entries and turned into operators when drawn."""

    def __init__(self, nets, idx, K):
        self.nets, self.idx, self.K = nets, list(idx), K

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return P.multi_graph(self.nets[self.idx[i]], self.K)


# ----------------------------------------------------------------------------- adversarial ties (adv)
class Gen(nn.Module):
    """Two-layer MLP on [x_i || x_j] (standardised features); outputs the logit of the tie probability."""

    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * d, ADV_HID), nn.ReLU(), nn.Linear(ADV_HID, 1))

    def forward(self, Z):
        return self.net(Z).squeeze(-1)


def make_ties(NET, layer, K, tr_op, gen_tr, k, rng):
    """Candidates per training operation account in one network: genuine training accounts at distance two
    (sampled to ADV_CAND); if fewer, filled up to ADV_CAND with random genuine training accounts. Top 10% by degree are
    bidirectional."""
    r, s = NET[layer]
    A = sp.csr_matrix((np.ones(r.size), (r, s)), shape=(K, K))
    A2 = (A[tr_op] @ A).tocsr()
    is_gen = np.zeros(K, bool)
    is_gen[gen_tr] = True
    rows = []
    for t, i in enumerate(tr_op.tolist()):
        n1 = A.indices[A.indptr[i]:A.indptr[i + 1]].astype(np.int64)
        c2 = A2.indices[A2.indptr[t]:A2.indptr[t + 1]].astype(np.int64)
        c2 = c2[is_gen[c2] & ~np.isin(c2, np.r_[n1, i])]
        if c2.size > ADV_CAND:
            c2 = rng.choice(c2, ADV_CAND, replace=False)
        if c2.size < ADV_CAND:      # filled up so that the generator always has a choice
            rest = gen_tr[~np.isin(gen_tr, np.r_[n1, i, c2])]
            c2 = np.r_[c2, rng.choice(rest, min(ADV_CAND - c2.size, rest.size), replace=False)]
        rows.append(c2)
    W = max(c.size for c in rows)
    J = np.zeros((tr_op.size, W), np.int64)
    Mk = np.zeros((tr_op.size, W), bool)
    for t, c in enumerate(rows):
        J[t, :c.size] = c
        Mk[t, :c.size] = True
    deg = np.bincount(r, minlength=K)
    bidir = np.zeros(tr_op.size, bool)
    bidir[np.argsort(-deg[tr_op], kind="stable")[:math.ceil(ADV_BIDIR * tr_op.size)]] = True
    return {"ops": torch.from_numpy(tr_op), "J": torch.from_numpy(J), "M": torch.from_numpy(Mk),
            "bidir": torch.from_numpy(bidir), "k": k, "r": torch.from_numpy(r), "s": torch.from_numpy(s),
            "cnt": torch.from_numpy(deg).float()}


def select(gen, X, t):
    """Top-k candidates of each operation account. Gumbel-sigmoid weights s (tau = 1) with straight-through top-k:
    forward weight 1 for the selected, gradient through s. Returns (receiver, sender, weight, bidirectional) entries."""
    l = gen(torch.cat([X[t["ops"]][:, None, :].expand(-1, t["J"].shape[1], -1), X[t["J"]]], 2))
    u = torch.rand_like(l).clamp(1e-6, 1 - 1e-6)
    z = l + torch.log(u) - torch.log1p(-u)
    s = torch.sigmoid(z / ADV_TAU)
    key = z.detach().masked_fill(~t["M"], float("-inf"))
    hard = torch.zeros_like(l).scatter(1, key.topk(t["k"], dim=1).indices, 1.0)
    w = (hard + (s - s.detach())) * t["M"].float()
    # every candidate is returned: weight 0 if not selected, but its gradient tells the generator what it missed
    rows, cols = t["M"].nonzero(as_tuple=True)
    assert int(hard.sum()) == t["ops"].numel() * t["k"], "top-k did not pick k ties per account"
    return t["ops"][rows], t["J"][rows, cols], w[rows, cols], t["bidir"][rows]


class Dyn:
    """One network with adversarial ties: (sum over original neighbours + sum w x_j) / (count + sum w).
    The original part is the clean row mean times the count; the tie part is index_add over the tie entries only,
    so the gradient reaches w through a small tensor (a sparse operator with differentiable values builds a K x K
    gradient and exceeds the memory budget on the UAE population)."""

    def __init__(self, P_clean, t, ri, sj, wv, bd, K):
        self.P, self.cnt, self.K = P_clean, t["cnt"], K
        self.ra = torch.cat([ri, sj[bd]])
        self.sa = torch.cat([sj, ri[bd]])
        self.wa = torch.cat([wv, wv[bd]])
        # the forward sum is a whole number, so the floor of 1 only concerns receivers without any tie
        self.d = (self.cnt.index_add(0, self.ra, self.wa)).clamp_min(1.0)

    def __call__(self, X):
        S = torch.sparse.mm(self.P, X) * self.cnt[:, None]
        T = torch.zeros(self.K, X.shape[1]).index_add(0, self.ra, self.wa[:, None] * X[self.sa])
        return (S + T) / self.d[:, None]


def select_all(gen, X, ties):
    return {layer: select(gen, X, t) for layer, t in ties.items()}


def dyn_ops(base, ties, sel, K):
    ops = list(base)
    for layer, t in ties.items():
        ops[layer] = Dyn(base[layer], t, *sel[layer], K)
    return ops


class MultiD(P.Multi):
    """pilot.Multi with operators that may be callables (the adversarial networks); identical for sparse operators."""

    def forward(self, X, ops):
        def dr(x):
            return F.dropout(x, M.DROP, self.training)

        def prop(A, Z):
            return A(Z) if callable(A) else torch.sparse.mm(A, Z)

        h = F.relu(self.l1(torch.cat([dr(X)] + [dr(prop(A, X)) for A in ops], 1)))
        hd = dr(h)
        o = self.l2(torch.cat([hd] + [prop(A, hd) for A in ops], 1))
        return o[:, 1] - o[:, 0]


def class_weights(y, tr):
    w = M._cw_weights(y[tr])
    w = w / w.min()
    yt = torch.from_numpy(y).float()
    trT = torch.from_numpy(tr)
    sw = torch.where(yt[trT] > 0, w[1], w[0])
    sw = sw / sw.mean()
    return lambda z: F.binary_cross_entropy_with_logits(z[trT], yt[trT], weight=sw), yt, trT


def fit_adv(X, y, tr, va, base, ties, K, seed):
    """Detector loss(G) + 0.5 loss(G') then generator step maximising loss(G'), once per epoch (paper 2 protocol)."""
    torch.manual_seed(seed)
    net = MultiD(X.shape[1])
    gen = Gen(X.shape[1])
    dopt = torch.optim.Adam(net.parameters(), lr=M.LR, weight_decay=M.WD)
    gopt = torch.optim.Adam(gen.parameters(), lr=ADV_LR)
    bce, _, _ = class_weights(y, tr)
    best, state, last = -1.0, None, None
    for ep in range(1, M.EPOCHS + 1):
        net.train()
        # the tie weights depend on the generator only, which the detector step does not change: one pass per epoch
        sel = select_all(gen, X, ties)
        sel_det = {layer: (a, b, c.detach(), e) for layer, (a, b, c, e) in sel.items()}
        dopt.zero_grad()
        ld = bce(net(X, base)) + 0.5 * bce(net(X, dyn_ops(base, ties, sel_det, K)))
        ld.backward()
        dopt.step()
        gopt.zero_grad()
        lg = -bce(net(X, dyn_ops(base, ties, sel, K)))
        lg.backward()
        gopt.step()
        last = (ld.item(), -lg.item())
        if ep % M.EVAL_EVERY == 0:
            p = P.score("multi", net, X, base)
            v = f1_score(y[va], p[va] > 0, average="macro")
            if v > best:
                best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    return net, last, best


def adv_checks(X, y, tr, base, ties, K, seed):
    """Selftest: Dyn without ties equals the row mean; the top-k selection gives k ties per account; the generator
    gets a non-zero gradient from loss(G')."""
    d = X.shape[1]
    for layer, t in ties.items():
        empty = Dyn(base[layer], t, torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long),
                    torch.zeros(0), torch.zeros(0, dtype=torch.bool), K)
        ref = torch.sparse.mm(base[layer], X)
        assert torch.allclose(empty(X), ref, atol=1e-5), "Dyn without ties differs from the row mean"
        # with ties: each sampled operation row equals (sum of original neighbours + sum w x_j) / (count + sum w)
        sel = select(Gen(d), X, t)
        out = Dyn(base[layer], t, *sel, K)(X)
        for i in sel[0][:50].unique().tolist():
            m = sel[0] == i
            num = X[t["s"][t["r"] == i]].sum(0) + (sel[2][m][:, None] * X[sel[1][m]]).sum(0)
            den = float(t["cnt"][i]) + float(sel[2][m].sum())
            assert torch.allclose(out[i], num / den, atol=1e-4), "Dyn row differs from the weighted mean"
        assert (~t["M"] | (t["J"] != t["ops"][:, None])).all(), "candidate equals its operation account"
        assert (t["M"].sum(1) >= t["k"]).all(), "fewer candidates than k"
    gen, net = Gen(d), MultiD(d)
    torch.manual_seed(seed)
    bce, _, _ = class_weights(y, tr)
    gen.zero_grad()
    loss = -bce(net(X, dyn_ops(base, ties, select_all(gen, X, ties), K)))
    loss.backward()
    gn = sum(float(p.grad.abs().sum()) for p in gen.parameters() if p.grad is not None)
    assert gn > 0, "no gradient reaches the generator"
    return gn


# ----------------------------------------------------------------------------- metrics and pilot comparison
def cmp(a, b, path, out):
    if isinstance(b, dict):
        for k in b:
            if k in a:
                cmp(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, float) or isinstance(b, float):
        if a is None or b is None or abs(a - b) > 1e-9:
            out.append((path, a, b))
    elif a != b:
        out.append((path, a, b))


def compare_pilot(rows):
    ref = {}
    for line in open(os.path.join(HERE, "records", "pilot.jsonl")):
        r = json.loads(line)
        if r["pop"] == "hond" and r["seed"] == 900:
            ref[(r["detector"], r["attack"], r["strength"])] = r
    n, diffs = 0, []
    for r in rows:
        key = (r["detector"], r["attack"], r["strength"])
        if r["detector"] in SHARED and key in ref:
            n += 1
            cmp(r, ref[key], f"{key}", diffs)
    log(f"pilot comparison (hond 900, shared detectors): {n} rows compared, {len(diffs)} differing fields")
    for d in diffs[:40]:
        log("  diff", d)
    return diffs


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pop", choices=["hond", "uae"])
    ap.add_argument("seed", type=int)
    ap.add_argument("out")
    ap.add_argument("--k", type=int)
    ap.add_argument("--only")
    ap.add_argument("--attacks", help="comma-separated attack names (default: all)")
    ap.add_argument("--cache", help="directory of trained S_NETS models: reused if present, written otherwise. Finished "
                    "attacks in OUT.partial are then kept as well. Empty it when the code or data change.")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    req = DETECTORS if a.only is None else tuple(a.only.split(","))
    bad = set(req) - set(DETECTORS) - set(EXTRA)
    if bad:
        ap.error(f"unknown detectors {sorted(bad)}")
    if "adv" in req and a.k is None:
        ap.error("--k is required when adv runs")
    ST, seed = a.selftest, a.seed
    need = set(req) | {"multi"}
    TT = P.Timer()
    t_start = time.perf_counter()
    d = np.load(os.path.join(P.DATA_DIR, f"{a.pop}_rec.npz"))
    rec = {k: d[k] for k in d.files}
    y = rec["y"]
    K = len(y)
    NIP = int(rec["n_items"]) + 1
    tr, va, te = P.split(y, seed)
    is_tr, is_va, is_te = np.zeros(K, bool), np.zeros(K, bool), np.zeros(K, bool)
    is_tr[tr], is_va[va], is_te[te] = True, True, True
    op = y == 1
    test_op = te[op[te]]
    tr_op = tr[op[tr]]
    gen_te, gen_va = te[~op[te]], va[~op[va]]
    gen_all = np.nonzero(~op)[0]
    pool_all = ~op
    pool_tr = (~op) & is_tr
    gen_tr = np.nonzero(pool_tr)[0]
    nret = np.bincount(rec["acc"][rec["item"] >= 0], minlength=K)
    C0 = P.pair_codes(rec)
    n_pay = np.bincount(C0 // NIP, minlength=K)
    PAY = C0[np.isin(C0 // NIP, test_op)]
    P_tot = PAY.size
    att = test_op[n_pay[test_op] > 0]
    rank_pool = np.unique(P.pair_codes(rec, pool_all) // NIP)   # genuine accounts with at least one retweet
    log(f"[{a.pop} {seed}] K={K} train={tr.size} val={va.size} test={te.size} test_op={test_op.size} "
        f"attackers={att.size} payload={P_tot} detectors={sorted(need)}")

    with TT("build_clean"):
        L = P.build_layers(rec, seed)
        NET = P.networks(L, K)
        pairs_c = M.undirected_pairs(np.vstack(L[3]).astype(np.int64), np.ones(L[3][0].size, bool), K)
    X = torch.from_numpy(M.standardise(rec["X"], tr))
    base = P.multi_graph(NET, K)

    copy_nets, copy_info = [], []
    if need & (set(AUG) | {n for n in S_NETS if n.endswith("_aug")}):
        share = gen_tr.size / gen_all.size
        mid = (max(1, round(MID_LO * share)), round(MID_HI * share))
        for k, strat in enumerate(COPY_STRATS):
            with TT("copies"):
                nets_k, info = make_copy(rec, seed, k, strat, tr_op, n_pay, pool_tr, mid, K)
            if ST:
                src = info["src"]
                assert pool_tr[rec["acc"][src]].all() and not (is_va | is_te)[rec["acc"][src]].any(), \
                    "copy source outside training genuine accounts"
                assert np.isin(info["items"], P.pair_codes(rec, pool_tr) % NIP).all(), "copy item not from training"
                assert np.isin(info["half"], tr_op).all() and np.isin(info["new_acc"], info["half"]).all()
            copy_info.append({k_: info[k_] for k_ in ("strategy", "c", "attackers", "added", "short", "mid")})
            copy_nets.append(nets_k)
            log(f"copy {k} {strat} c={info['c']} attackers={info['attackers']} added={info['added']} "
                f"short={info['short']} mid={info['mid']}")

    nets = {}
    with TT("train"):
        if "mlp" in need:
            nets["mlp"] = P.fit("mlp", X, y, tr, va, None, None, seed)
        if "sage_rt" in need:
            nets["sage_rt"] = P.fit("sage", X, y, tr, va, P.sage_graph(NET, 0), None, seed)
        if "sage_crt" in need:
            nets["sage_crt"] = P.fit("sage", X, y, tr, va, P.sage_graph(NET, 3), None, seed)
        nets["multi"] = P.fit("multi", X, y, tr, va, base, None, seed)
        for name, idx in AUG.items():
            if name in need:
                nets[name] = P.fit("multi", X, y, tr, va, base, CopyView(copy_nets, idx, K), seed)
    adv_info = {}
    if "adv" in need:
        with TT("train_adv"):
            rng = np.random.default_rng([seed, 700])
            ties = {layer: make_ties(NET, layer, K, tr_op, gen_tr, a.k, rng) for layer in (0, 3)}
            if ST:
                for t in ties.values():
                    assert np.isin(t["ops"].numpy(), tr_op).all()
                    assert np.isin(t["J"].numpy()[t["M"].numpy()], gen_tr).all(), "tie outside training genuine"
                adv_info["grad_norm_gen"] = adv_checks(X, y, tr, base, ties, K, seed)
                log(f"selftest adv: generator gradient norm {adv_info['grad_norm_gen']:.4g}")
            nets["adv"], adv_info["last_loss_det_gen"], adv_info["best_val_f1"] = fit_adv(
                X, y, tr, va, base, ties, K, seed)
            adv_info["k"] = a.k
            log(f"adv: last losses (detector, -generator) {adv_info['last_loss_det_gen']}, "
                f"best validation macro-F1 {adv_info['best_val_f1']:.4f}")
            del ties
    if need & set(EXTRA):
        import sota_nets as SN
        import sota_records as SR
    want_mps = any(n.startswith("mps") for n in need)
    tri0 = SN.tri_ops(NET, K) if want_mps else None
    tri_copies = NetView(copy_nets, lambda n: SN.tri_ops(n, K))
    snets = {}
    for name in [n for n in S_NETS if not n.endswith("_s1") and (n in need or n + "_s1" in need)]:
        saved = os.path.join(a.cache, f"{a.pop}_{seed}_{name}.pt") if a.cache else None
        if saved and os.path.exists(saved):
            snets[name] = torch.load(saved, weights_only=False)
            log(f"loaded {name}")
            continue
        with TT("train_" + name):
            cfg = "paper" if "_p" in name else "study"
            aug = name.endswith("_aug")
            if name.startswith("mps"):
                snets[name] = SN.fit_mps(X, y, tr, va, tri0, seed, cfg, tri_copies if aug else None)
            elif name.startswith("rem"):
                snets[name] = SN.fit_rem(X, y, tr, va, NET, seed, cfg, NetView(copy_nets) if aug else None)
            else:
                snets[name] = SN.fit_otp(X, y, tr, va, NET, K, seed, cfg)
        if saved:
            torch.save(snets[name], saved + ".tmp")
            os.replace(saved + ".tmp", saved)
        log(f"trained {name} {TT['train_' + name]:.0f} s")
    del tri_copies
    betas = None
    if need & {"tam", "tam_f"}:
        with TT("tam_betas"):
            betas = SR.tam_betas(rec)
        log(f"tam decay rates per hour {betas}")
    copy_store_mb = sum(r.nbytes + s.nbytes for nets_k in copy_nets for r, s in nets_k) / 2 ** 20

    def scores(NET_a, ops_a, rec_a, sim_ok):
        out = {}
        for name, net in nets.items():
            kind = KIND[name]
            g = ops_a if kind == "multi" else P.sage_graph(NET_a, P.LAYER[name]) if kind == "sage" else None
            out[name] = P.score(kind, net, X, g)
        if "sim" in req:
            out["sim"] = P.sim_score(rec_a) if sim_ok else None
        tri = None
        for name, net in snets.items():
            with TT("score_" + name):
                if name.startswith("mps"):
                    tri = SN.tri_ops(NET_a, K) if tri is None else tri
                    out[name] = SN.score_mps(net, X, tri)
                elif name.startswith("rem"):
                    out[name] = SN.score_rem(net, X, NET_a)
                else:
                    out[name] = SN.score_otp(net, X, NET_a, K)
                    out[name + "_s1"] = SN.score_otp_s1(net, X, NET_a, K)
                    assert not np.array_equal(out[name], out[name + "_s1"]), "first stage equals the full method"
        if "tam_f" in req:
            with TT("score_tam_f"):
                rf = {**rec_a, "time": rec_a.get("time_f", rec_a["time"])}
                out["tam_f"] = SR.tam_score(rf, betas, y, tr, seed) if sim_ok else None
        if "tam" in req:
            with TT("score_tam"):
                out["tam"] = SR.tam_score(rec_a, betas, y, tr, seed) if sim_ok else None
        for m_ in (10, 3):
            names = [n for n in S_NUL if n in req and n.startswith(f"nul{m_}")]
            if names:
                with TT(f"score_nul{m_}"):
                    r_ = SR.nul_scores(rec_a, m_, seed, y, tr) if sim_ok else None
                for n in names:
                    out[n] = None if r_ is None else r_[{"p": "product", "d": "degree", "v": "vote"}[n[-1]]]
        return out

    with TT("score_clean"):
        S0 = scores(NET, base, rec, True)
    thr = {n: {q: float(np.quantile(s[gen_va], v)) for q, v in P.QS.items()} for n, s in S0.items() if s is not None}
    f1c = {}
    for n, s in S0.items():
        if s is None:
            continue
        dec = s > (thr[n]["fpr5"] if n in UNSUP else 0.0)
        f1c[n] = f1_score(y[te], dec[te], average="macro")
    rank = rank_pool[np.argsort(S0["multi"][rank_pool], kind="stable")]
    if ST:
        assert np.all(np.diff(S0["multi"][rank]) >= 0), "target ranking not ascending"
        assert pool_all[rank].all() and (n_pay[rank] >= 0).all()

    rows = []
    old = {}
    if a.cache and os.path.exists(a.out + ".partial"):
        for line in open(a.out + ".partial"):
            if line.endswith("\n"):
                r = json.loads(line)
                old.setdefault((r["attack"], r["strength"]), {})[r["detector"]] = r
    fh = open(a.out + ".partial.new", "w")
    for k_, got in list(old.items()):
        if set(got) == set(req):
            rows += [got[det] for det in req]
            fh.write("".join(json.dumps(got[det]) + "\n" for det in req))
        else:
            del old[k_]
    fh.flush()
    os.replace(a.out + ".partial.new", a.out + ".partial")
    keep = None if a.attacks is None else set(a.attacks.split(","))
    for aname, s in ATTACKS:
        if keep is not None and aname not in keep or (aname, s) in old:
            continue
        tag = f"{aname}@{s}"
        rng = np.random.default_rng([seed, zlib.crc32(aname.encode()), int(round(s * 100))])
        H = np.zeros(0, np.int64)
        info = {}
        with TT("build_attack"):
            if aname == "clean":
                rec_a, NET_a, L_a, ops_a = rec, NET, L, base
            elif aname == "edge":
                er, es = P.edge_entries(att, n_pay, s, gen_all, rng)
                NET_a = [(np.r_[r, er], np.r_[sd, es]) if k in (0, 3) else (r, sd) for k, (r, sd) in enumerate(NET)]
                rec_a, L_a, H = rec, L, att
                info = {"edges": int(er.size), "short": int(np.ceil(s * n_pay[att]).sum() - er.size)}
                if ST:
                    assert np.isin(er, test_op).all() and (y[es] == 0).all(), "edge outside test receivers"
            elif aname == "drop":
                rec_a, info = P.drop(rec, s, att, n_pay, rng)
                H = att
                L_a = P.build_layers(rec_a, seed)
                NET_a = P.networks(L_a, K)
            else:
                if aname in PART_SHARE:
                    H = np.sort(rng.choice(att, round(PART_SHARE[aname] * att.size), replace=False))
                else:
                    H = att
                if aname == "flat":
                    kper = np.full(H.size, math.ceil(s * n_pay[att].mean()), np.int64)
                else:
                    kper = np.ceil(s * n_pay[H]).astype(np.int64)
                strat = "shadow" if aname in ("flat", "shadow") or aname in PART_SHARE else aname  # random, mid, target
                rec_a, info = cover(rec, strat, kper, H, pool_all, rng, rank=rank)
                add_times(rec, rec_a, info["src"], pool_all, seed)
                L_a = P.build_layers(rec_a, seed)
                NET_a = P.networks(L_a, K)
            if aname != "clean":
                ops_a = P.multi_graph(NET_a, K)
        codes_a = P.pair_codes(rec_a)
        alive = np.isin(PAY, codes_a)
        alive_n = np.bincount(PAY[alive] // NIP, minlength=K)
        if ST:
            if aname == "clean":
                assert alive.all()
            if aname in ("random", "mid", "shadow", "target", "flat", "part25", "part50"):
                check = P.check_cover(rec, rec_a, L, L_a, H, y, K, info, C0, NIP)
                assert alive.all(), "cover removed a payload pair"
                new_acc = rec_a["acc"][rec["acc"].size:]
                assert np.isin(new_acc, H).all(), "an account outside the hiders added activity"
                if aname == "flat":
                    assert np.unique(kper).size == 1 and kper[0] == math.ceil(s * n_pay[att].mean()), "flat counts"
                    assert info["added"] == int(kper.sum()) - info["short"], "flat count mismatch"
                if aname in PART_SHARE:
                    assert H.size == round(PART_SHARE[aname] * att.size)
                if aname == "target":
                    for start, last in info["starts"]:
                        assert start < max(1, math.ceil(0.1 * rank.size)), "target start outside lowest 10%"
                    assert info["added"] + info["short"] == info["target"]
                    log(f"selftest target: {len(info['starts'])} attackers, start positions within lowest 10%")
                log(f"selftest {tag}: hiders {H.size} added {info['added']} short {info['short']} "
                    f"target {info['target']} {check if check else ''}")
            if aname == "drop":
                nd = int((~alive).sum())
                assert nd == info["pairs"], "dropped pairs mismatch"
                assert abs(nd - s * P_tot) <= 0.5 * att.size + 1e-9, "dropped share off by more than rounding"
                log(f"selftest drop {s}: dropped share {nd / P_tot:.4f} (target {s})")
        pay_acc, pay_item = PAY[alive] // NIP, PAY[alive] % NIP
        pushed = np.unique(PAY % NIP)
        nb_b = P.nb_stats(pairs_c, att, y, K)
        if aname == "edge":
            pairs_a = M.undirected_pairs(np.vstack([np.r_[L[3][0], er], np.r_[L[3][1], es]]).astype(np.int64),
                                         np.ones(L[3][0].size + er.size, bool), K)
        elif aname == "clean":
            pairs_a = pairs_c
        else:
            pairs_a = M.undirected_pairs(np.vstack(L_a[3]).astype(np.int64), np.ones(L_a[3][0].size, bool), K)
        nb_a = P.nb_stats(pairs_a, att, y, K)
        with TT("score_attack"):
            Sa = scores(NET_a, ops_a, rec_a, aname != "edge")
        for det in req:
            if det not in nets and det != "sim" and det not in EXTRA:
                continue
            sc = Sa.get(det)
            row = {"pop": a.pop, "seed": seed, "detector": det, "attack": aname, "strength": s,
                   "hiders": int(H.size), "n_added": info.get("added", 0), "n_dropped": info.get("records", 0),
                   "n_edges": info.get("edges", 0), "shortfall": info.get("short", 0),
                   "nb_gen_before": nb_b[0], "nb_gen_after": nb_a[0], "nb_op_before": nb_b[1], "nb_op_after": nb_a[1]}
            if sc is None:
                row.update({"auc": None, "macro_f1_clean": None, "thr": None, "fpr5": None, "fpr1": None,
                            "recal5": None, "recal1": None})
            else:
                with TT("metrics"):
                    row["auc"] = P.J(roc_auc_score(y[te], sc[te]))
                    row["macro_f1_clean"] = P.J(f1c[det])
                    row["thr"] = {q: P.J(v) for q, v in thr[det].items()}
                    limits = {**thr[det], "recal5": float(np.quantile(sc[gen_va], 0.95)),
                              "recal1": float(np.quantile(sc[gen_va], 0.99))}
                    for q, lim in limits.items():
                        unfl = ~(sc > lim)
                        esc = alive_n[test_op][unfl[test_op]].sum() / P_tot
                        if ST:
                            assert 0.0 <= esc <= 1.0, "escaped payload outside [0,1]"
                        if H.size:
                            esc_h = alive_n[H][unfl[H]].sum() / n_pay[H].sum()
                            miss_h = unfl[H].mean()
                        else:
                            esc_h = miss_h = None
                        row[q] = {"escaped": P.J(esc), "escaped_hiders": P.J(esc_h),
                                  "missed_all": P.J(unfl[test_op].mean()),
                                  "missed_payload": P.J(unfl[att].mean()) if att.size else None,
                                  "missed_hiders": P.J(miss_h),
                                  "pushed_kept": P.J(np.unique(pay_item[unfl[pay_acc]]).size / pushed.size),
                                  "gen_flag": P.J((sc > lim)[gen_te].mean()),
                                  "gen_ret_flag": P.J((nret[gen_te] * (sc > lim)[gen_te]).sum()
                                                      / max(nret[gen_te].sum(), 1))}
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        log(f"done {tag} " + json.dumps({k: round(TT.get(k, 0.0), 1)
                                          for k in ("build_attack", "score_attack", "metrics")}))
        del rec_a, NET_a, codes_a, ops_a
    fh.close()
    os.replace(a.out + ".partial", a.out)
    if ST and a.pop == "hond" and seed == 900:
        compare_pilot(rows)
    wall = time.perf_counter() - t_start
    report = {"wall_s": round(wall, 1), "stages_s": {k: round(v, 1) for k, v in TT.items()},
              "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
              "selftest": ST, "k": a.k, "detectors": sorted(need), "copies": copy_info, "adv": adv_info,
              "copy_store_mb": round(copy_store_mb, 1)}
    log(json.dumps(report))


if __name__ == "__main__":
    main()
