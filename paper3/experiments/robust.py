#!/usr/bin/env python3
"""Robustness runs of paper 3 (DESIGN_ROBUST.md), one configuration per process.

usage: robust.py POP SEED CONFIG OUTDIR [--build-only]
       robust.py check REFNPZ
  POP: hond | uae. CONFIG: one of CONFIGS. Writes OUTDIR/POP_SEED_CONFIG.npz and one JSON line (wall time, peak
  memory, escaped payload per condition) to stderr. --build-only: clean layers only, no training.
  check: recomputes escaped payload and genuine flag rate of a ref run from its stored scores and compares them with
  records/full_main.jsonl.gz (fixed and reset 5% thresholds, detectors multi and aug).
Detectors, training and attacks are those of pilot.py and full.py; layers those of records.py.
"""
import gzip
import json
import os
import resource
import sys
import time
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pilot as P  # noqa: E402
import full as FU  # noqa: E402
import records as RC  # noqa: E402

M = P.M
CONFIGS = ("ref", "poptrain", "popall", "umax50", "umax200", "q25", "q100", "weighted", "win24",
           "know10", "know25", "know50", "time", "cross", "prospective")
KNOWN = {"know10": 0.10, "know25": 0.25, "know50": 0.50}
DAY_MS = 24 * 3600 * 1000.0
CHUNK = 200000              # entries per block in shared_wt
PAIR_BLOCK = 2000000        # elements per block in win_pairs
MERGE_AT = 50000000         # pending pair codes before they are merged
G = {"seed": 0, "weighted": False, "layers": RC.build_layers, "last": None, "info": {}}
_COVER0 = FU.cover


# ----------------------------------------------------------------------------- layers of the configurations
def _empty2():
    return np.zeros(0, np.int64), np.zeros(0, np.int64)


def win_pairs(rec, seed, K):
    """Layer 3 with a 24 h window: accounts share an item only if their first retweets of it are at most 24 h apart.
    Weight = number of such items; top-k per account by weight with seeded tie-break; pairs kept if either side keeps
    them (co_use's rule). Items with 2 to MAX_ITEM distinct retweeters."""
    NIP = int(rec["n_items"]) + 1
    fin = np.isfinite(rec["time"])
    s = (rec["item"] >= 0) & fin
    code, t = rec["acc"][s] * NIP + rec["item"][s], rec["time"][s]
    if code.size == 0:
        return _empty2()
    o = np.lexsort((t, code))
    code, t = code[o], t[o]
    first = np.r_[True, code[1:] != code[:-1]]
    code, t = code[first], t[first]
    a, it = code // NIP, code % NIP
    cnt = np.bincount(it, minlength=NIP)
    m = (cnt[it] >= 2) & (cnt[it] <= RC.MAX_ITEM)
    a, it, t = a[m], it[m], t[m]
    if a.size == 0:
        return _empty2()
    o = np.lexsort((t, it))
    a, it, t = a[o], it[o], t[o]
    st = np.r_[0, np.nonzero(it[1:] != it[:-1])[0] + 1]
    sz = np.diff(np.r_[st, it.size])
    done, pend, npend = [], [], 0
    for k in np.unique(sz).tolist():
        ii, jj = np.triu_indices(k, 1)
        g = st[sz == k]
        step = max(1, PAIR_BLOCK // ii.size)
        for g0 in range(0, g.size, step):
            idx = g[g0:g0 + step, None] + np.arange(k)
            A_, T_ = a[idx], t[idx]
            ok = np.abs(T_[:, jj] - T_[:, ii]) <= DAY_MS
            x, z = A_[:, ii][ok], A_[:, jj][ok]
            pend.append(np.minimum(x, z) * K + np.maximum(x, z))
            npend += pend[-1].size
            if npend > MERGE_AT:
                done.append(np.unique(np.concatenate(pend), return_counts=True))
                pend, npend = [], 0
    if pend:
        done.append(np.unique(np.concatenate(pend), return_counts=True))
    u_all = np.concatenate([u for u, _ in done])
    if u_all.size == 0:
        return _empty2()
    n_all = np.concatenate([n for _, n in done])
    u, inv = np.unique(u_all, return_inverse=True)
    w = np.bincount(inv.ravel(), weights=n_all)
    lo, hi = u // K, u % K
    row, col, wd = np.r_[lo, hi], np.r_[hi, lo], np.r_[w, w]
    key = np.random.default_rng([seed, 3]).random(row.size)
    order = np.lexsort((key, -wd, row))
    row, col = row[order], col[order]
    newg = np.r_[True, row[1:] != row[:-1]]
    start = np.maximum.accumulate(np.where(newg, np.arange(row.size), 0))
    keep = (np.arange(row.size) - start) < RC.TOPK
    v = np.unique(np.minimum(row[keep], col[keep]) * K + np.maximum(row[keep], col[keep]))
    return v // K, v % K


def layers_win24(rec, seed):
    """records.build_layers with layer 3 replaced by the 24 h window layer."""
    t0 = time.perf_counter()
    L = RC.build_layers(rec, seed)
    t1 = time.perf_counter()
    L[3] = win_pairs(rec, seed, len(rec["y"]))
    G["info"]["layers_default_s"] = round(t1 - t0, 2)
    G["info"]["layers_win24_pairs_s"] = round(time.perf_counter() - t1, 2)
    G["info"]["win24_nan_time_records"] = int((~np.isfinite(rec["time"])).sum())
    assert rec["time"].size == rec["acc"].size, "times missing for some records"
    return L


def build(rec, seed):
    """Replacement for P.build_layers (weighted and win24 only): layers of the configuration; remembers the record
    table it was given, so that the copies' link weights can be computed from their own records."""
    G["last"] = rec
    return G["layers"](rec, seed)


def cover_times(rec, strat, kper, att, pool, rng, **kw):
    """FU.cover under win24: cover retweets of copies get posting times (FU.add_times), which the window layer uses."""
    rk, info = _COVER0(rec, strat, kper, att, pool, rng, **kw)
    FU.add_times(rec, rk, info["src"], pool, G["seed"])
    return rk, info


def set_config(cfg):
    G["weighted"] = cfg == "weighted"
    RC.MAX_ITEM = {"umax50": 50, "umax200": 200}.get(cfg, RC.MAX_ITEM)
    RC.TOPK = {"q25": 25, "q100": 100}.get(cfg, RC.TOPK)
    if cfg in ("weighted", "win24"):
        P.build_layers = build
    if cfg == "win24":
        G["layers"] = layers_win24
        FU.cover = cover_times


def shared_wt(rec, NET):
    """Weights of layers 3 and 4 (weighted configuration): number of items (hashtags for layer 4) with 2 to MAX_ITEM
    distinct retweeters that both accounts used. Layers 0 to 2 are unweighted (None)."""
    WT = [None, None, None]
    for layer in (3, 4):
        A = P.incidence(rec, layer).tocsr()
        A.data[:] = 1.0
        cnt = np.asarray(A.sum(0)).ravel()
        A = A[:, np.nonzero((cnt >= 2) & (cnt <= RC.MAX_ITEM))[0]].tocsr()
        r, s = NET[layer]
        w = np.empty(r.size, np.float32)
        for c0 in range(0, r.size, CHUNK):
            c1 = min(r.size, c0 + CHUNK)
            w[c0:c1] = np.asarray(A[r[c0:c1]].multiply(A[s[c0:c1]]).sum(1)).ravel()
        assert (w > 0).all(), "a link without a shared item"
        WT.append(w)
    return WT


def construct(rec, seed):
    """Layers, networks and (weighted configuration) link weights of a record table."""
    K = len(rec["y"])
    L = P.build_layers(rec, seed)
    NET = P.networks(L, K)
    return L, NET, (shared_wt(rec, NET) if G["weighted"] else None)


def wmean(r, s, w, K):
    """Row operator: row i averages the entries with receiver i, weighted by w."""
    deg = np.bincount(r, weights=w, minlength=K)
    vals = (w / deg[r]).astype(np.float32)
    idx = torch.from_numpy(np.stack([r, s]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(vals), (K, K)).coalesce()


def mk_ops(NET, WT, K):
    if WT is None:
        return P.multi_graph(NET, K)
    return [M.row_mean_op(r, s, K) if w is None else wmean(r, s, w, K) for (r, s), w in zip(NET, WT)]


class WCopies:
    """Training copies with link weights, as FU.CopyView (weighted configuration)."""

    def __init__(self, items, idx, K):
        self.items, self.idx, self.K = items, list(idx), K

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        NET, WT = self.items[self.idx[i]]
        return mk_ops(NET, WT, self.K)


def view(copies, WTs, K):
    if not G["weighted"]:
        return FU.CopyView(copies, range(len(copies)), K)
    return WCopies(list(zip(copies, WTs)), range(len(copies)), K)


def score_all(models, NET, WT, X, K):
    ops = mk_ops(NET, WT, K)
    return {d: P.score("multi", net, X, ops) for d, net in models.items()}


def extend(net, recv, send, K):
    r = np.r_[net[0], recv].astype(np.int64)
    s = np.r_[net[1], send].astype(np.int64)
    assert np.unique(r * K + s).size == r.size, "duplicate entry in a rebuilt network"
    return r, s


def jaccard(l1, l2, K):
    def codes(layer):
        a, b = M.undirected_pairs(np.vstack(layer).astype(np.int64), np.ones(layer[0].size, bool), K)
        return a * K + b
    x, z = codes(l1), codes(l2)
    inter = np.intersect1d(x, z, assume_unique=True).size
    return inter / (x.size + z.size - inter)


# ----------------------------------------------------------------------------- records, splits, campaign tags
def load_rec(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def npay(rec):
    NIP = int(rec["n_items"]) + 1
    return np.bincount(P.pair_codes(rec) // NIP, minlength=len(rec["y"]))


def campaign(rec, acc_mask, min_cnt):
    """Campaign hashtags: used by at least min_cnt records of operation accounts in acc_mask (a tag counts once per
    record), at a higher rate per record than the genuine accounts in acc_mask. Returns (tag flags, record flags)."""
    y, acc = rec["y"], rec["acc"]
    NT = int(rec["n_tags"]) + 1
    sel = acc_mask[acc]
    op_r, gen_r = sel & (y[acc] == 1), sel & (y[acc] == 0)
    rec_h = np.repeat(np.arange(acc.size, dtype=np.int64), np.diff(rec["hoff"]))
    pk = np.unique(rec_h * NT + rec["hidx"])
    pr, ph = pk // NT, pk % NT
    cnt_op = np.bincount(ph[op_r[pr]], minlength=NT)
    cnt_gen = np.bincount(ph[gen_r[pr]], minlength=NT)
    camp = (cnt_op >= min_cnt) & (cnt_op / max(op_r.sum(), 1) > cnt_gen / max(gen_r.sum(), 1))
    flag = np.zeros(acc.size, bool)
    flag[pr[camp[ph]]] = True
    return camp, flag


def subset(rec, keep_nodes):
    """Record table restricted to the accounts keep_nodes (old indices, sorted). Returns (table, newid)."""
    K = len(rec["y"])
    newid = np.full(K, -1, np.int64)
    newid[keep_nodes] = np.arange(keep_nodes.size)
    acc = rec["acc"]
    rk = newid[acc] >= 0
    R_new = np.cumsum(rk) - 1
    rtu, rep = rec["rtu"][rk], rec["reply"][rk]
    rtu_n = np.where(rtu >= 0, np.where(newid[np.maximum(rtu, 0)] >= 0, newid[np.maximum(rtu, 0)], -2), rtu)
    rep_n = np.where(rep >= 0, newid[np.maximum(rep, 0)], -1)
    hl = np.diff(rec["hoff"])
    hoff = np.r_[0, np.cumsum(hl[rk])]
    mrec = np.repeat(np.arange(acc.size), np.diff(rec["moff"]))
    mk = rk[mrec] & (newid[rec["midx"]] >= 0)
    moff = np.r_[0, np.cumsum(np.bincount(R_new[mrec[mk]], minlength=int(rk.sum())))]
    out = {"X": rec["X"][keep_nodes], "y": rec["y"][keep_nodes], "acc": newid[acc[rk]], "rtu": rtu_n,
           "item": rec["item"][rk], "reply": rep_n, "hoff": hoff.astype(np.int64),
           "hidx": rec["hidx"][np.repeat(rk, hl)], "moff": moff.astype(np.int64),
           "midx": newid[rec["midx"][mk]].astype(np.int64), "n_items": rec["n_items"], "n_tags": rec["n_tags"],
           "time": rec["time"][rk]}
    return out, newid


def remap(newid, idx):
    m = newid[idx]
    return m[m >= 0]


def poptrain_split(pop, seed):
    """Campaign filter from training labels only (DESIGN_ROBUST B1)."""
    allr = load_rec(os.path.join(P.DATA_DIR, f"{pop}all_rec.npz"))
    tr, va, te = P.split(allr["y"], seed)
    in_tr = np.zeros(allr["y"].size, bool)
    in_tr[tr] = True
    _, flag = campaign(allr, in_tr, 5)
    keep = np.zeros(allr["y"].size, bool)
    keep[allr["acc"][flag]] = True
    rec, newid = subset(allr, np.nonzero(keep)[0])
    G["info"].update(accounts_all=int(allr["y"].size), accounts_kept=int(keep.sum()))
    return rec, [remap(newid, s) for s in (tr, va, te)]


def prospective_setup(pop, seed):
    """Prospective time split (DESIGN_ROBUST Addition G). Returns the record table of the eligible accounts (rec["X"] =
    attributes at the last record up to the cut), the remapped splits, the attributes at the last record after the cut
    (the early value if there is none) and the cut in ms."""
    allr = load_rec(os.path.join(P.DATA_DIR, f"{pop}all_rec.npz"))
    K = int(allr["y"].size)
    tr, va, te = P.split(allr["y"], seed)
    time, acc, item = allr["time"], allr["acc"], allr["item"]
    assert np.isfinite(time).all(), "missing record times"
    prof = np.load(os.path.join(os.environ["PROF_DIR"], f"{pop}_prof.npz"))
    created = prof["created"]
    assert created.size == acc.size, "profile and record table differ in length"
    age = np.maximum(time / DAY_MS - created, 0.0)

    def latest(mask):
        """Age at the latest record of each account among the records in mask (NaN if the account has none)."""
        out = np.full(K, np.nan)
        idx = np.nonzero(mask)[0]
        o = idx[np.lexsort((time[idx], acc[idx]))]
        last = np.r_[acc[o][1:] != acc[o][:-1], True]
        out[acc[o][last]] = age[o][last]
        return out

    # created is in days: X[:, 3] of the table is the age at each account's latest record overall
    chk = np.abs(allr["X"][:, 3].astype(np.float64) - latest(np.ones(acc.size, bool)))
    G["info"]["created_check_max_abs"] = float(chk.max())
    assert chk.max() < 0.01, "created is not in days"
    # cut: median time of the retweets of training operation accounts
    in_tr = np.zeros(K, bool)
    in_tr[tr] = True
    m = (in_tr & (allr["y"] == 1))[acc] & (item >= 0)
    cut = float(np.median(time[m]))
    early = time <= cut
    # eligibility from records up to the cut (campaign rule of B1, on the early records only)
    rec0 = P.take(allr, early)
    _, flag = campaign(rec0, in_tr, 5)
    flagged = np.zeros(K, bool)
    flagged[rec0["acc"][flag]] = True
    counts = np.bincount(rec0["acc"], minlength=K)
    kept = np.nonzero((counts >= 5) & flagged)[0]
    rec, newid = subset(allr, kept)
    assert (np.bincount(rec["acc"][rec["time"] <= cut], minlength=kept.size) >= 5).all(), "kept account with < 5 early records"
    ea, la = latest(early)[kept], latest(~early)[kept]
    la = np.where(np.isnan(la), ea, la)
    assert np.isfinite(ea).all() and np.isfinite(la).all(), "attributes missing"

    def feats(a):
        return np.stack([a, np.log1p(a)], 1).astype(np.float32)

    rec["X"] = feats(ea)
    G["info"].update(accounts_all=K, accounts_kept=int(kept.size), time_cut_ms=cut)
    return rec, [remap(newid, s) for s in (tr, va, te)], feats(la), cut


def standardise_like(X, ref, tr):
    """M.standardise(ref, tr) applied to X: the mean and sd are those of ref[tr]."""
    mu = ref[tr].mean(0)
    sd = ref[tr].std(0)
    Z = (X - mu) / (sd + 1e-6)
    return np.clip(Z, -5.0, 5.0).astype(np.float32)


def known_split(tr, va, op, seed, frac):
    """Known labels: the same random permutation for all fractions, so the sets are nested (DESIGN_ROBUST D)."""
    rng = np.random.default_rng([seed, 830])
    tr_op, va_op = tr[op[tr]], va[op[va]]
    pt, pv = rng.permutation(tr_op.size), rng.permutation(va_op.size)
    kt, kv = max(5, round(frac * tr_op.size)), max(5, round(frac * va_op.size))
    tr_f = np.sort(np.r_[tr_op[pt[:kt]], tr[~op[tr]]])
    va_f = np.sort(np.r_[va_op[pv[:kv]], va[~op[va]]])
    return tr_f, va_f


# ----------------------------------------------------------------------------- training and evaluation
def train(rec, seed, X, y, tr, va, tr_op, pool_tr, mid, te, K):
    """Multi and Aug as full.main, on the record table rec (construction, copies and selection all on rec)."""
    con = construct(rec, seed)
    base = mk_ops(con[1], con[2], K)
    n_pay = npay(rec)
    copies, WTs, infos = [], [], []
    for k, strat in enumerate(FU.COPY_STRATS):
        nets_k, info = FU.make_copy(rec, seed, k, strat, tr_op, n_pay, pool_tr, mid, K)
        assert pool_tr[rec["acc"][info["src"]]].all(), "copy source outside training genuine accounts"
        assert np.isin(info["half"], tr_op).all() and not np.isin(info["half"], te).any(), "copy attacker not training"
        assert np.isin(info["new_acc"], info["half"]).all(), "copy added activity outside its attackers"
        copies.append(nets_k)
        WTs.append(shared_wt(G["last"], nets_k) if G["weighted"] else None)
        infos.append({k_: info[k_] for k_ in ("strategy", "c", "attackers", "added", "short", "mid")})
    models = {"multi": P.fit("multi", X, y, tr, va, base, None, seed),
              "aug": P.fit("multi", X, y, tr, va, base, view(copies, WTs, K), seed)}
    return models, con, infos


def load_models(path, d):
    sd = torch.load(path, weights_only=True)
    models = {}
    for k, state in sd.items():
        net = P.build("multi", d)
        net.load_state_dict(state)
        net.eval()
        models[k] = net
    return models


def put(out, cond, S, alive):
    for d, s in S.items():
        assert np.isfinite(s).all(), f"non-finite score {d} {cond}"
        out[f"s|{d}|{cond}"] = s.astype(np.float32)
    out[f"alive|{cond}"] = np.asarray(alive, np.int32)


def esc_at(sc, lim, alive, test_op, P_tot):
    """Escaped payload: alive payload pairs of unflagged test operation accounts over all test payload pairs."""
    return float(alive[test_op][~(sc > lim)[test_op]].sum() / P_tot)


def new_links(NET_h, NET_c, att, y, K):
    """Per network: entries with receiver in att and sender genuine, in the rebuilt but not the clean network."""
    out = []
    for (rh, sh), (rc, sc) in zip(NET_h, NET_c):
        sel = np.isin(rh, att) & (y[sh] == 0)
        code = rh[sel].astype(np.int64) * K + sh[sel]
        new = code[~np.isin(code, rc.astype(np.int64) * K + sc)]
        out.append((new // K, new % K))
    return out


def partner_draws(new, NET_c, att, gen_all, seed, K):
    """one_way and two_way links: per network and attacker as many distinct random genuine senders as the attacker's
    new links in that network, none already a neighbour in the clean network. Both lists use the same draws."""
    one, two = [], []
    for r, ((nr, _), (cr, cs)) in enumerate(zip(new, NET_c)):
        rng = np.random.default_rng([seed, 820, r])
        o = np.argsort(cr, kind="stable")
        cr_s, cs_s = cr[o], cs[o]
        cnt = np.bincount(nr, minlength=K)
        R_, S_ = [], []
        for i in att.tolist():
            c = int(cnt[i])
            if c == 0:
                continue
            lo, hi = np.searchsorted(cr_s, i, "left"), np.searchsorted(cr_s, i, "right")
            free = np.ones(K, bool)
            free[cs_s[lo:hi]] = False
            cand = gen_all[free[gen_all]]
            assert cand.size >= c, "not enough genuine partners"
            S_ += rng.choice(cand, c, replace=False).tolist()
            R_ += [i] * c
        R_, S_ = np.array(R_, np.int64), np.array(S_, np.int64)
        one.append((R_, S_))
        two.append((np.r_[R_, S_], np.r_[S_, R_]))
    return one, two


def ref_extras(out, rec, rec_a, seed, models, X, con_c, con_h, n_pay, alive_h, att, PAY):
    """Extras of the reference run (DESIGN_ROBUST A): payload table, tie-break, layer ablations, steps, neighbours."""
    K, y = len(rec["y"]), rec["y"]
    NIP = int(rec["n_items"]) + 1
    L_c, NET_c, _ = con_c
    L_h, NET_h, _ = con_h
    # payload table (A1 campaign flag as in records.select, per record)
    # tags are chosen on the table without the hashtag filter: the filtered one overstates the genuine rates.
    # Tag and item indices are those of the same ingestion.
    allr = load_rec(os.path.join(P.DATA_DIR, f"{out['pop']}all_rec.npz"))
    assert int(allr["n_items"]) == NIP - 1 and int(allr["n_tags"]) == int(rec["n_tags"]), "different item or tag index"
    camp, flag = campaign(allr, np.ones(allr["y"].size, bool), 10)
    G["info"]["campaign_tags"] = int(camp.sum())
    item_camp = np.zeros(NIP - 1, bool)
    item_camp[allr["item"][flag & (allr["item"] >= 0)]] = True
    del allr, flag
    C0 = P.pair_codes(rec)
    nop = np.bincount(C0[y[C0 // NIP] == 1] % NIP, minlength=NIP - 1)
    it = PAY % NIP
    out.update(pay_acc=PAY // NIP, pay_item=it, pay_camp=item_camp[it], pay_nop=nop[it])
    # A2 tie-breaking: layers rebuilt with other seeds, models unchanged
    jac = np.zeros((5, 2, 2))
    for j in range(1, 6):
        Lj, NETj, _ = construct(rec, seed + 10000 * j)
        Hj, NEThj, _ = construct(rec_a, seed + 10000 * j)
        put(out, f"clean_tie{j}", score_all(models, NETj, None, X, K), n_pay)
        put(out, f"shadow2_tie{j}", score_all(models, NEThj, None, X, K), alive_h)
        for c, (Lx, Lr) in enumerate(((Lj, L_c), (Hj, L_h))):
            for n, r in enumerate((3, 4)):
                jac[j - 1, c, n] = jaccard(Lx[r], Lr[r], K)
    out["jac"] = jac
    # A3 which network carries the damage
    for r in range(5):
        put(out, f"only{r}", score_all(models, [NET_h[k] if k == r else NET_c[k] for k in range(5)], None, X, K),
            alive_h)
        put(out, f"but{r}", score_all(models, [NET_c[k] if k == r else NET_h[k] for k in range(5)], None, X, K),
            alive_h)
    # A4 steps from added links to rebuilt networks
    gen_all = np.nonzero(y == 0)[0]
    new = new_links(NET_h, NET_c, att, y, K)
    er, es = P.edge_entries(att, n_pay, 2.0, gen_all, np.random.default_rng([seed, zlib.crc32(b"edge"), 200]))
    NET_e = [(np.r_[r, er], np.r_[s, es]) if k in (0, 3) else (r, s) for k, (r, s) in enumerate(NET_c)]
    put(out, "edge", score_all(models, NET_e, None, X, K), n_pay)
    one, two = partner_draws(new, NET_c, att, gen_all, seed, K)
    put(out, "one_way", score_all(models, [extend(NET_c[r], *one[r], K) for r in range(5)], None, X, K), n_pay)
    put(out, "two_way", score_all(models, [extend(NET_c[r], *two[r], K) for r in range(5)], None, X, K), n_pay)
    put(out, "partners", score_all(models, [extend(NET_c[r], np.r_[new[r][0], new[r][1]],
                                                   np.r_[new[r][1], new[r][0]], K) for r in range(5)],
                                   None, X, K), n_pay)
    # neighbour counts of the attackers
    for name, NET in (("clean", NET_c), ("hid", NET_h)):
        g_n = np.zeros((5, att.size), np.int32)
        o_n = np.zeros((5, att.size), np.int32)
        for r, (rr, ss) in enumerate(NET):
            g_n[r] = np.bincount(rr[y[ss] == 0], minlength=K)[att]
            o_n[r] = np.bincount(rr[y[ss] == 1], minlength=K)[att]
        out[f"nb_gen_{name}"], out[f"nb_op_{name}"] = g_n, o_n


def escape_log(out, gen_va, test_op, P_tot):
    res = {}
    for key in out:
        if not key.startswith("s|"):
            continue
        _, d, c = key.split("|")
        sc, alive = out[key], out[f"alive|{c}"]
        fixed = float(np.quantile(out[f"s|{d}|clean"][gen_va], P.QS["fpr5"]))
        reset = float(np.quantile(sc[gen_va], P.QS["fpr5"]))
        res[f"{d}|{c}"] = [round(esc_at(sc, fixed, alive, test_op, P_tot), 6),
                           round(esc_at(sc, reset, alive, test_op, P_tot), 6)]
    return res


def save(outdir, name, out, sub=""):
    d = os.path.join(outdir, sub)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name)
    np.savez(path + ".tmp.npz", **out)
    os.replace(path + ".tmp.npz", path)
    return path


def emit(t0, pop, seed, cfg, extra):
    line = {"pop": pop, "seed": seed, "config": cfg, "wall_s": round(time.perf_counter() - t0, 1),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
            **G["info"], **extra}
    print(json.dumps(line), file=sys.stderr, flush=True)


def run(pop, seed, cfg, outdir, build_only):
    t0 = time.perf_counter()
    G["seed"] = seed
    set_config(cfg)
    X_late, cut = None, None
    if cfg == "prospective":
        rec, (tr, va, te), X_late, cut = prospective_setup(pop, seed)
    elif cfg == "poptrain":
        rec, (tr, va, te) = poptrain_split(pop, seed)
    else:
        name = f"{pop}all_rec.npz" if cfg == "popall" else f"{pop}_rec.npz"
        rec = load_rec(os.path.join(P.DATA_DIR, name))
        tr, va, te = P.split(rec["y"], seed)
    if build_only:
        construct(rec, seed)
        emit(t0, pop, seed, cfg, {"build_only": True})
        return
    y = rec["y"]
    K = int(y.size)
    op = y == 1
    pool_all, gen_all = ~op, np.nonzero(~op)[0]
    tr_gen = tr[~op[tr]]
    pool_tr = np.zeros(K, bool)
    pool_tr[tr_gen] = True
    test_op = te[op[te]]
    X = torch.from_numpy(M.standardise(rec["X"], tr))
    X_ev = X                                   # evaluation attributes: those of X unless prospective
    if cfg == "prospective":
        assert np.array_equal(standardise_like(rec["X"], rec["X"], tr), X.numpy()), "standardisation mismatch"
        X_ev = torch.from_numpy(standardise_like(X_late, rec["X"], tr))
    tr_fit, va_fit = known_split(tr, va, op, seed, KNOWN[cfg]) if cfg in KNOWN else (tr, va)
    tr_op = tr_fit[op[tr_fit]]
    share = tr_gen.size / gen_all.size
    mid = (max(1, round(P.MID_LO * share)), round(P.MID_HI * share))
    out = {"y": y, "tr": tr, "va": va, "te": te, "tr_fit": tr_fit, "va_fit": va_fit,
           "pop": np.array(pop), "config": np.array(cfg), "seed": np.array(seed)}
    rec_t = rec_e = rec
    if cfg == "time":
        m = op[rec["acc"]] & (rec["item"] >= 0)
        cut = float(np.nanmedian(rec["time"][m]))
        late = rec["time"] > cut          # NaN times stay in the first part
        rec_t, rec_e = P.take(rec, ~late), P.take(rec, late)
        G["info"]["time_cut_ms"] = cut
    if cfg == "prospective":
        late = rec["time"] > cut
        rec_t, rec_e = P.take(rec, ~late), P.take(rec, late)
        assert (rec_t["time"] <= cut).all() and (rec_e["time"] > cut).all(), "record on the wrong side of the cut"
    if cfg == "cross":
        other = "uae" if pop == "hond" else "hond"
        models = load_models(os.path.join(outdir, "models", f"{other}_{seed}.pt"), X.shape[1])
        con_t, infos = construct(rec_t, seed), []
    else:
        models, con_t, infos = train(rec_t, seed, X, y, tr_fit, va_fit, tr_op, pool_tr, mid, te, K)
    if cfg in ("time", "prospective"):
        put(out, "early_clean", score_all(models, con_t[1], con_t[2], X, K), npay(rec_t))
    # evaluation on rec_e
    n_pay = npay(rec_e)
    NIP = int(rec_e["n_items"]) + 1
    C_e = P.pair_codes(rec_e)
    PAY = C_e[np.isin(C_e // NIP, test_op)]
    P_tot = int(PAY.size)
    att = test_op[n_pay[test_op] > 0]
    assert n_pay.sum() == C_e.size and n_pay[test_op].sum() == P_tot, "payload sums"
    con_e = con_t if rec_e is rec_t else construct(rec_e, seed)
    put(out, "clean", score_all(models, con_e[1], con_e[2], X_ev, K), n_pay)
    rng = np.random.default_rng([seed, zlib.crc32(b"shadow"), 200])
    rec_a, info_h = FU.cover(rec_e, "shadow", np.ceil(2.0 * n_pay[att]).astype(np.int64), att, pool_all, rng)
    FU.add_times(rec_e, rec_a, info_h["src"], pool_all, seed)
    codes_a = P.pair_codes(rec_a)
    assert np.isin(PAY, codes_a).all(), "cover removed a payload pair"
    alive_h = np.bincount(PAY[np.isin(PAY, codes_a)] // NIP, minlength=K)
    con_h = construct(rec_a, seed)
    put(out, "shadow2", score_all(models, con_h[1], con_h[2], X_ev, K), alive_h)
    if cfg == "ref":
        ref_extras(out, rec_e, rec_a, seed, models, X, con_e, con_h, n_pay, alive_h, att, PAY)
        mdir = os.path.join(outdir, "models")
        os.makedirs(mdir, exist_ok=True)
        mpath = os.path.join(mdir, f"{pop}_{seed}.pt")
        torch.save({k: m.state_dict() for k, m in models.items()}, mpath + ".tmp")
        os.replace(mpath + ".tmp", mpath)
    path = save(outdir, f"{pop}_{seed}_{cfg}.npz", {**out, "n_pay": n_pay, "att": att})
    emit(t0, pop, seed, cfg, {"out": path, "escaped_fixed_reset": escape_log(out, remap_va(va, y), test_op, P_tot),
                              "copies": infos, "hidden": {"added": info_h["added"], "short": info_h["short"]}})


def remap_va(va, y):
    return va[y[va] == 0]


# ----------------------------------------------------------------------------- check
def check(path):
    z = np.load(path)
    pop, seed = str(z["pop"]), int(z["seed"])
    y, va, te, n_pay = z["y"], z["va"], z["te"], z["n_pay"]
    op = y == 1
    test_op, gen_va, gen_te = te[op[te]], va[~op[va]], te[~op[te]]
    P_tot = int(n_pay[test_op].sum())
    ref = {}
    with gzip.open(os.path.join(HERE, "records", "full_main.jsonl.gz"), "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r["pop"] == pop and r["seed"] == seed and r["detector"] in ("multi", "aug_all"):
                ref[(r["detector"], r["attack"], float(r["strength"]))] = r
    names = {"clean": ("clean", 0.0), "shadow2": ("shadow", 2.0), "edge": ("edge", 2.0)}
    worst, rows = 0.0, []
    for det, fdet in (("multi", "multi"), ("aug", "aug_all")):
        fixed = float(np.quantile(z[f"s|{det}|clean"][gen_va], P.QS["fpr5"]))
        for cond, (att_name, s) in names.items():
            if f"s|{det}|{cond}" not in z.files:
                continue
            sc, alive = z[f"s|{det}|{cond}"], z[f"alive|{cond}"]
            for lim_name, lim in (("fpr5", fixed), ("recal5", float(np.quantile(sc[gen_va], P.QS["fpr5"])))):
                got_esc = esc_at(sc, lim, alive, test_op, P_tot)
                got_gf = float((sc > lim)[gen_te].mean())
                want = ref[(fdet, att_name, s)][lim_name]
                worst = max(worst, abs(got_esc - want["escaped"]), abs(got_gf - want["gen_flag"]))
                rows.append(f"{det:5s} {cond:8s} {lim_name:6s} escaped {got_esc:.6f} (full {want['escaped']:.6f})"
                            f"  gen_flag {got_gf:.6f} (full {want['gen_flag']:.6f})")
    print("\n".join(rows))
    print(f"max abs difference {worst:.3g} over {len(rows)} comparisons (pop {pop}, seed {seed})")
    assert worst < 1e-6, "check failed"


def main():
    if sys.argv[1] == "check":
        check(sys.argv[2])
        return
    pop, seed, cfg, outdir = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    assert pop in ("hond", "uae") and cfg in CONFIGS, "unknown population or configuration"
    run(pop, seed, cfg, outdir, "--build-only" in sys.argv[5:])


if __name__ == "__main__":
    main()
