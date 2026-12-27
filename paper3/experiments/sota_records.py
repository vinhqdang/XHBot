#!/usr/bin/env python3
"""Two published-method detectors for paper 3, computed from the record table of records.py.

  tam_betas(rec)                       -> 5 decay rates (per hour), one per action type, chosen on clean data
  tam_groups(rec, betas, seed)         -> (membership [K] int64, strength [K] float64), Leiden multiplex
  tam_score(rec, betas, y, tr, seed)   -> float64 [K]; reads labels at index tr only
  nul_scores(rec, m, seed)             -> {"product": [K], "degree": [K]} float64; accounts not retained score 0

tam (Iannucci et al., ICWSM 2026): time-aware weights between accounts that use the same content (retweeted
tweet, retweeted account, hashtag, mention, reply), communities by Leiden on the multiplex of the five layers.
nul (Silva et al., arXiv 2610.17533): TF-IDF cosine between accounts' retweeted tweets and non-retweet hashtags,
p-values against a null model that redraws each account's items by activity and popularity, products over indicators.

Action types of tam (layer numbers): 1 retweeted tweet, 2 retweeted account, 3 hashtag, 4 mention, 5 reply.
Within one record a hashtag or a mention counts once per content. Self use (retweet of oneself, mention of oneself,
reply to oneself) is not counted, as in records.build_layers.
"""
import math
import random
import sys

import igraph
import leidenalg
import numpy as np
import scipy.sparse as sp
from numba import njit, prange
from scipy.stats import rankdata

sys.dont_write_bytecode = True

NK_MAX = 100                                   # contents used by more than this many accounts are dropped
HALF_LIFE_MIN = (1.0, 10.0, 60.0, 360.0, 1440.0, 10080.0, 43200.0)
MS_PER_HOUR = 3.6e6
CUT = math.log(1000.0)                         # contributions with exp(-beta dt) < 1e-3 are ignored
TAM_FALLBACK_HL_MIN = 1440.0                   # used only for a layer with no tie at all
TAM_TIE_SCALE = 1e-6

NUL_BINS = 16
NUL_VEC = 300                                  # simulated vectors per activity bin
NUL_B = 20000                                  # null cosines per bin pair
NUL_SHUF = 20                                  # shuffles for the null idf
NUL_MIN_USERS = 10                             # items used by at least this many accounts
NUL_BLK = 256                                  # rows per block of the pairwise pass


def _rate(half_life_min):
    """Decay rate per hour of a half-life given in minutes."""
    return math.log(2.0) / (half_life_min / 60.0)


# ============================================================================ tam
def _occurrences(rec, layer):
    """(account, content, time ms) per use, deduplicated per record and content, finite times only."""
    acc = rec["acc"]
    t = rec["time"]
    R = acc.size
    if layer == 1:
        rr = np.nonzero(rec["item"] >= 0)[0].astype(np.int64)
        c = rec["item"][rr]
    elif layer == 2:
        rtu = rec["rtu"]
        rr = np.nonzero((rtu >= 0) & (rtu != acc))[0].astype(np.int64)
        c = rtu[rr]
    elif layer == 5:
        rep = rec["reply"]
        rr = np.nonzero((rep >= 0) & (rep != acc))[0].astype(np.int64)
        c = rep[rr]
    elif layer in (3, 4):
        off, vals = (rec["hoff"], rec["hidx"]) if layer == 3 else (rec["moff"], rec["midx"])
        rr_all = np.repeat(np.arange(R, dtype=np.int64), np.diff(off))
        c = vals.astype(np.int64)
        if layer == 4:
            keep = c != acc[rr_all]
            rr_all, c = rr_all[keep], c[keep]
        nc = int(c.max()) + 1 if c.size else 1
        key = np.unique(rr_all * nc + c)
        rr, c = key // nc, key % nc
    else:
        raise ValueError("layer must be 1..5")
    keep = np.isfinite(t[rr])
    rr, c = rr[keep], c[keep]
    return acc[rr].astype(np.int64), c.astype(np.int64), t[rr].astype(np.float64)


def _segments(u, c, t, nk_max):
    """Sort uses by (content, account, time); one segment per (content, account); groups = contents used by 2..nk_max accounts."""
    order = np.lexsort((t, u, c))
    u, c, t = u[order], c[order], t[order]
    n = u.size
    if n == 0:
        e = np.empty(0, np.int64)
        return e, e, e, t, e, e
    new = np.ones(n, dtype=bool)
    new[1:] = (c[1:] != c[:-1]) | (u[1:] != u[:-1])
    sst = np.nonzero(new)[0].astype(np.int64)
    sen = np.r_[sst[1:], n].astype(np.int64)
    seg_u, seg_c = u[sst], c[sst]
    nseg = sst.size
    newg = np.ones(nseg, dtype=bool)
    newg[1:] = seg_c[1:] != seg_c[:-1]
    gs = np.nonzero(newg)[0].astype(np.int64)
    ge = np.r_[gs[1:], nseg].astype(np.int64)
    ng = ge - gs
    keep = (ng >= 2) & (ng <= nk_max)
    return seg_u, sst, sen, t, gs[keep], ge[keep]


@njit(cache=False)
def _fwd(T, a0, a1, b0, b1, bp, cut):
    """Sum over uses t of segment A of exp(-bp (t' - t)), t' the first use of segment B with t' >= t."""
    s = 0.0
    p = b0
    for i in range(a0, a1):
        t = T[i]
        while p < b1 and T[p] < t:
            p += 1
        if p >= b1:
            break
        x = bp * (T[p] - t)
        if x <= cut:
            s += math.exp(-x)
    return s


@njit(cache=False)
def _tam_kernel(seg_u, sst, sen, T, gs, ge, gn, bp, cut, K, keys, w):
    idx = 0
    for g in range(gs.size):
        inv = 1.0 / (gn[g] - 1)
        for i in range(gs[g], ge[g]):
            for j in range(i + 1, ge[g]):
                u = seg_u[i]
                v = seg_u[j]
                s = _fwd(T, sst[i], sen[i], sst[j], sen[j], bp, cut) + \
                    _fwd(T, sst[j], sen[j], sst[i], sen[i], bp, cut)
                if u < v:
                    keys[idx] = u * K + v
                else:
                    keys[idx] = v * K + u
                w[idx] = s * inv
                idx += 1


def _tam_edges(rec, layer, betas, nk_max=NK_MAX):
    """Yield (beta, uk, s) for each beta: unordered pairs uk = lo*K+hi with weight s > 0 for one action layer."""
    K = int(rec["y"].size)
    u, c, t = _occurrences(rec, layer)
    seg_u, sst, sen, T, gs, ge = _segments(u, c, t, nk_max)
    gn = ge - gs
    P = int((gn * (gn - 1) // 2).sum())
    if P == 0:
        for b in betas:
            yield b, np.empty(0, np.int64), np.empty(0, np.float64)
        return
    keys = np.empty(P, np.int64)
    w = np.empty(P, np.float64)
    perm = starts = uk = None
    for b in betas:
        _tam_kernel(seg_u, sst, sen, T, gs, ge, gn, b / MS_PER_HOUR, CUT, K, keys, w)
        if perm is None:
            perm = np.argsort(keys, kind="stable")
            ks = keys[perm]
            starts = np.r_[0, np.nonzero(ks[1:] != ks[:-1])[0] + 1]
            uk = ks[starts]
        s = np.add.reduceat(w[perm], starts)
        keep = s > 0
        yield b, uk[keep], s[keep]


def _graph(K, uk, s):
    u, v = uk // K, uk % K
    g = igraph.Graph(n=K, edges=np.column_stack([u, v]).tolist())
    g.es["weight"] = s.tolist()
    return g


def tam_betas(rec, seed=0, return_q=False):
    """Per action type, the half-life (as a rate per hour) with the highest weighted modularity of its Leiden partition.

    Uses igraph's Leiden implementation (about ten times faster than leidenalg on these layers, same objective),
    two iterations as in leidenalg's default, with its random generator seeded.
    With return_q, also returns the modularity per layer and half-life (a dict keyed by layer, then half-life in minutes).
    """
    K = int(rec["y"].size)
    rates = [_rate(h) for h in HALF_LIFE_MIN]
    out, qs = [], {}
    igraph.set_random_number_generator(random.Random(seed))
    for layer in range(1, 6):
        best = None
        qs[layer] = {}
        for (hl, rate), (b, uk, s) in zip(zip(HALF_LIFE_MIN, rates), _tam_edges(rec, layer, rates)):
            if s.size == 0:
                continue
            g = _graph(K, uk, s)
            memb = g.community_leiden(objective_function="modularity", weights="weight", n_iterations=2).membership
            q = g.modularity(memb, weights="weight")
            qs[layer][hl] = q
            if best is None or q > best[0]:
                best = (q, b)
        out.append(best[1] if best is not None else _rate(TAM_FALLBACK_HL_MIN))
    return (out, qs) if return_q else out


def _tam_fit(rec, betas, seed):
    K = int(rec["y"].size)
    graphs, layers = [], []
    has_tie = np.zeros(K, dtype=bool)
    for layer in range(1, 6):
        _, uk, s = next(_tam_edges(rec, layer, [betas[layer - 1]]))
        graphs.append(_graph(K, uk, s))
        u, v = uk // K, uk % K
        has_tie[u] = True
        has_tie[v] = True
        layers.append((u, v, s))
    memb, _ = leidenalg.find_partition_multiplex(graphs, leidenalg.ModularityVertexPartition,
                                                 layer_weights=[1] * 5, n_iterations=2, seed=seed,
                                                 weights="weight")
    memb = np.asarray(memb, dtype=np.int64)
    strength = np.zeros(K, dtype=np.float64)
    for u, v, s in layers:
        same = memb[u] == memb[v]
        strength += np.bincount(u[same], s[same], minlength=K) + np.bincount(v[same], s[same], minlength=K)
    return memb, strength, has_tie


def tam_groups(rec, betas, seed):
    memb, strength, _ = _tam_fit(rec, betas, seed)
    return memb, strength


def tam_score(rec, betas, y, tr, seed):
    """Share of training operation accounts in the account's group, against the training genuine share.

    Accounts with no tie in any layer keep the value 0.5 (their own group, as the method gives no evidence).
    The tie-break adds 1e-6 times the normalised rank of the within-group strength, with sign + if the group score
    is above 0.5 and - otherwise (so for an isolated account, which takes 0.5, the sign is -). Isolated accounts are
    ordered at random among themselves, so that a threshold can fall inside their block.
    """
    memb, strength, has_tie = _tam_fit(rec, betas, seed)
    K = memb.size
    tr = np.asarray(tr, dtype=np.int64)
    ytr = np.asarray(y)[tr]
    G = int(memb.max()) + 1
    n_op = float((ytr == 1).sum())
    n_gen = float((ytr == 0).sum())
    O = np.bincount(memb[tr][ytr == 1], minlength=G).astype(np.float64)
    Gc = np.bincount(memb[tr][ytr == 0], minlength=G).astype(np.float64)
    prior = 1.0 / (n_op + n_gen)                 # one prior account split by class share: no evidence gives 0.5
    fo = O / n_op + prior
    fg = Gc / n_gen + prior
    grp = fo / (fo + fg)
    gscore = grp[memb]
    gscore[~has_tie] = 0.5
    sign = np.where(gscore > 0.5, 1.0, -1.0)
    r = (rankdata(strength, method="average") - 1.0) / max(K - 1, 1)
    jit = np.random.default_rng([seed, 920]).random(K)      # accounts without a tie are equal otherwise
    return (gscore + TAM_TIE_SCALE * (sign * r + np.where(has_tie, 0.0, 1e-3 * jit))).astype(np.float64)


# ============================================================================ nul
def _nul_occ(rec, ind):
    """Occurrences of an indicator: (account, item, record, item-space size)."""
    acc = rec["acc"]
    R = acc.size
    if ind == 1:
        rr = np.nonzero(rec["item"] >= 0)[0].astype(np.int64)
        it = rec["item"][rr].astype(np.int64)
        nt = int(rec["n_items"]) + 1
    else:
        ok = (rec["item"] < 0) & (rec["rtu"] == -1)
        rec_h = np.repeat(np.arange(R, dtype=np.int64), np.diff(rec["hoff"]))
        keep = ok[rec_h]
        nt = int(rec["n_tags"]) + 1
        key = np.unique(rec_h[keep] * nt + rec["hidx"][keep].astype(np.int64))
        rr, it = key // nt, key % nt
    return acc[rr].astype(np.int64), it.astype(np.int64), rr, nt


def _nul_indicator(rec, ind, m, seed):
    """Filters, TF-IDF matrix (K x J, rows L2-normalised, zero for accounts not retained) and null tables.

    Returns None when no account is retained. Null tables: bins (per account, -1 if not retained) and tab
    [bins, bins, NUL_B] sorted null cosines.
    """
    K = int(rec["y"].size)
    u, it, rr, nt = _nul_occ(rec, ind)
    if rr.size == 0:
        return None
    ur, first = np.unique(rr, return_index=True)               # qualifying records, once each
    qual = np.bincount(u[first], minlength=K)
    k1 = qual >= m
    sel = k1[u]
    u, it = u[sel], it[sel]
    pk = np.unique(u * nt + it)
    nj = np.bincount(pk % nt, minlength=nt)
    kj = nj >= NUL_MIN_USERS
    sel = kj[it]
    u, it = u[sel], it[sel]
    nd = np.bincount(np.unique(u * nt + it) // nt, minlength=K)
    k2 = nd >= m
    sel = k2[u]
    u, it = u[sel], it[sel]
    if u.size == 0:
        return None
    ck, cc = np.unique(u * nt + it, return_counts=True)        # distinct (account, item) and counts c_aj
    ca, cj_raw = ck // nt, ck % nt
    items, col = np.unique(cj_raw, return_inverse=True)
    J = items.size
    N = int(k2.sum())
    n_j = np.bincount(col, minlength=J).astype(np.float64)   # retained accounts per item
    idf = np.log(1.0 + N / n_j)
    C = sp.csr_matrix((cc.astype(np.float64), (ca, col)), shape=(K, J))
    W = C.multiply(idf[None, :]).tocsr()
    Wn = _l2_rows(W)

    occ_col = col[np.searchsorted(ck, u * nt + it)]           # item index of each occurrence
    n_occ = occ_col.size
    act = np.bincount(u, minlength=K)                          # activity k of each account

    # null idf: average over shuffles of ln(1 + N / n_j) computed on the redrawn networks
    rng = np.random.default_rng([seed, ind, 1])
    rep_acc = np.repeat(np.arange(K, dtype=np.int64), act)
    sums = np.zeros(J)
    cnts = np.zeros(J)
    for _ in range(NUL_SHUF):
        draws = occ_col[rng.integers(0, n_occ, size=n_occ)]
        keyd = np.unique(rep_acc * J + draws)
        nj_s = np.bincount(keyd % J, minlength=J)
        ok = nj_s > 0
        sums[ok] += np.log(1.0 + N / nj_s[ok])
        cnts[ok] += 1
    idf_null = np.where(cnts > 0, sums / np.maximum(cnts, 1.0), idf)

    # activity bins (logarithmic) and representative activity (median) of each non-empty bin
    ret = np.nonzero(k2)[0]
    actr = act[ret]
    kmin, kmax = int(actr.min()), int(actr.max())
    if kmin == kmax:
        lab = np.zeros(ret.size, dtype=np.int64)
    else:
        edges = np.geomspace(kmin, kmax + 1.0, NUL_BINS + 1)
        lab = np.clip(np.searchsorted(edges, actr, side="right") - 1, 0, NUL_BINS - 1)
    _, lab = np.unique(lab, return_inverse=True)
    nb = int(lab.max()) + 1
    bins = np.full(K, -1, dtype=np.int64)
    bins[ret] = lab
    reps = [max(1, int(round(float(np.median(actr[lab == b]))))) for b in range(nb)]

    rng2 = np.random.default_rng([seed, ind, 2])
    Ms = []
    for b in range(nb):
        draws = occ_col[rng2.integers(0, n_occ, size=(NUL_VEC, reps[b]))]
        vkey = (np.arange(NUL_VEC, dtype=np.int64)[:, None] * J + draws).ravel()
        uk, cnt = np.unique(vkey, return_counts=True)
        Mv = sp.csr_matrix((cnt * idf_null[uk % J], (uk // J, uk % J)), shape=(NUL_VEC, J))
        Ms.append(_l2_rows(Mv.tocsr()))
    tab = np.empty((nb, nb, NUL_B), dtype=np.float64)
    for b1 in range(nb):
        for b2 in range(b1, nb):
            G = (Ms[b1] @ Ms[b2].T).toarray()
            vals = G[np.triu_indices(NUL_VEC, 1)] if b1 == b2 else G.ravel()
            pick = rng2.choice(vals.size, NUL_B, replace=False)
            tab[b1, b2] = np.sort(vals[pick])
            tab[b2, b1] = tab[b1, b2]
    return {"W": Wn, "WT": Wn.T.tocsr(), "bins": bins, "tab": tab, "N": N, "J": J, "reps": reps,
            "items": items}


def _l2_rows(M):
    nrm = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    nrm[nrm == 0] = 1.0
    return (sp.diags(1.0 / nrm) @ M).tocsr()


@njit(cache=False)
def _lp(tab, ba, bc, s, B):
    """log p of a cosine s between bins ba and bc: (1 + #null >= s) / (1 + B)."""
    cnt = B - np.searchsorted(tab[ba, bc], s)
    return math.log((1.0 + cnt) / (1.0 + B))


@njit(parallel=True, cache=False)
def _nul_block(G1, G2, bin1, bin2, tab1, tab2, r0, B, prod, deg, lab, eop, egen):
    nr, K = G1.shape
    thr = math.log(0.05)
    for i in prange(nr):
        a = r0 + i
        ssum = 0.0
        so = 0.0
        sg = 0.0
        cnt = 0
        for c in range(K):
            if c == a:
                continue
            lp = 0.0
            s1 = G1[i, c]
            if s1 > 0.0:
                lp += _lp(tab1, bin1[a], bin1[c], s1, B)
            s2 = G2[i, c]
            if s2 > 0.0:
                lp += _lp(tab2, bin2[a], bin2[c], s2, B)
            if lp < 0.0:
                ssum += -lp
                if lab[c] == 1:
                    so += -lp
                elif lab[c] == 2:
                    sg += -lp
                if lp < thr:
                    cnt += 1
        prod[a] = ssum
        deg[a] = cnt
        eop[a] = so
        egen[a] = sg


def _gram(st, r0, r1, K):
    if st is None:
        return np.zeros((r1 - r0, K), dtype=np.float64)
    return (st["W"][r0:r1] @ st["WT"]).toarray()


def nul_scores(rec, m=10, seed=0, y=None, tr=None):
    """Account scores "product" and "degree" of the paper. With labels y read at tr only, also "vote" (not in the paper):
    evidence -log p from training operation partners against training genuine partners, each divided by its class size;
    0.5 without evidence."""
    K = int(rec["y"].size)
    lab = np.zeros(K, dtype=np.int64)
    if tr is not None:
        lab[tr] = np.where(y[tr] == 1, 1, 2)
    eop, egen = np.zeros(K), np.zeros(K)
    sts = [_nul_indicator(rec, ind, m, seed) for ind in (1, 2)]
    none_bins = np.full(K, -1, dtype=np.int64)
    none_tab = np.zeros((1, 1, 1), dtype=np.float64)
    bins = [st["bins"] if st is not None else none_bins for st in sts]
    tabs = [st["tab"] if st is not None else none_tab for st in sts]
    prod = np.zeros(K, dtype=np.float64)
    deg = np.zeros(K, dtype=np.float64)
    for r0 in range(0, K, NUL_BLK):
        r1 = min(K, r0 + NUL_BLK)
        G1 = _gram(sts[0], r0, r1, K)
        G2 = _gram(sts[1], r0, r1, K)
        _nul_block(G1, G2, bins[0], bins[1], tabs[0], tabs[1], r0, NUL_B, prod, deg, lab, eop, egen)
    out = {"product": prod, "degree": deg}
    if tr is not None:
        no, ng = max((lab == 1).sum(), 1), max((lab == 2).sum(), 1)
        a, b = eop / no + 1.0 / (no + ng), egen / ng + 1.0 / (no + ng)
        jit = np.random.default_rng([seed, 921]).random(K)  # accounts without evidence are ordered at random
        out["vote"] = np.where(eop + egen > 0, a / (a + b), 0.5 + 1e-9 * jit)
    return out


def nul_pair_pvalues(rec, m=10, seed=0):
    """Test helper for small tables: pairs a < c that share an item in at least one indicator.

    Returns (A, C, S1, P1, S2, P2): cosines and p-values per indicator; cosine 0 and p 1 where the pair shares
    no item in that indicator.
    """
    K = int(rec["y"].size)
    sts = [_nul_indicator(rec, ind, m, seed) for ind in (1, 2)]
    pairs = {}
    for k, st in enumerate(sts):
        if st is None:
            continue
        G = (st["W"] @ st["WT"]).tocoo()
        keep = G.row < G.col
        a, c, s = G.row[keep], G.col[keep], G.data[keep]
        p = np.ones(a.size)
        ba, bc = st["bins"][a], st["bins"][c]
        for x in np.unique(ba * 1000 + bc):
            sel = (ba * 1000 + bc) == x
            tab = st["tab"][x // 1000, x % 1000]
            cnt = NUL_B - np.searchsorted(tab, s[sel])
            p[sel] = (1.0 + cnt) / (1.0 + NUL_B)
        for ai, ci, si, pi in zip(a.tolist(), c.tolist(), s.tolist(), p.tolist()):
            pairs.setdefault((ai, ci), [0.0, 1.0, 0.0, 1.0])[2 * k] = si
            pairs[(ai, ci)][2 * k + 1] = pi
    out = sorted(pairs.items())
    A = np.array([k[0] for k, _ in out], dtype=np.int64)
    C = np.array([k[1] for k, _ in out], dtype=np.int64)
    V = np.array([v for _, v in out], dtype=np.float64).reshape(-1, 4)
    return A, C, V[:, 0], V[:, 1], V[:, 2], V[:, 3]
