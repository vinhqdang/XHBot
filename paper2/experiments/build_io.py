#!/usr/bin/env python3
"""Build an information-operation population (.npz) from tweet-level JSON-lines files.

Input: two JSON-lines files, one per class. 'bad' = operation accounts (y=1),
'good' = genuine accounts (y=0). Each line is one tweet record. Tweet text is never read
into storage. List-valued fields arrive as strings and are parsed with ast.literal_eval.

Output .npz: X float32 [n,5], y int64 [n], edge_index int64 [2,m], edge_type int64 [m],
rel_names, amp int64 [n], feature_names. No user ids, tweet ids or text are stored.
A JSON summary is printed to stdout.
"""
import argparse
import ast
import datetime
import json
import math
import os
import resource
import sys
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp

REL_NAMES = ["retweet", "mention", "reply", "co_retweet", "shared_hashtag"]
FEATURE_NAMES = ["log1p_followers", "log1p_following", "log_follow_ratio",
                 "age_days", "log1p_age_days"]
CLS_BAD = 1   # operation accounts, y=1
CLS_GOOD = 0  # genuine accounts, y=0
NAN = float("nan")
EPOCH_ORD = datetime.date(1970, 1, 1).toordinal()
MS_PER_DAY = 86400000.0


# ---------------------------------------------------------------- field helpers
def norm_id(x):
    """Normalise an id-like JSON value to a non-empty string, or None."""
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return str(int(x)) if math.isfinite(x) and x.is_integer() else None
    if isinstance(x, str):
        s = x.strip()
        return s if s and s.lower() != "null" else None
    return None


def parse_list(x):
    """Return (items, ok). Parsed with ast.literal_eval only; never evaluated as code."""
    if x is None:
        return [], True
    if isinstance(x, list):
        return x, True
    if not isinstance(x, str):
        return [], False
    try:
        v = ast.literal_eval(x)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return [], False
    if isinstance(v, (list, tuple)):
        return list(v), True
    return [], False


def to_float(x):
    if x is None or isinstance(x, bool):
        return NAN
    try:
        v = float(x)
    except (TypeError, ValueError):
        return NAN
    return v if math.isfinite(v) else NAN


def to_created_days(x):
    """Account creation date (YYYY-MM-DD) as days since 1970-01-01, or NaN."""
    if not isinstance(x, str):
        return NAN
    try:
        d = datetime.date.fromisoformat(x.strip()[:10])
    except ValueError:
        return NAN
    return float(d.toordinal() - EPOCH_ORD)


def nd(buf, dtype):
    """Zero-copy numpy view of an array.array (empty-safe)."""
    if len(buf) == 0:
        return np.empty(0, dtype=dtype)
    return np.frombuffer(buf, dtype=dtype)


class Store:
    """Compact per-tweet storage (array.array, 8 bytes per number)."""

    def __init__(self):
        self.acc = array_q()
        self.cls = array_b()
        self.time = array_d()
        self.fol = array_d()
        self.fng = array_d()
        self.created = array_d()
        self.rtu = array_q()      # retweet author (account index) or -1
        self.rtt = array_q()      # retweeted tweet (item index) or -1
        self.reply = array_q()    # in_reply_to account index or -1
        self.men = array_q()
        self.men_off = array_q([0])
        self.hsh = array_q()
        self.hsh_off = array_q([0])


def array_q(init=None):
    from array import array
    return array("q", init or [])


def array_d(init=None):
    from array import array
    return array("d", init or [])


def array_b(init=None):
    from array import array
    return array("b", init or [])


# ---------------------------------------------------------------- ingestion
def ingest(paths, st, dedupe_key):
    """Stream both files. Returns (store, uids, items, tags)."""
    S = Store()
    uids, items, tags = {}, {}, {}
    seen = {CLS_BAD: set(), CLS_GOOD: set()}
    for path, cls in paths:
        name = "bad" if cls == CLS_BAD else "good"
        expected_good_flag = "0" if cls == CLS_BAD else "1"
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                st["lines_read_" + name] += 1
                try:
                    r = json.loads(line)
                except ValueError:
                    st["bad_json_" + name] += 1
                    continue
                if not isinstance(r, dict):
                    st["non_object_" + name] += 1
                    continue
                tid = norm_id(r.get("tweetid"))
                uid = norm_id(r.get("userid"))
                if tid is None or uid is None:
                    st["missing_id_" + name] += 1
                    continue
                dkey = tid if dedupe_key == "tweet" else uid + "\t" + tid
                if dkey in seen[cls]:
                    st["duplicate_tweet_" + name] += 1
                    continue
                seen[cls].add(dkey)

                flag = norm_id(r.get("good"))
                if flag not in ("0", "1"):
                    st["good_flag_unparsed_" + name] += 1
                elif flag != expected_good_flag:
                    st["good_flag_mismatch_" + name] += 1

                a = uids.setdefault(uid, len(uids))
                t = to_float(r.get("tweet_time"))
                if not math.isfinite(t):
                    st["tweet_time_missing_" + name] += 1
                f = to_float(r.get("follower_count"))
                g = to_float(r.get("following_count"))
                if f < 0:
                    f = NAN
                if g < 0:
                    g = NAN
                if not math.isfinite(f):
                    st["followers_invalid_" + name] += 1
                if not math.isfinite(g):
                    st["following_invalid_" + name] += 1
                c = to_created_days(r.get("account_creation_date"))
                if not math.isfinite(c):
                    st["creation_date_invalid_" + name] += 1

                S.acc.append(a)
                S.cls.append(cls)
                S.time.append(t)
                S.fol.append(f)
                S.fng.append(g)
                S.created.append(c)

                rtu_raw = norm_id(r.get("retweet_userid"))
                rtt_raw = norm_id(r.get("retweet_tweetid"))
                if (rtu_raw is None) != (rtt_raw is None):
                    st["retweet_fields_inconsistent_" + name] += 1
                S.rtu.append(uids.setdefault(rtu_raw, len(uids)) if rtu_raw else -1)
                S.rtt.append(items.setdefault(rtt_raw, len(items)) if rtt_raw else -1)

                rep_raw = norm_id(r.get("in_reply_to_userid"))
                S.reply.append(uids.setdefault(rep_raw, len(uids)) if rep_raw else -1)

                ml, ok = parse_list(r.get("user_mentions"))
                if not ok:
                    st["mentions_unparsed_" + name] += 1
                for m in ml:
                    mid = norm_id(m)
                    if mid is not None:
                        S.men.append(uids.setdefault(mid, len(uids)))
                S.men_off.append(len(S.men))

                hl, ok = parse_list(r.get("hashtags"))
                if not ok:
                    st["hashtags_unparsed_" + name] += 1
                for h in hl:
                    if isinstance(h, str):
                        hs = h.strip().lstrip("#").lower()
                        if hs:
                            S.hsh.append(tags.setdefault(hs, len(tags)))
                S.hsh_off.append(len(S.hsh))

    del seen
    return S, uids, items, tags


# ---------------------------------------------------------------- layer helpers
def dedupe_directed(s, t, K):
    if s.size == 0:
        return s.astype(np.int64), t.astype(np.int64)
    u = np.unique(s.astype(np.int64) * K + t.astype(np.int64))
    return u // K, u % K


def co_use(a, it, K, max_item, topk, rng, chunk):
    """Co-use layers (3-5). a: account (kept index), it: item id, unique pairs.
    Returns unordered pairs (lo<hi) after per-account top-k and symmetrisation, plus stats."""
    stats = Counter()
    empty = (np.empty(0, np.int64), np.empty(0, np.int64))
    if a.size == 0:
        return empty[0], empty[1], dict(stats)
    uitems, inv = np.unique(it, return_inverse=True)
    cnt = np.bincount(inv, minlength=uitems.size)
    stats["incidences"] = int(a.size)
    stats["items_total"] = int(uitems.size)
    stats["items_singleton"] = int((cnt < 2).sum())
    stats["items_too_popular"] = int((cnt > max_item).sum())
    ok = (cnt >= 2) & (cnt <= max_item)
    stats["items_kept"] = int(ok.sum())
    m = ok[inv]
    a = a[m]
    col_of = np.cumsum(ok) - 1
    col = col_of[inv[m]]
    n_ok = int(ok.sum())
    if n_ok == 0:
        return empty[0], empty[1], dict(stats)
    A = sp.csr_matrix((np.ones(a.size, np.float64), (a, col)), shape=(K, n_ok))
    AT = A.T.tocsr()
    lo_l, hi_l = [], []
    cand_directed = 0
    for r0 in range(0, K, chunk):
        r1 = min(K, r0 + chunk)
        block = A[r0:r1]
        if block.nnz == 0:
            continue
        C = (block @ AT).tocoo()
        row = C.row.astype(np.int64) + r0
        colg = C.col.astype(np.int64)
        w = C.data
        off = row != colg
        row, colg, w = row[off], colg[off], w[off]
        cand_directed += row.size
        if row.size == 0:
            continue
        key = rng.random(row.size)
        order = np.lexsort((key, -w, row))      # row, then strongest, then seeded tie-break
        row, colg = row[order], colg[order]
        newg = np.ones(row.size, dtype=bool)
        newg[1:] = row[1:] != row[:-1]
        starts = np.maximum.accumulate(np.where(newg, np.arange(row.size), 0))
        rank = np.arange(row.size) - starts
        sel = rank < topk
        r_s, c_s = row[sel], colg[sel]
        lo_l.append(np.minimum(r_s, c_s))
        hi_l.append(np.maximum(r_s, c_s))
    stats["candidate_pairs_cooccurring"] = int(cand_directed // 2)
    if not lo_l:
        return empty[0], empty[1], dict(stats)
    lo = np.concatenate(lo_l)
    hi = np.concatenate(hi_l)
    u = np.unique(lo * K + hi)
    stats["pairs_after_topk_symmetrised"] = int(u.size)
    return u // K, u % K, dict(stats)


def edge_stats(src, tgt, y, K):
    ties = int(src.size)
    ys, yt = y[src] == 1, y[tgt] == 1
    bb = int(np.sum(ys & yt))
    hh = int(np.sum(~ys & ~yt))
    bh = ties - bb - hh
    deg = np.bincount(src, minlength=K) + np.bincount(tgt, minlength=K)
    bot, hum = y == 1, y == 0
    out = {
        "ties": ties,
        "bot_bot": bb,
        "bot_human": bh,
        "human_human": hh,
        "isolated_share_bot": float((deg[bot] == 0).mean()) if bot.any() else None,
        "isolated_share_human": float((deg[hum] == 0).mean()) if hum.any() else None,
        "median_degree_bot": float(np.median(deg[bot])) if bot.any() else None,
        "median_degree_human": float(np.median(deg[hum])) if hum.any() else None,
    }
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bad", required=True, help="JSON-lines, operation accounts (y=1)")
    ap.add_argument("--good", required=True, help="JSON-lines, genuine accounts (y=0)")
    ap.add_argument("--out", required=True, help="output .npz path")
    ap.add_argument("--min-tweets", type=int, default=5)
    ap.add_argument("--max-item", type=int, default=100)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dedupe-key", choices=["tweet", "user_tweet"], default="user_tweet",
                    help="'user_tweet' (default): (userid, tweetid); 'tweet': tweetid alone")
    ap.add_argument("--no-match", action="store_true",
                    help="disable matched controls (campaign-hashtag selection)")
    ap.add_argument("--campaign-min", type=int, default=10,
                    help="min operation tweets carrying a campaign hashtag")
    ap.add_argument("--chunk", type=int, default=10000, help="rows per block in co-use products")
    args = ap.parse_args()
    wall0 = time.time()

    st = Counter()
    S, uids, items, tags = ingest(
        [(args.bad, CLS_BAD), (args.good, CLS_GOOD)], st, args.dedupe_key)
    N = len(uids)
    R = len(S.acc)
    st["records_after_tweet_dedup"] = R
    st["n_items_retweeted"] = len(items)
    st["n_hashtags"] = len(tags)
    st["n_account_ids_incl_mentions"] = N

    acc = nd(S.acc, np.int64)
    cls = nd(S.cls, np.int8)
    tm = nd(S.time, np.float64)
    fol = nd(S.fol, np.float64)
    fng = nd(S.fng, np.float64)
    cre = nd(S.created, np.float64)
    rtu = nd(S.rtu, np.int64)
    rtt = nd(S.rtt, np.int64)
    rep = nd(S.reply, np.int64)
    men = nd(S.men, np.int64)
    men_off = nd(S.men_off, np.int64)
    hsh = nd(S.hsh, np.int64)
    hsh_off = nd(S.hsh_off, np.int64)
    del S

    # ---- account-level filtering
    has = np.zeros((N, 2), dtype=bool)          # has[:, CLS_BAD], has[:, CLS_GOOD]
    has[acc, cls] = True
    ntw = np.bincount(acc, minlength=N)
    overlap = has.all(axis=1)                    # same userid in both files: class ambiguous
    author = has.any(axis=1)

    def counts(mask):
        return {"bot": int((mask & has[:, CLS_BAD]).sum()),
                "human": int((mask & has[:, CLS_GOOD] & ~overlap).sum())}

    filt = {}
    before_mask = author
    filt["accounts_before_filter"] = {"bot": int((before_mask & has[:, CLS_BAD]).sum()),
                                      "human": int((before_mask & has[:, CLS_GOOD]).sum())}
    filt["accounts_with_both_class_ids_dropped"] = int((author & overlap).sum())
    m1 = author & ~overlap
    filt["after_drop_both_class_ids"] = counts(m1)
    m2 = m1 & (ntw >= args.min_tweets)
    filt["after_min_tweets"] = counts(m2)
    filt["dropped_below_min_tweets"] = {"bot": int((m1 & ~m2 & has[:, CLS_BAD]).sum()),
                                        "human": int((m1 & ~m2 & has[:, CLS_GOOD]).sum())}

    camp_info = {"enabled": not args.no_match}
    if not args.no_match:
        # per-record unique hashtag ids (a tag counts once per tweet)
        rec_all = np.repeat(np.arange(R, dtype=np.int64), np.diff(hsh_off))
        NT = len(tags) + 1
        pk = np.unique(rec_all * NT + hsh) if rec_all.size else np.empty(0, np.int64)
        pr, ph = pk // NT, pk % NT
        n_bad = int((cls == CLS_BAD).sum())
        n_good = int((cls == CLS_GOOD).sum())
        cnt_bad = np.bincount(ph[cls[pr] == CLS_BAD], minlength=NT)
        cnt_good = np.bincount(ph[cls[pr] == CLS_GOOD], minlength=NT)
        rate_bad = cnt_bad / max(n_bad, 1)
        rate_good = cnt_good / max(n_good, 1)
        camp_tag = (cnt_bad >= args.campaign_min) & (rate_bad > rate_good)
        camp_tag[len(tags):] = False
        rec_camp = np.zeros(R, dtype=bool)
        rec_camp[pr[camp_tag[ph]]] = True
        acc_camp = np.zeros(N, dtype=bool)
        acc_camp[acc[rec_camp]] = True
        m2c = m2 & acc_camp
        filt["after_campaign_match"] = counts(m2c)
        filt["dropped_no_campaign_tag"] = {"bot": int((m2 & ~m2c & has[:, CLS_BAD]).sum()),
                                           "human": int((m2 & ~m2c & has[:, CLS_GOOD]).sum())}
        inv_tags = {v: k for k, v in tags.items()}
        camp_info.update({
            "campaign_min_operation_tweets": args.campaign_min,
            "n_campaign_tags": int(camp_tag.sum()),
            "campaign_tags": sorted(inv_tags[i] for i in np.nonzero(camp_tag)[0]),
            "tweets_with_campaign_tag": {"bot": int(rec_camp[cls == CLS_BAD].sum()),
                                         "human": int(rec_camp[cls == CLS_GOOD].sum())},
            "operation_tweets": n_bad, "genuine_tweets": n_good,
        })
        base = m2c
    else:
        base = m2

    valid = np.isfinite(tm) & np.isfinite(fol) & np.isfinite(fng) & np.isfinite(cre)
    vidx = np.nonzero(valid)[0]
    order = vidx[np.lexsort((tm[vidx], acc[vidx]))]
    a_s = acc[order]
    last = np.ones(order.size, dtype=bool)
    last[:-1] = a_s[1:] != a_s[:-1]
    prof = np.full(N, -1, dtype=np.int64)
    prof[a_s[last]] = order[last]

    t2 = np.where(np.isfinite(tm), tm, -np.inf)
    order2 = np.lexsort((t2, acc))
    a2 = acc[order2]
    lastall = np.ones(order2.size, dtype=bool)
    lastall[:-1] = a2[1:] != a2[:-1]
    latest = np.full(N, -1, dtype=np.int64)
    latest[a2[lastall]] = order2[lastall]
    fallback_mask = base & (latest >= 0)
    filt["latest_tweet_profile_invalid_fallback"] = int((fallback_mask & ~valid[np.maximum(latest, 0)]).sum())

    m3 = base & (prof >= 0)
    filt["dropped_no_valid_profile"] = {"bot": int((base & ~m3 & has[:, CLS_BAD]).sum()),
                                        "human": int((base & ~m3 & has[:, CLS_GOOD]).sum())}
    filt["accounts_after"] = counts(m3)

    keep_nodes = np.nonzero(m3)[0]
    K = int(keep_nodes.size)
    newid = np.full(N, -1, dtype=np.int64)
    newid[keep_nodes] = np.arange(K, dtype=np.int64)
    y = has[keep_nodes, CLS_BAD].astype(np.int64)

    def remap(ids):
        out = np.full(ids.shape, -1, dtype=np.int64)
        msk = ids >= 0
        out[msk] = newid[ids[msk]]
        return out

    ka = remap(acc)   # kept index of each record's author, -1 if dropped
    rtu_k = remap(rtu)
    rep_k = remap(rep)

    # ---- attributes (profile from latest valid tweet)
    p = prof[keep_nodes]
    f = fol[p]
    g = fng[p]
    cr = cre[p]
    tt = tm[p]
    age = tt / MS_PER_DAY - cr
    neg_age = int((age < 0).sum())
    age = np.maximum(age, 0.0)
    X = np.column_stack([np.log1p(f), np.log1p(g), np.log((f + 1.0) / (g + 1.0)),
                         age, np.log1p(age)]).astype(np.float32)
    assert np.isfinite(X).all()

    # ---- amplification: retweets issued by each kept account in the window
    is_rt = (rtu >= 0) | (rtt >= 0)
    amp = np.bincount(ka[(ka >= 0) & is_rt], minlength=K).astype(np.int64)
    rt_exactly_one = int(((rtu >= 0) != (rtt >= 0)).sum())
    filt["retweet_records_with_only_one_retweet_field"] = rt_exactly_one

    layers = []
    edges_src, edges_tgt, edges_typ = [], [], []

    def add_layer(idx, src, tgt, extra):
        s = edge_stats(src, tgt, y, K) if K else {}
        s = {"layer": idx, "name": REL_NAMES[idx], **extra, **s}
        layers.append(s)
        edges_src.append(src)
        edges_tgt.append(tgt)
        edges_typ.append(np.full(src.size, idx, dtype=np.int64))

    # layer 0: retweet, retweeter -> author
    m0 = (ka >= 0) & (rtu_k >= 0)
    self0 = m0 & (ka == rtu_k)
    sel0 = m0 & ~self0
    s0, t0 = dedupe_directed(ka[sel0], rtu_k[sel0], K)
    add_layer(0, s0, t0, {"raw_candidates": int(sel0.sum()), "self_pairs_removed": int(self0.sum())})

    # layer 1: mention, tweet author -> mentioned account
    cnt_m = np.diff(men_off)
    rec_m = np.repeat(np.arange(R, dtype=np.int64), cnt_m)
    rtu_m = rtu[rec_m] if rec_m.size else np.empty(0, np.int64)
    match = (rtu_m >= 0) & (men == rtu_m)
    mi = np.nonzero(match)[0]
    drop = np.zeros(men.size, dtype=bool)
    if mi.size:
        _, first = np.unique(rec_m[mi], return_index=True)
        drop[mi[first]] = True          # exactly one mention per retweet is the author mention
    kr = ka[rec_m] if rec_m.size else np.empty(0, np.int64)
    tk = remap(men)
    m1s = (~drop) & (kr >= 0) & (tk >= 0)
    self1 = m1s & (kr == tk)
    sel1 = m1s & ~self1
    s1, t1 = dedupe_directed(kr[sel1], tk[sel1], K)
    add_layer(1, s1, t1, {"raw_candidates": int(sel1.sum()),
                          "self_pairs_removed": int(self1.sum()),
                          "retweet_author_mentions_removed": int(drop.sum())})
    del rec_m, rtu_m, match, mi, drop, kr, tk, m1s, self1, sel1

    # layer 2: reply, replier -> replied-to account
    m2r = (ka >= 0) & (rep_k >= 0)
    self2 = m2r & (ka == rep_k)
    sel2 = m2r & ~self2
    s2, t2_ = dedupe_directed(ka[sel2], rep_k[sel2], K)
    add_layer(2, s2, t2_, {"raw_candidates": int(sel2.sum()), "self_pairs_removed": int(self2.sum())})

    # layers 3-5: co-use over unordered pairs, per-account top-k, symmetrised
    # co-retweet: same retweet_tweetid
    selc = (ka >= 0) & (rtt >= 0)
    ac = ka[selc]
    ic = rtt[selc]
    if ac.size:
        ncr = len(items) + 1
        u = np.unique(ac * ncr + ic)
        ac, ic = u // ncr, u % ncr
    lo, hi, stt = co_use(ac, ic, K, args.max_item, args.topk, np.random.default_rng([args.seed, 3]), args.chunk)
    add_layer(3, lo, hi, {"stats": stt})

    # shared hashtag (lowercased)
    rec_h = np.repeat(np.arange(R, dtype=np.int64), np.diff(hsh_off))
    sel_h = ka[rec_h] >= 0 if rec_h.size else np.zeros(0, bool)
    ah = ka[rec_h][sel_h] if rec_h.size else np.empty(0, np.int64)
    ih = hsh[sel_h] if rec_h.size else np.empty(0, np.int64)
    if ah.size:
        nh = len(tags) + 1
        u = np.unique(ah * nh + ih)
        ah, ih = u // nh, u % nh
    del rec_h, sel_h
    lo, hi, stt = co_use(ah, ih, K, args.max_item, args.topk, np.random.default_rng([args.seed, 4]), args.chunk)
    add_layer(4, lo, hi, {"stats": stt})


    src_all = np.concatenate(edges_src).astype(np.int64) if edges_src else np.empty(0, np.int64)
    tgt_all = np.concatenate(edges_tgt).astype(np.int64) if edges_tgt else np.empty(0, np.int64)
    typ_all = np.concatenate(edges_typ).astype(np.int64) if edges_typ else np.empty(0, np.int64)

    # ---- checks
    assert src_all.size == tgt_all.size == typ_all.size
    assert (src_all != tgt_all).all(), "self loop found"
    if src_all.size:
        assert src_all.min() >= 0 and tgt_all.min() >= 0
        assert src_all.max() < K and tgt_all.max() < K

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(
        args.out,
        X=X,
        y=y,
        edge_index=np.vstack([src_all, tgt_all]).astype(np.int64),
        edge_type=typ_all,
        rel_names=np.array(REL_NAMES),
        amp=amp,
        feature_names=np.array(FEATURE_NAMES),
    )

    summary = {
        "args": {"min_tweets": args.min_tweets, "max_item": args.max_item,
                 "topk": args.topk, "seed": args.seed, "dedupe_key": args.dedupe_key,
                 "match": not args.no_match, "campaign_min": args.campaign_min},
        "ingest": dict(sorted(st.items())),
        "filtering": filt,
        "matching": camp_info,
        "shared_hashtag_conditioned_on_campaign_selection": not args.no_match,
        "nodes": {"K": K, "bot": int((y == 1).sum()), "human": int((y == 0).sum())},
        "attribute_notes": {"age_negative_clipped_to_zero": neg_age},
        "layers": layers,
        "edges_total_stored": int(src_all.size),
        "amp_totals": {"bot": int(amp[y == 1].sum()), "human": int(amp[y == 0].sum())},
        "X_shape": list(X.shape),
        "runtime_s": round(time.time() - wall0, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "output": os.path.abspath(args.out),
    }
    json.dump(summary, sys.stdout, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
