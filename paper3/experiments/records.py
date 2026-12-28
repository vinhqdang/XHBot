#!/usr/bin/env python3
"""Record-level tables for the paper 3 pilot (see DESIGN.md).

Ingestion and account filtering are those of paper2/experiments/build_io.py (default settings, campaign
match on). The output .npz holds integer indexes only, no ids or text:
  X [K,5], y [K]                     kept accounts (kept index = position)
  acc, rtu, item, reply              one row per tweet record of a kept account
                                     rtu: kept index, -1 (no retweet), -2 (retweeted author not kept)
                                     item: retweeted tweet index (global, as build_io), -1 if none
                                     reply: kept index or -1
  hoff, hidx                         hashtag CSR per record (global hashtag index)
  moff, midx                         mention CSR per record, kept accounts only; the one retweet-author
                                     mention of a retweet is already removed, as in build_io
  time                               posting time of each record, ms since epoch (nan if missing)
  n_items, n_tags                    index ranges used by build_io's unique codes
build_layers(rec, seed) rebuilds the five layers (src, tgt) with build_io's rules.
"""
import argparse
import json
import os
import resource
import sys
import time
from collections import Counter

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "paper2", "experiments")))
import build_io as B  # noqa: E402

MAX_ITEM, TOPK, CHUNK = 100, 50, 10000


def select(S, uids, items, tags, min_tweets=5, campaign_min=10, match=True):
    """Account filtering of build_io.main (campaign match on). Returns (rec, stats).
    match=False keeps every account with min_tweets tweets, without the hashtag filter."""
    N, R = len(uids), len(S.acc)
    acc, cls = B.nd(S.acc, np.int64), B.nd(S.cls, np.int8)
    tm, fol, fng, cre = (B.nd(S.time, np.float64), B.nd(S.fol, np.float64),
                         B.nd(S.fng, np.float64), B.nd(S.created, np.float64))
    rtu, rtt, rep = B.nd(S.rtu, np.int64), B.nd(S.rtt, np.int64), B.nd(S.reply, np.int64)
    men, men_off = B.nd(S.men, np.int64), B.nd(S.men_off, np.int64)
    hsh, hsh_off = B.nd(S.hsh, np.int64), B.nd(S.hsh_off, np.int64)
    del S

    has = np.zeros((N, 2), dtype=bool)
    has[acc, cls] = True
    ntw = np.bincount(acc, minlength=N)
    overlap = has.all(axis=1)
    author = has.any(axis=1)
    m1 = author & ~overlap
    m2 = m1 & (ntw >= min_tweets)

    # campaign match: a tag counts once per tweet
    rec_all = np.repeat(np.arange(R, dtype=np.int64), np.diff(hsh_off))
    NT = len(tags) + 1
    pk = np.unique(rec_all * NT + hsh) if rec_all.size else np.empty(0, np.int64)
    pr, ph = pk // NT, pk % NT
    n_bad, n_good = int((cls == B.CLS_BAD).sum()), int((cls == B.CLS_GOOD).sum())
    cnt_bad = np.bincount(ph[cls[pr] == B.CLS_BAD], minlength=NT)
    cnt_good = np.bincount(ph[cls[pr] == B.CLS_GOOD], minlength=NT)
    camp_tag = (cnt_bad >= campaign_min) & (cnt_bad / max(n_bad, 1) > cnt_good / max(n_good, 1))
    camp_tag[len(tags):] = False
    rec_camp = np.zeros(R, dtype=bool)
    rec_camp[pr[camp_tag[ph]]] = True
    acc_camp = np.zeros(N, dtype=bool)
    acc_camp[acc[rec_camp]] = True
    base = m2 & acc_camp if match else m2

    valid = np.isfinite(tm) & np.isfinite(fol) & np.isfinite(fng) & np.isfinite(cre)
    vidx = np.nonzero(valid)[0]
    order = vidx[np.lexsort((tm[vidx], acc[vidx]))]
    a_s = acc[order]
    last = np.ones(order.size, dtype=bool)
    last[:-1] = a_s[1:] != a_s[:-1]
    prof = np.full(N, -1, dtype=np.int64)
    prof[a_s[last]] = order[last]
    m3 = base & (prof >= 0)

    keep_nodes = np.nonzero(m3)[0]
    K = int(keep_nodes.size)
    newid = np.full(N, -1, dtype=np.int64)
    newid[keep_nodes] = np.arange(K, dtype=np.int64)
    y = has[keep_nodes, B.CLS_BAD].astype(np.int64)

    p = prof[keep_nodes]
    f, g, cr, tt = fol[p], fng[p], cre[p], tm[p]
    age = np.maximum(tt / B.MS_PER_DAY - cr, 0.0)
    X = np.column_stack([np.log1p(f), np.log1p(g), np.log((f + 1.0) / (g + 1.0)),
                         age, np.log1p(age)]).astype(np.float32)
    assert np.isfinite(X).all()

    # record table: records of kept accounts only
    sel = newid[acc] >= 0
    rs = int(sel.sum())
    rec_new = np.cumsum(sel) - 1                      # old record -> table row
    rtu_k = np.full(R, -1, dtype=np.int64)
    has_rtu = rtu >= 0
    rtu_k[has_rtu] = np.where(newid[rtu[has_rtu]] >= 0, newid[rtu[has_rtu]], -2)
    rep_k = np.where(rep >= 0, newid[np.maximum(rep, 0)], -1)

    rec_m = np.repeat(np.arange(R, dtype=np.int64), np.diff(men_off))
    drop = np.zeros(men.size, dtype=bool)          # first mention equal to the retweet author, per retweet
    mi = np.nonzero((rtu[rec_m] >= 0) & (men == rtu[rec_m]))[0] if rec_m.size else np.empty(0, np.int64)
    if mi.size:
        _, first = np.unique(rec_m[mi], return_index=True)
        drop[mi[first]] = True
    km = (~drop) & sel[rec_m] & (newid[men] >= 0) if men.size else np.zeros(0, bool)
    midx = newid[men[km]]
    mcount = np.bincount(rec_new[rec_m[km]], minlength=rs)
    moff = np.r_[0, np.cumsum(mcount)].astype(np.int64)

    rec_h = np.repeat(np.arange(R, dtype=np.int64), np.diff(hsh_off))
    kh = sel[rec_h] if rec_h.size else np.zeros(0, bool)
    hidx = hsh[kh]
    hcount = np.bincount(rec_new[rec_h[kh]], minlength=rs)
    hoff = np.r_[0, np.cumsum(hcount)].astype(np.int64)

    rec = {
        "X": X, "y": y,
        "acc": newid[acc[sel]], "rtu": rtu_k[sel], "item": rtt[sel], "reply": rep_k[sel],
        "hoff": hoff, "hidx": hidx.astype(np.int64), "moff": moff, "midx": midx.astype(np.int64),
        "n_items": np.int64(len(items)), "n_tags": np.int64(len(tags)),
        "time": tm[sel],
    }
    stats = {"K": K, "bot": int(y.sum()), "human": int(K - y.sum()), "records": rs,
             "mentions_removed_retweet_author": int(drop.sum())}
    return rec, stats


def amp_of(rec):
    """Retweets issued by each kept account (build_io's amp)."""
    K = len(rec["y"])
    is_rt = (rec["rtu"] != -1) | (rec["item"] >= 0)
    return np.bincount(rec["acc"][is_rt], minlength=K).astype(np.int64)


def build_layers(rec, seed):
    """The five layers (src, tgt) with build_io's rules: retweet, mention, reply, co_retweet, shared_hashtag."""
    K = len(rec["y"])
    acc, rtu, item, rep = rec["acc"], rec["rtu"], rec["item"], rec["reply"]
    R = acc.size
    s0 = (rtu >= 0) & (acc != rtu)
    L0 = B.dedupe_directed(acc[s0], rtu[s0], K)

    rec_m = np.repeat(np.arange(R, dtype=np.int64), np.diff(rec["moff"]))
    kr, tk = acc[rec_m], rec["midx"]
    s1 = kr != tk
    L1 = B.dedupe_directed(kr[s1], tk[s1], K)

    s2 = (rep >= 0) & (acc != rep)
    L2 = B.dedupe_directed(acc[s2], rep[s2], K)

    sc = item >= 0
    ac, ic = acc[sc], item[sc]
    if ac.size:
        ncr = int(rec["n_items"]) + 1
        u = np.unique(ac * ncr + ic)
        ac, ic = u // ncr, u % ncr
    lo, hi, _ = B.co_use(ac, ic, K, MAX_ITEM, TOPK, np.random.default_rng([seed, 3]), CHUNK)
    L3 = (lo, hi)

    rec_h = np.repeat(np.arange(R, dtype=np.int64), np.diff(rec["hoff"]))
    ah, ih = acc[rec_h], rec["hidx"]
    if ah.size:
        nh = int(rec["n_tags"]) + 1
        u = np.unique(ah * nh + ih)
        ah, ih = u // nh, u % nh
    lo, hi, _ = B.co_use(ah, ih, K, MAX_ITEM, TOPK, np.random.default_rng([seed, 4]), CHUNK)
    L4 = (lo, hi)
    return [L0, L1, L2, L3, L4]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bad", required=True)
    ap.add_argument("--good", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", help="reference build_io .npz: compare layers, X, y and amp exactly")
    ap.add_argument("--no-match", action="store_true", help="skip the campaign hashtag filter")
    args = ap.parse_args()
    t0 = time.time()
    st = Counter()
    S, uids, items, tags = B.ingest([(args.bad, B.CLS_BAD), (args.good, B.CLS_GOOD)], st, "user_tweet")
    t1 = time.time()
    rec, stats = select(S, uids, items, tags, match=not args.no_match)
    del S, uids
    t2 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **rec)
    out = {"stats": stats, "ingest_s": round(t1 - t0, 1), "select_s": round(t2 - t1, 1),
           "output": os.path.abspath(args.out)}
    if args.check:
        ref = np.load(args.check)
        layers = build_layers(rec, 0)
        t3 = time.time()
        src = np.concatenate([l[0] for l in layers]); tgt = np.concatenate([l[1] for l in layers])
        typ = np.concatenate([np.full(l[0].size, k) for k, l in enumerate(layers)])
        same = {}
        for k in range(5):
            m = ref["edge_type"] == k
            same[B.REL_NAMES[k]] = bool(np.array_equal(ref["edge_index"][0][m], layers[k][0]) and
                                        np.array_equal(ref["edge_index"][1][m], layers[k][1]))
        same["edge_index_and_type_all"] = bool(np.array_equal(ref["edge_index"], np.vstack([src, tgt])) and
                                               np.array_equal(ref["edge_type"], typ))
        same["X"] = bool(np.array_equal(ref["X"], rec["X"]))
        same["y"] = bool(np.array_equal(ref["y"], rec["y"]))
        same["amp"] = bool(np.array_equal(ref["amp"], amp_of(rec)))
        out["check_vs"] = os.path.abspath(args.check)
        out["check_equal"] = same
        out["check_all_equal"] = all(same.values())
        out["check_build_s"] = round(t3 - t2, 1)
    out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    json.dump(out, sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
