"""Experiment runner for DESIGN.md (stages e1, e2, e3, e4, predictors; Amendments 1-2).

Every finished run is appended to <out stem>.jsonl; a rerun skips keys already present.
The aggregate over all records in that file is written to --out (json) at the end.

Examples:
  python run_relations.py --data mgtab.npz --out results/mgtab.json --name mgtab --stage e1
  python run_relations.py --data mgtab.npz --out results/diag.json --stage e1 --models mlp,gcn,sage \
      --rel-sets all,0+1 --raw
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import multiprocessing as mp
import resource
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import models as M  # noqa: E402

DEFAULT_THEORY = os.path.join(os.path.dirname(HERE), "theory")
GATED_SEEDS = 5          # edge-gated models use seeds 0-4 (DESIGN.md)
THETA_GRID = 10000
STAGE_MODELS = {
    "e1": ["mlp", "gcn", "sage", "dir", "oracle"],
    "e2": ["csna", "cw", "cw_open", "remibot"],
    "e3": ["multi"],
    "e4": ["mlp", "sage", "multi"],
    "purge": ["purge_gcn", "purge_sage"],
    "e5": ["mlp", "e5_gcn_full", "e5_gcn_s10", "e5_sage_full", "e5_sage_s10"],
    "predictors": [],
}
_G = {}   # per-process state (data, criterion module, calibrated-r cache)


# ----------------------------------------------------------------------------- criterion

def load_mgtab(theory_dir):
    if theory_dir not in sys.path:
        sys.path.insert(0, theory_dir)
    import mgtab  # existing criterion code
    return mgtab


def crit(rho, eta, D, r):
    """Criterion ratio of mgtab.snr_ratio with eta supplied explicitly (eta = c*rho recovers it)."""
    if r == 0 or D <= 0:
        return float("nan")
    lam = abs(1.0 - rho - eta)
    den = math.sqrt((1.0 + rho * (1.0 - rho) * r * r) / D) + math.sqrt((1.0 + eta * (1.0 - eta) * r * r) / D)
    return lam * r / den / (r / 2.0)


def theta_star(rho, eta, D, r, grid=THETA_GRID):
    """Largest theta in (0,1] whose pruned criterion ratio (Proposition prop:deff, measured eta) reaches 1.
    Returns None if no grid point qualifies."""
    if not all(np.isfinite([rho, eta, D, r])) or D <= 0 or r <= 0:
        return None
    th = np.arange(1, grid + 1) / grid
    rho_e = rho * th / (rho * th + 1.0 - rho)
    eta_e = eta * th / (eta * th + 1.0 - eta)
    DB = D * ((1 - rho) + rho * th) ** 2 / ((1 - rho) + rho * th ** 2)
    DH = D * ((1 - eta) + eta * th) ** 2 / ((1 - eta) + eta * th ** 2)
    lam = np.abs(1.0 - rho_e - eta_e)
    den = np.sqrt((1 + rho_e * (1 - rho_e) * r * r) / DB) + np.sqrt((1 + eta_e * (1 - eta_e) * r * r) / DH)
    ratio = lam * r / den / (r / 2.0)
    ok = np.where(ratio >= 1.0)[0]
    return float(th[ok.max()]) if len(ok) else None


def predictor_row(data, split, rel, seed, r_cache, mg):
    """Predictors for one relation and one seed, from training labels only (plus label-free degrees)."""
    y = data["y"]
    n = len(y)
    ei, et = data["edge_index"], data["edge_type"]
    tr = split[0]
    trm = np.zeros(n, bool)
    trm[tr] = True
    bot, hum = y == 1, y == 0
    c = float((trm & bot).sum() / max((trm & hum).sum(), 1))

    fa, fb = M.undirected_pairs(ei, et == rel, n)
    deg_full = np.bincount(fa, minlength=n) + np.bincount(fb, minlength=n)
    sel_b = trm & bot & (deg_full > 0)
    D = float(np.median(deg_full[sel_b])) if sel_b.any() else float("nan")

    # training subgraph: both endpoints in the training set
    keep = trm[fa] & trm[fb]
    ta, tb = fa[keep], fb[keep]
    m = len(ta)
    deg = np.bincount(ta, minlength=n) + np.bincount(tb, minlength=n)
    cross_e = (y[ta] != y[tb]).astype(np.float64)
    cross_n = np.bincount(ta, weights=cross_e, minlength=n) + np.bincount(tb, weights=cross_e, minlength=n)
    ratio = np.divide(cross_n, deg, out=np.full(n, np.nan), where=deg > 0)
    b_ok, h_ok = trm & bot & (deg > 0), trm & hum & (deg > 0)
    rho = float(np.mean(ratio[b_ok])) if b_ok.any() else float("nan")
    eta = float(np.mean(ratio[h_ok])) if h_ok.any() else float("nan")

    h_edge = float((y[ta] == y[tb]).mean()) if m else float("nan")
    s2 = sum((deg[trm & (y == k)].sum() / (2.0 * m)) ** 2 for k in (0, 1)) if m else float("nan")
    h_adj = (h_edge - s2) / (1.0 - s2) if m else float("nan")
    # per-class homophily on directed training entries: share of same-class endpoints at bots / humans
    src = np.r_[ta, tb]
    dst = np.r_[tb, ta]
    same = y[src] == y[dst]
    h_bot = float(same[y[dst] == 1].mean()) if (y[dst] == 1).any() else float("nan")
    h_hum = float(same[y[dst] == 0].mean()) if (y[dst] == 0).any() else float("nan")
    # label informativeness: LI = 2 - H(joint endpoint labels) / H(degree-weighted label distribution)
    joint = np.zeros((2, 2))
    np.add.at(joint, (y[src], y[dst]), 1.0)
    H_j = M.entropy(joint.ravel() / max(joint.sum(), 1.0))
    H_m = M.entropy(np.bincount(y[src], minlength=2) / max(len(src), 1))
    LI = 2.0 - H_j / H_m if H_m > 0 else float("nan")

    if seed not in r_cache:
        r_cache[seed] = mg.calibrated_r(data["X"][tr], y[tr], seed=seed)
    r, err = r_cache[seed]

    out = dict(c=c, rho=rho, eta=eta, eta_model=c * rho, D=D, r_cal=float(r), calib_err=float(err),
               n_train_edges=int(m), n_full_edges=int(len(fa)),
               h_edge=h_edge, h_adj=float(h_adj), h_bot=h_bot, h_hum=h_hum, LI=float(LI))
    if all(np.isfinite([rho, eta, D, r])):
        out["crit_meas"] = crit(rho, eta, D, r)
        out["crit_model"] = crit(rho, c * rho, D, r)
        out["theta_star"] = theta_star(rho, eta, D, r)
    else:
        out.update(crit_meas=float("nan"), crit_model=float("nan"), theta_star=None)
    return out


def edge_stats(data, split, recv, send, w):
    """Achieved theta (bot receivers, all edges) and edge AUC (same- vs cross-class) on two edge sets:
    test-test (both endpoints test) and at-least-one-test. Entries are symmetrised by averaging both directions."""
    y = data["y"]
    n = len(y)
    te = np.zeros(n, bool)
    te[split[2]] = True
    nonself = recv != send
    a = np.minimum(recv, send)[nonself]
    b = np.maximum(recv, send)[nonself]
    uniq, inv = np.unique(a * n + b, return_inverse=True)
    wm = np.bincount(inv, weights=w[nonself]) / np.bincount(inv)
    ua, ub = uniq // n, uniq % n
    same = (y[ua] == y[ub]).astype(int)

    def auc(sel):
        if sel.sum() == 0 or same[sel].sum() in (0, sel.sum()):
            return float("nan")
        return float(roc_auc_score(same[sel], wm[sel]))

    tt = te[ua] & te[ub]
    anyt = te[ua] | te[ub]
    rb = (y[recv] == 1) & nonself
    cross = y[recv] != y[send]
    w_cross = float(w[rb & cross].mean()) if (rb & cross).any() else float("nan")
    w_same = float(w[rb & ~cross].mean()) if (rb & ~cross).any() else float("nan")
    return dict(theta_achieved=w_cross / w_same, w_cross_bot=w_cross, w_same_bot=w_same,
                edge_auc_tt=auc(tt), edge_auc_any=auc(anyt), n_edges_tt=int(tt.sum()), n_edges_any=int(anyt.sum()))


def e4_metrics(p_va, y_va, p_te, y_te, amp_te, qs=(0.01, 0.05)):
    """Thresholds set at a false-positive rate on validation genuine accounts; metrics on test accounts."""
    gen = np.sort(p_va[y_va == 0])[::-1]
    out = {}
    op, gn = y_te == 1, y_te == 0
    for q in qs:
        k = int(np.floor(q * len(gen)))
        t = float(gen[k]) if k < len(gen) else -np.inf
        flag = p_te > t
        out[str(q)] = dict(
            threshold=t,
            val_fpr_realised=float((gen > t).mean()),
            test_fpr=float(flag[gn].mean()) if gn.any() else float("nan"),
            recall=float(flag[op].mean()) if op.any() else float("nan"),
            op_retweets_removed=float(amp_te[flag & op].sum() / amp_te[op].sum()) if amp_te[op].sum() > 0 else float("nan"),
            genuine_retweets_lost=float(amp_te[flag & gn].sum() / amp_te[gn].sum()) if amp_te[gn].sum() > 0 else float("nan"),
        )
    return out


# ----------------------------------------------------------------------------- jobs

def _init(data_path, theory_dir, device="cpu"):
    import torch
    if device == "cpu":
        torch.set_num_threads(1)
    _G["data"] = M.load_population(data_path)
    _G["mg"] = load_mgtab(theory_dir) if theory_dir else None
    _G["r_cache"] = {}
    _G["device"] = device


def _peak_rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _peak_gpu_mb():
    import torch
    if _G.get("device", "cpu").startswith("cuda") and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    return None


def stage1_path(cache_dir, r, seed):
    return os.path.join(cache_dir, f"stage1_r{r}_s{seed}.npz")


def run_stage1(args):
    """Stage one of purge: sage on the relation with the seed's split; probabilities for all nodes.
    Cached on disk so purge_gcn and purge_sage share it."""
    r, seed, cache_dir = args
    path = stage1_path(cache_dir, r, seed)
    if os.path.exists(path):
        return path
    data = _G["data"]
    split = M.make_split(data["y"], seed)
    res = M.train("sage", data, split, seed, rels=[r], device=_G["device"])
    tmp = path + ".tmp.npz"
    np.savez(tmp, prob=res["prob_all"])
    os.replace(tmp, path)
    return path


def run_purge(job, rec):
    """Confident-disagreement pruning (DESIGN.md Amendment 3). Drop an undirected edge of the relation when
    both endpoints have max-probability > t and predicted classes differ (predictions for ALL nodes, from
    stage one). For each t, retrain the base model on kept edges; t is chosen by validation macro-F1 only;
    test metrics are recorded for the selected t only. True labels are used only for the after-the-fact theta."""
    data = _G["data"]
    r, seed, raw = job["rels"][0], job["seed"], job["raw"]
    base = "gcn" if job["model"] == "purge_gcn" else "sage"
    prob = np.load(stage1_path(job["cache_dir"], r, seed))["prob"]
    dev = _G["device"]
    pred = (prob > 0.5).astype(np.int64)
    conf = np.maximum(prob, 1.0 - prob)
    y = data["y"]
    n = len(y)
    ei, et = data["edge_index"], data["edge_type"]
    split = M.make_split(y, seed)
    mask_r = et == r
    pa, pb = M.undirected_pairs(ei, mask_r, n)
    all_codes = pa * n + pb
    # directed receivers for theta: both orientations of every pair
    recv_t, send_t = np.r_[pa, pb], np.r_[pb, pa]
    code_t = np.minimum(recv_t, send_t) * n + np.maximum(recv_t, send_t)
    rb = y[recv_t] == 1
    cross_t = y[recv_t] != y[send_t]
    ent_idx = np.where(mask_r & (ei[0] != ei[1]))[0]
    s_, t_ = ei[0][ent_idx], ei[1][ent_idx]
    per = []
    best = None
    for t in M.PURGE_THRESHOLDS:
        drop_e = (conf[s_] > t) & (conf[t_] > t) & (pred[s_] != pred[t_])
        dropped_codes = np.unique(np.minimum(s_, t_)[drop_e] * n + np.maximum(s_, t_)[drop_e])
        keep_all = np.ones(len(et), bool)
        keep_all[ent_idx[drop_e]] = False
        data2 = dict(data)
        data2["edge_index"] = ei[:, keep_all]
        data2["edge_type"] = et[keep_all]
        res = M.train(base, data2, split, seed, rels=[r], raw=raw, device=dev)
        dropped_t = np.isin(code_t, dropped_codes)
        kept = ~dropped_t
        frac = float(len(dropped_codes) / max(len(all_codes), 1))
        cr_k = np.mean(kept[rb & cross_t]) if (rb & cross_t).any() else np.nan
        sm_k = np.mean(kept[rb & ~cross_t]) if (rb & ~cross_t).any() else np.nan
        theta = float(cr_k / sm_k) if sm_k and np.isfinite(sm_k) else float("nan")
        per.append(dict(t=t, val_macro_f1=res["val_macro_f1"], frac_removed=frac, theta=theta))
        if best is None or res["val_macro_f1"] > best[0]["val_macro_f1"]:
            best = (per[-1], res)
    sel, res = best
    rec.update(selected_t=sel["t"], frac_removed=sel["frac_removed"], theta=sel["theta"],
               per_threshold=per, val_macro_f1_selected=sel["val_macro_f1"])
    for k in ("test_macro_f1", "test_bal_acc", "test_ap", "test_acc", "test_bot_f1", "best_epoch"):
        rec[k] = res[k]


E5_KS = (0.0, 0.5, 1.0, 2.0, 4.0)


def e5_inject(data, rel, test_idx, k, seed):
    """Test-time evasion (Amendment 5). Each TEST bot gains m = max(1, round(k*deg)) symmetric ties to genuine
    accounts drawn from the bot's own fixed permutation of genuine non-neighbours, so the draws are nested
    across k. Returns a copy of `data` with the ties added to relation `rel` (clean data is never modified)."""
    y = data["y"]
    n = len(y)
    ei, et = data["edge_index"], data["edge_type"]
    pa, pb = M.undirected_pairs(ei, et == rel, n)
    deg = np.bincount(pa, minlength=n) + np.bincount(pb, minlength=n)
    genuine = np.where(y == 0)[0]
    add_a, add_b = [], []
    for bot in test_idx[y[test_idx] == 1]:
        nb = np.zeros(n, bool)
        nb[pb[pa == bot]] = True
        nb[pa[pb == bot]] = True
        cand = genuine[~nb[genuine]]
        perm = np.random.default_rng([seed, 99991, int(bot)]).permutation(cand)
        m = 0 if k == 0 else min(max(1, int(round(k * deg[bot]))), len(perm))
        add_a += [int(bot)] * m
        add_b += [int(g) for g in perm[:m]]
    a = np.asarray(add_a, dtype=np.int64)
    b = np.asarray(add_b, dtype=np.int64)
    out = dict(data)
    out["edge_index"] = np.concatenate([ei, np.stack([a, b]).reshape(2, -1)], axis=1)
    out["edge_type"] = np.concatenate([et, np.full(len(a), rel, dtype=np.int64)])
    return out, set(zip(a.tolist(), b.tolist()))


def run_e5(job, rec):
    """E5 (DESIGN.md Amendment 5): train on the clean graph, then evaluate the same weights under test-time ties.
    Records macro-F1, bot F1, bot recall and human FPR on test nodes for each k. MLP must be identical for all k."""
    data = _G["data"]
    model_name, seed, rel = job["model"], job["seed"], job["rels"][0]
    split = M.make_split(data["y"], seed)
    dev = _G["device"]
    model, X, diag = M.train_e5(model_name, data, split, seed, rel, device=dev)
    te = split[2]
    y = data["y"]
    is_bot = y[te] == 1
    per_k, logits_k, added = {}, {}, {}
    for k in E5_KS:
        if k == 0:
            data_k, pairs = data, set()
        else:
            data_k, pairs = e5_inject(data, rel, te, k, seed)
        added[k] = pairs
        logits = M.e5_eval_logits(model_name, model, X, data_k, rel, seed, dev).cpu().numpy()
        logits_k[k] = logits
        pred = logits.argmax(1)[te]
        yt = y[te]
        per_k[str(k)] = dict(
            test_macro_f1=float(f1_score(yt, pred, average="macro")),
            bot_f1=float(f1_score(yt, pred, pos_label=1)),
            bot_recall=float((pred[is_bot] == 1).mean()),
            human_fpr=float((pred[~is_bot] == 1).mean()),
            n_injected=len(pairs))
    # nested: the ties at smaller k are contained in those at larger k
    ks = list(E5_KS)
    for lo, hi in zip(ks[:-1], ks[1:]):
        assert added[lo] <= added[hi], "injected ties are not nested across k"
    if model_name == "mlp":
        for k in E5_KS[1:]:
            assert np.array_equal(logits_k[k], logits_k[0.0]), "mlp output changed with injected ties"
    rec.update(test_macro_f1=per_k["0.0"]["test_macro_f1"], e5=per_k, val_macro_f1=diag["val_macro_f1"],
               best_epoch=diag["best_epoch"], rel_name=data["rel_names"][rel])


def run_job(job):
    t0 = time.time()
    data = _G["data"]
    model, seed, rels, stage, raw = job["model"], job["seed"], job["rels"], job["stage"], job["raw"]
    rec = dict(key=job["key"], stage=stage, model=model, rel_idx=rels,
               rels=[data["rel_names"][r] for r in rels], seed=seed, raw=raw)
    if job.get("labels"):
        rec["labels"] = job["labels"]
    split = M.make_split(data["y"], seed)
    dev = _G.get("device", "cpu")
    if _G.get("device", "cpu").startswith("cuda"):
        import torch
        torch.cuda.reset_peak_memory_stats()
    rec["device"] = dev
    if model == "predictors":
        rec.update(predictor_row(data, split, rels[0], seed, _G["r_cache"], _G["mg"]))
    elif stage == "e5":
        run_e5(job, rec)
    elif model.startswith("purge_"):
        run_purge(job, rec)
    else:
        res = M.train(model, data, split, seed, rels=rels, raw=raw, device=dev)
        for k in ("test_macro_f1", "test_bal_acc", "test_ap", "test_acc", "test_bot_f1",
                  "val_macro_f1", "best_epoch"):
            rec[k] = res[k]
        if model in M.EDGE_MODELS:
            rec.update(edge_stats(data, split, res["edge_recv"], res["edge_send"], res["edge_w"]))
        if stage == "e4":
            if data["amp"] is None:
                raise RuntimeError("stage e4 needs an amp array")
            te, va = split[2], split[1]
            rec["e4"] = e4_metrics(res["val_prob"], data["y"][va], res["test_prob"], data["y"][te], data["amp"][te])
            rec["val_prob"] = np.round(res["val_prob"], 6).tolist()
            rec["test_prob"] = np.round(res["test_prob"], 6).tolist()
    rec["seconds"] = round(time.time() - t0, 2)
    rec["peak_rss_mb"] = _peak_rss_mb()
    rec["peak_gpu_mb"] = _peak_gpu_mb()
    return rec


def _key(stage, model, rels, seed, raw):
    rk = "none" if not rels else "+".join(str(r) for r in rels)
    return f"{stage}|{model}|{rk}|{seed}" + ("|raw" if raw else "")


def e3_subsets(rows, rel_ids):
    """Subsets: all relations, and top-k (k=1,2,3) by criterion (measured eta), edge homophily and
    adjusted homophily, all computed from this seed's training split. rows[i] belongs to rel_ids[i]."""
    def top(key, k):
        vals = np.array([rows[i][key] if np.isfinite(rows[i][key]) else -np.inf for i in range(len(rows))])
        order = np.argsort(-vals, kind="stable")[:k]
        return tuple(sorted(int(rel_ids[i]) for i in order))
    subs = {"all": tuple(sorted(rel_ids))}
    for key, name in (("crit_meas", "criterion"), ("h_edge", "edge_hom"), ("h_adj", "adj_hom")):
        for k in (1, 2, 3):
            subs[f"{name}_top{k}"] = top(key, k)
    return subs


def plan(stage, models, seeds, data, rel_ids, units, raw, cache_dir=None):
    jobs = []

    def add(model, rels, seed, labels=None):
        key = _key(stage, model, rels, seed, raw)
        jobs.append(dict(key=key, stage=stage, model=model, rels=list(rels), seed=seed,
                         labels=labels, raw=raw, cache_dir=cache_dir))

    if stage == "e1":
        for s in seeds:
            if "mlp" in models:
                add("mlp", [], s)          # attributes only: independent of relation, run once per seed
            for u in units:
                for m in models:
                    if m != "mlp":
                        add(m, list(u), s)
    elif stage == "e2":
        for m in models:
            for s in seeds[:GATED_SEEDS]:
                for r in rel_ids:
                    add(m, [r], s)
    elif stage == "e3":
        cache = {}
        for s in seeds:
            split = M.make_split(data["y"], s)
            rows = [predictor_row(data, split, r, s, cache, _G_MG) for r in rel_ids]
            by_rels = defaultdict(list)
            for label, rels in e3_subsets(rows, rel_ids).items():
                by_rels[rels].append(label)
            for rels, labels in by_rels.items():
                for m in models:
                    add(m, list(rels), s, labels=sorted(labels))
    elif stage == "e4":
        if data["amp"] is None:
            raise SystemExit("stage e4 needs the amp array; this population has none")
        for s in seeds:
            for m in models:
                add(m, [] if m == "mlp" else list(rel_ids), s)
    elif stage == "e5":
        for s in seeds:
            for r in rel_ids:
                for m in models:
                    add(m, [r], s)
    elif stage == "purge":
        for s in seeds:
            for r in rel_ids:
                for m in models:
                    add(m, [r], s)
    elif stage == "predictors":
        for s in seeds:
            for r in rel_ids:
                add("predictors", [r], s)
    return jobs


_G_MG = None


# ----------------------------------------------------------------------------- aggregation

def _mean_sd(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    if not xs:
        return dict(mean=None, sd=None, n=0)
    return dict(mean=float(np.mean(xs)), sd=float(np.std(xs, ddof=1)) if len(xs) > 1 else None, n=len(xs))


def aggregate(records, name, rel_names):
    R = len(rel_names)
    idx = {}
    for rec in records:
        idx[(rec["stage"], rec["model"], tuple(rec["rel_idx"]), rec["seed"], bool(rec.get("raw", False)))] = rec

    def g(stage, model, rel, seed, raw=False):
        return idx.get((stage, model, tuple(rel), seed, raw))

    out = dict(name=name, n_records=len(idx))
    tm = defaultdict(list)
    rss = defaultdict(list)
    for rec in idx.values():
        tm[rec["model"]].append(rec["seconds"])
        rss[rec["model"]].append(rec.get("peak_rss_mb", float("nan")))
    out["per_run"] = {m: dict(seconds_mean=float(np.mean(v)), n=len(v),
                              peak_rss_mb_max=float(np.nanmax(rss[m])))
                      for m, v in tm.items()}

    # predictors per relation
    pred_keys = ["c", "rho", "eta", "eta_model", "D", "r_cal", "crit_meas", "crit_model",
                 "h_edge", "h_adj", "h_bot", "h_hum", "LI", "theta_star"]
    pred = {}
    for (st, m, rel, s, raw), rec in idx.items():
        if st == "predictors" and len(rel) == 1:
            pred[(rel[0], s)] = rec
    out["predictors"] = {}
    for r in range(R):
        seeds = sorted(s for (rr, s) in pred if rr == r)
        if seeds:
            e = {k: _mean_sd([pred[(r, s)].get(k) for s in seeds]) for k in pred_keys}
            e["theta_star_null_count"] = sum(pred[(r, s)].get("theta_star") is None for s in seeds)
            out["predictors"][rel_names[r]] = e

    # E1: units are single relations (and any --rel-sets used in the run); mlp is the baseline
    units = sorted({(k[2], k[4]) for k in idx if k[0] == "e1" and k[1] != "mlp"})
    e1 = {}
    for rel, raw in units:
        label = ("all" if len(rel) == R else "+".join(rel_names[r] for r in rel)) + ("|raw" if raw else "")
        base = sorted(s for (st, mm, rr, s, rw) in idx if st == "e1" and mm == "mlp" and rw == raw)
        entry = {}
        for m in ("gcn", "sage", "dir", "oracle"):
            diffs = {}
            for s in base:
                a, b = g("e1", m, rel, s, raw), g("e1", "mlp", (), s, raw)
                if a and b:
                    diffs[s] = a["test_macro_f1"] - b["test_macro_f1"]
            if diffs:
                entry[m] = dict(f1_minus_mlp=_mean_sd(list(diffs.values())), per_seed=diffs,
                                f1=_mean_sd([g("e1", m, rel, s, raw)["test_macro_f1"] for s in diffs]))
        e1[label] = entry
    out["e1"] = e1
    sign = {}
    rows = []
    for r in range(R):
        ent = e1.get(rel_names[r], {})
        if "gcn" in ent and rel_names[r] in out["predictors"]:
            rows.append((r, ent["gcn"]["f1_minus_mlp"]["mean"], out["predictors"][rel_names[r]]))
    if rows:
        d = np.array([x[1] for x in rows])

        def col(k):
            return np.array([x[2][k]["mean"] if x[2][k]["mean"] is not None else np.nan for x in rows])

        def sp(k):
            v = col(k)
            ok = np.isfinite(v)
            return float(spearmanr(v[ok], d[ok]).correlation) if ok.sum() > 2 else None
        sign["n_relations"] = len(rows)
        sign["criterion_meas_sign_acc"] = float(np.mean((col("crit_meas") > 1) == (d > 0)))
        sign["criterion_model_sign_acc"] = float(np.mean((col("crit_model") > 1) == (d > 0)))
        sign["edge_hom_gt_0.5_sign_acc"] = float(np.mean((col("h_edge") > 0.5) == (d > 0)))
        sign["adj_hom_gt_0_sign_acc"] = float(np.mean((col("h_adj") > 0) == (d > 0)))
        sign["spearman_gcn_gain"] = {k: sp(k) for k in ("crit_meas", "crit_model", "h_edge", "h_adj", "LI")}
    out["e1_summary_gcn"] = sign

    # E2: per relation; csna, cw, remibot with weights; cw_open control; required theta* from predictors
    e2 = {}
    for r in range(R):
        entry = {}
        for m in ("csna", "cw", "cw_open", "remibot"):
            seeds = sorted(s for (st, mm, rel, s, rw) in idx if st == "e2" and mm == m and rel == (r,) and not rw)
            if not seeds:
                continue
            f1 = {s: g("e2", m, (r,), s)["test_macro_f1"] for s in seeds}
            e = dict(test_macro_f1=_mean_sd(list(f1.values())), n_seeds=len(seeds))
            if m in M.EDGE_MODELS:
                recs = [g("e2", m, (r,), s) for s in seeds]
                ts = {s: (pred[(r, s)].get("theta_star") if (r, s) in pred else None) for s in seeds}
                comp = [rec["theta_achieved"] > ts[s] for s, rec in zip(seeds, recs) if ts[s] is not None]
                e.update(theta_achieved=_mean_sd([x["theta_achieved"] for x in recs]),
                         theta_star=_mean_sd(list(ts.values())),
                         theta_star_null_count=sum(t is None for t in ts.values()),
                         achieved_gt_required_rate=(float(np.mean(comp)) if comp else None),
                         edge_auc_tt=_mean_sd([x["edge_auc_tt"] for x in recs]),
                         edge_auc_any=_mean_sd([x["edge_auc_any"] for x in recs]))
            sage = {s: g("e1", "sage", (r,), s)["test_macro_f1"] for s in seeds if g("e1", "sage", (r,), s)}
            e["f1_minus_sage"] = _mean_sd([f1[s] - sage[s] for s in seeds if s in sage])
            entry[m] = e
        # gains: cw over cw_open (the gate isolated from the rest of the architecture), remibot over cw
        for a, b in (("cw", "cw_open"), ("remibot", "cw")):
            if a in entry and b in entry:
                seeds = sorted(s for s in range(100) if g("e2", a, (r,), s) and g("e2", b, (r,), s))
                entry[f"{a}_minus_{b}"] = _mean_sd([g("e2", a, (r,), s)["test_macro_f1"]
                                                    - g("e2", b, (r,), s)["test_macro_f1"] for s in seeds])
        if entry:
            e2[rel_names[r]] = entry
    out["e2"] = e2

    # E3
    e3 = {}
    multi = [rec for rec in idx.values() if rec["stage"] == "e3" and rec["model"] == "multi"]
    all_rec = {rec["seed"]: rec for rec in multi if "all" in rec.get("labels", [])}
    for rec in multi:
        for label in rec.get("labels", []):
            e3.setdefault(label, {"rels": rec["rels"], "per_seed": {}})
            e3[label]["per_seed"][rec["seed"]] = rec["test_macro_f1"]
    for label, e in e3.items():
        per = e["per_seed"]
        diff_all = {s: per[s] - all_rec[s]["test_macro_f1"] for s in per if s in all_rec}
        e["f1"] = _mean_sd(list(per.values()))
        e["f1_minus_all"] = _mean_sd(list(diff_all.values()))
        e["n_seeds"] = len(per)
    out["e3"] = e3

    # E4
    e4 = {}
    for rec in idx.values():
        if rec["stage"] == "e4":
            e4.setdefault(rec["model"], {}).setdefault("per_seed", {})[rec["seed"]] = rec["e4"]
    for m, v in e4.items():
        agg = {}
        for q in ("0.01", "0.05"):
            for field in ("recall", "op_retweets_removed", "genuine_retweets_lost", "test_fpr", "threshold"):
                agg.setdefault(q, {})[field] = _mean_sd([s[q][field] for s in v["per_seed"].values()])
        v["summary"] = agg
    out["e4"] = e4

    # purge (Amendment 3): selected threshold, removal, theta, and test F1 against the unpurged base model
    purge = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for rec in idx.values():
        if rec["stage"] != "purge":
            continue
        r = rec["rel_idx"][0]
        base_model = "gcn" if rec["model"] == "purge_gcn" else "sage"
        b = g("e1", base_model, (r,), rec["seed"], rec["raw"])
        p = purge[rec["rels"][0]][rec["model"]]
        p["selected_t"].append(rec["selected_t"])
        p["frac_removed"].append(rec["frac_removed"])
        p["theta"].append(rec["theta"])
        p["test_macro_f1"].append(rec["test_macro_f1"])
        if b:
            p["f1_minus_unpurged"].append(rec["test_macro_f1"] - b["test_macro_f1"])
    # E5 (Amendment 5): per model and relation, mean over seeds of each metric at each injection level k
    e5 = defaultdict(lambda: defaultdict(list))
    for rec in idx.values():
        if rec["stage"] == "e5":
            for kk, vals in rec["e5"].items():
                for metric, v in vals.items():
                    e5[(rec["model"], rec["rels"][0])][(kk, metric)].append(v)
    out["e5"] = {}
    for (m, rel), d in e5.items():
        block = out["e5"].setdefault(rel, {}).setdefault(m, {})
        for (kk, metric), vs in d.items():
            block.setdefault(kk, {})[metric] = _mean_sd(vs)
    out["purge"] = {rel: {m: {k: (_mean_sd(v) if k != "selected_t" else
                                  {str(t): v.count(t) for t in sorted(set(v))})
                              for k, v in d.items()}
                          for m, d in models_.items()}
                    for rel, models_ in purge.items()}
    return out


# ----------------------------------------------------------------------------- CLI

def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def _rel_id(tok, data):
    tok = tok.strip()
    return int(tok) if tok.isdigit() else data["rel_names"].index(tok)


def main():
    global _G_MG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="run")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--models", default=None, help="comma list; default depends on stage")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--stage", required=True, choices=sorted(STAGE_MODELS))
    ap.add_argument("--relations", default=None, help="comma list of relation indices or names (default all)")
    ap.add_argument("--rel-sets", default=None,
                    help="e1 only: comma list of relation sets, e.g. all,0+1 (replaces single relations)")
    ap.add_argument("--raw", action="store_true", help="skip feature standardisation")
    ap.add_argument("--theory-dir", default=DEFAULT_THEORY,
                    help="criterion module directory; only used by stages predictors and e3")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                    help="cuda runs in-process with --jobs 1 (untested on this machine)")
    args = ap.parse_args()

    needs_mg = args.stage in ("predictors", "e3")
    theory = args.theory_dir if needs_mg else None
    _G_MG = load_mgtab(args.theory_dir) if needs_mg else None
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is not available")
        args.jobs = 1
    data = M.load_population(args.data)
    seeds = parse_seeds(args.seeds)
    models = STAGE_MODELS[args.stage] if args.models is None else args.models.split(",")
    for m in models:
        if m not in M.MODELS:
            raise SystemExit(f"unknown model {m}")
    R = len(data["rel_names"])
    if args.relations:
        rel_ids = sorted({_rel_id(t, data) for t in args.relations.split(",")})
    elif args.stage == "e5":
        # Amendment 5: MGTAB following and shared hashtag
        rel_ids = sorted({data["rel_names"].index(nm) for nm in ("following", "shared hashtag")
                          if nm in data["rel_names"]})
    else:
        rel_ids = list(range(R))
    if args.stage == "e4" and data["amp"] is None:
        raise SystemExit("stage e4 needs the amp array; this population has none")
    if args.rel_sets:
        if args.stage != "e1":
            raise SystemExit("--rel-sets is only used with stage e1")
        units = []
        for part in args.rel_sets.split(","):
            if part.strip() == "all":
                units.append(tuple(rel_ids))
            else:
                units.append(tuple(sorted({_rel_id(t, data) for t in part.split("+")})))
    else:
        units = [(r,) for r in rel_ids]

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    cache_dir = os.path.splitext(args.out)[0] + "_cache"
    os.makedirs(cache_dir, exist_ok=True)
    jobs = plan(args.stage, models, seeds, data, rel_ids, units, args.raw, cache_dir=cache_dir)
    jsonl = os.path.splitext(args.out)[0] + ".jsonl"
    done, records = set(), []
    if os.path.exists(jsonl):
        with open(jsonl) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done.add(rec["key"])
                    records.append(rec)
    planned = {j["key"] for j in jobs}
    todo = [j for j in jobs if j["key"] not in done]
    print(f"stage {args.stage}: {len(jobs)} runs planned, {len(planned & done)} done, {len(todo)} to run", flush=True)

    if todo and args.device == "cuda":
        _init(args.data, theory, "cuda")
        t0 = time.time()
        if args.stage == "purge":
            for r, s in sorted({(j["rels"][0], j["seed"]) for j in todo}):
                if not os.path.exists(stage1_path(cache_dir, r, s)):
                    run_stage1((r, s, cache_dir))
        for i, job in enumerate(todo, 1):
            rec = run_job(job)
            records.append(rec)
            with open(jsonl, "a") as f:
                f.write(json.dumps(_clean(rec)) + "\n")
            print(f"[{i}/{len(todo)}] {rec['key']} {rec['seconds']}s gpu={rec['peak_gpu_mb']}MB", flush=True)
        print(f"finished {len(todo)} runs in {time.time() - t0:.0f}s", flush=True)
    elif todo:
        ctx = mp.get_context("spawn")
        t0 = time.time()
        with ctx.Pool(args.jobs, initializer=_init, initargs=(args.data, theory, args.device)) as pool:
            if args.stage == "purge":
                need = sorted({(j["rels"][0], j["seed"]) for j in todo})
                need = [(r, s, cache_dir) for r, s in need if not os.path.exists(stage1_path(cache_dir, r, s))]
                print(f"stage one (sage probabilities) for {len(need)} relation-seed pairs", flush=True)
                pool.map(run_stage1, need)
            for i, rec in enumerate(pool.imap_unordered(run_job, todo), 1):
                records.append(rec)
                with open(jsonl, "a") as f:
                    f.write(json.dumps(_clean(rec)) + "\n")
                print(f"[{i}/{len(todo)}] {rec['key']} {rec['seconds']}s rss={rec['peak_rss_mb']}MB "
                      f"f1={rec.get('test_macro_f1', float('nan')):.4f}", flush=True)
        print(f"finished {len(todo)} runs in {time.time() - t0:.0f}s", flush=True)

    agg = aggregate(records, args.name, data["rel_names"])
    with open(args.out, "w") as f:
        json.dump(_clean(agg), f, indent=2)
    print(f"wrote {args.out}")


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_clean(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


if __name__ == "__main__":
    main()
