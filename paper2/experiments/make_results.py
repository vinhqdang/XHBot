#!/usr/bin/env python3
"""Summarise experiment records into records/summary.json and draw the two SNAM result figures.

Inputs : paper2/experiments/records/*.jsonl
Outputs: records/summary.json
         paper2/snam/figures/exp_gain.pdf
         paper2/snam/figures/exp_ties.pdf
A missing or duplicated record raises an error; no value is imputed.
"""
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records")
SUMMARY_PATH = os.path.join(REC_DIR, "summary.json")
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "snam", "figures")
GAIN_PDF = os.path.join(FIG_DIR, "exp_gain.pdf")
TIES_PDF = os.path.join(FIG_DIR, "exp_ties.pdf")

SEEDS = tuple(range(10))
SEEDS_E2 = tuple(range(5))
POPS = ("mgtab", "honduras", "uae")
E4_POPS = ("honduras", "uae", "honduras_noage", "uae_noage")
POP_LABEL = {"mgtab": "MGTAB", "honduras": "Honduras", "uae": "UAE",
             "honduras_noage": "Honduras (no age)", "uae_noage": "UAE (no age)"}

# file -> (population, stages kept from that file)
MAIN_FILE = {"mgtab": "mgtab.jsonl", "honduras": "honduras.jsonl", "uae": "uae.jsonl"}
MAIN_KEEP = {"mgtab": {"predictors", "e1", "e3"},
             "honduras": {"predictors", "e1", "e3", "e4", "purge"},  # honduras e2 rows ignored on purpose
             "uae": {"predictors", "e1", "e3", "e4"}}
PURGE_FILE = {"mgtab": "mgtab_purge.jsonl", "uae": "uae_purge.jsonl"}  # honduras purge lives in honduras.jsonl
E2_FILE = {"mgtab": "mgtab_e2_gpu.jsonl", "honduras": "honduras_e2_gpu.jsonl", "uae": "uae_e2_gpu.jsonl"}
NOAGE_FILE = {"honduras_noage": "honduras_noage.jsonl", "uae_noage": "uae_noage.jsonl"}
ONEWAY_FILE = "oneway_ties.jsonl"
KNOWN_STAGES = {"predictors", "e1", "e2", "e3", "e4", "purge", "e5"}

PRED_KEYS = ("crit_meas", "h_edge", "h_adj", "rho", "eta", "D", "r_cal", "theta_star")
GAIN_MODELS = ("gcn", "sage", "dir", "oracle", "purge_gcn", "purge_sage")
E3_LABELS = [f"{r}_top{k}" for r in ("criterion", "adj_hom", "edge_hom") for k in (1, 2, 3)] + ["all"]
E4_MODELS = ("mlp", "sage", "multi")
E4_THRESH = ("0.01", "0.05")
E4_FRACTION_METRICS = ("recall", "op_retweets_removed", "genuine_retweets_lost", "test_fpr")
ONEWAY_K = ("0.5", "1", "2", "4")

REL_DISPLAY = {"following": "following", "friendship": "friendship", "mention": "mention",
               "reply": "reply", "quote": "quote", "shared url": "shared URL",
               "shared hashtag": "shared hashtag", "retweet": "retweet", "co retweet": "co-retweet"}

GCN_C = "#D55E00"
SAGE_C = "#0072B2"


# ---------------------------------------------------------------- loading
def norm_display(name):
    key = " ".join(name.replace("_", " ").replace("-", " ").lower().split())
    if key not in REL_DISPLAY:
        raise ValueError(f"unknown relation name {name!r}")
    return REL_DISPLAY[key]


def read_jsonl(fname, check_raw=True):
    path = os.path.join(REC_DIR, fname)
    recs = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{fname}:{lineno}: invalid JSON ({exc})") from exc
            if check_raw and rec.get("raw") is not False:
                raise ValueError(f"{fname}:{lineno}: unexpected raw flag {rec.get('raw')!r}")
            recs.append(rec)
    return recs


class Store:
    def __init__(self):
        self.items = {}                                   # key -> (record, source file)
        self.rel_by_idx = defaultdict(dict)               # pop -> {rel_idx: display name}
        self.ignored = defaultdict(Counter)               # file -> Counter(stage)
        self.file_counts = {}

    def add(self, key, rec, src):
        if key in self.items:
            raise ValueError(f"duplicate record for {key}: in {self.items[key][1]} and in {src}")
        self.items[key] = (rec, src)

    def get(self, key):
        if key not in self.items:
            raise KeyError(f"missing record for {key}")
        return self.items[key][0]

    def note_rel(self, pop, idx, name, src):
        prev = self.rel_by_idx[pop].get(idx)
        if prev is not None and prev != name:
            raise ValueError(f"rel_idx {idx} in {pop} maps to both {prev!r} and {name!r} ({src})")
        self.rel_by_idx[pop][idx] = name

    def rels(self, pop):
        return [self.rel_by_idx[pop][i] for i in sorted(self.rel_by_idx[pop])]


def ingest_file(store, pop, fname, keep):
    recs = read_jsonl(fname)
    store.file_counts[fname] = len(recs)
    for rec in recs:
        stage = rec.get("stage")
        if stage not in KNOWN_STAGES:
            raise ValueError(f"{fname}: unknown stage {stage!r}")
        if stage not in keep:
            store.ignored[fname][stage] += 1
            continue
        seed = int(rec["seed"])
        if stage == "e3":
            if not isinstance(rec.get("labels"), list) or not rec["labels"]:
                raise ValueError(f"{fname}: e3 record without labels: {rec.get('key')}")
            for lab in rec["labels"]:
                store.add((pop, "e3", lab, None, seed), rec, fname)
            continue
        if stage == "e4":
            store.add((pop, "e4", rec["model"], None, seed), rec, fname)
            continue
        rels = rec["rels"]
        if len(rels) == 0:
            rel = "none"
        elif len(rels) == 1:
            rel = norm_display(rels[0])
            store.note_rel(pop, rec["rel_idx"][0], rel, fname)
        else:
            raise ValueError(f"{fname}: {stage} record with {len(rels)} relations: {rec.get('key')}")
        store.add((pop, stage, rec["model"], rel, seed), rec, fname)


def build_store():
    store = Store()
    for pop in POPS:
        ingest_file(store, pop, MAIN_FILE[pop], MAIN_KEEP[pop])
        if pop in PURGE_FILE:
            ingest_file(store, pop, PURGE_FILE[pop], {"purge"})
        ingest_file(store, pop, E2_FILE[pop], {"e2"})
    for pop, fname in NOAGE_FILE.items():
        ingest_file(store, pop, fname, {"e4"})
    for pop in POPS:
        if len(store.rels(pop)) != (7 if pop == "mgtab" else 5):
            raise ValueError(f"unexpected relation count for {pop}: {store.rels(pop)}")
    return store


# ---------------------------------------------------------------- statistics
def r6(v):
    if v is None:
        return None
    v = float(v)
    return round(v, 6) if math.isfinite(v) else None


def stat(x):
    x = np.asarray(x, dtype=float)
    n = int(x.size)
    if n == 0:
        return {"mean": None, "sd": None, "n": 0}
    sd = float(np.std(x, ddof=1)) if n > 1 else None
    return {"mean": r6(x.mean()), "sd": r6(sd), "n": n}


def paired(a, b):
    """Paired comparison a - b by seed: mean/SD of the difference, seeds with a > b, two-sided Wilcoxon p."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired arrays differ in length")
    d = a - b
    res = stat(d)
    res["wins"] = int(np.sum(d > 0))
    res["ties"] = int(np.sum(d == 0))
    if np.all(d == 0):
        res["p"] = 1.0
    else:
        res["p"] = r6(stats.wilcoxon(a, b, alternative="two-sided").pvalue)
    return res


def rec_series(store, pop, stage, model, rel, metric, seeds=SEEDS, scale=100.0):
    vals = []
    for s in seeds:
        rec = store.get((pop, stage, model, rel, s))
        v = rec.get(metric)
        if v is None:
            raise ValueError(f"{metric} is null for {pop} {stage} {model} {rel} seed {s}")
        vals.append(scale * float(v))
    return np.array(vals, dtype=float)


def nullable_stat(store, pop, stage, model, rel, metric, seeds, scale=1.0):
    """Mean/SD over the non-null seeds only; the number of null seeds is reported, never imputed."""
    vals, nulls = [], 0
    for s in seeds:
        v = store.get((pop, stage, model, rel, s)).get(metric)
        if v is None:
            nulls += 1
            continue
        vals.append(scale * float(v))
    out = stat(vals)
    out["n_null"] = nulls
    return out


def predictor_stats(store, pop, rel, key, seeds=SEEDS):
    vals, nulls = [], 0
    for s in seeds:
        v = store.get((pop, "predictors", "predictors", rel, s))[key]
        if v is None:
            if key != "theta_star":
                raise ValueError(f"null {key} for {pop} {rel} seed {s}")
            nulls += 1
            continue
        vals.append(float(v))
    out = stat(vals)
    out["n_null"] = nulls
    return out


# ---------------------------------------------------------------- summary
def rel_block(store, pop, rel):
    mlp = rec_series(store, pop, "e1", "mlp", "none", "test_macro_f1")
    f1 = {
        "mlp": mlp,
        "gcn": rec_series(store, pop, "e1", "gcn", rel, "test_macro_f1"),
        "sage": rec_series(store, pop, "e1", "sage", rel, "test_macro_f1"),
        "dir": rec_series(store, pop, "e1", "dir", rel, "test_macro_f1"),
        "oracle": rec_series(store, pop, "e1", "oracle", rel, "test_macro_f1"),
        "purge_gcn": rec_series(store, pop, "purge", "purge_gcn", rel, "test_macro_f1"),
        "purge_sage": rec_series(store, pop, "purge", "purge_sage", rel, "test_macro_f1"),
    }
    gains = {m: stat(f1[m] - mlp) for m in GAIN_MODELS}
    tests = {
        "gcn_vs_mlp": paired(f1["gcn"], mlp),
        "sage_vs_mlp": paired(f1["sage"], mlp),
        "purge_gcn_minus_gcn": paired(f1["purge_gcn"], f1["gcn"]),
        "purge_sage_minus_sage": paired(f1["purge_sage"], f1["sage"]),
    }
    purge = {}
    for m in ("purge_gcn", "purge_sage"):
        frac = rec_series(store, pop, "purge", m, rel, "frac_removed")
        nulls = sum(store.get((pop, "purge", m, rel, s))["theta"] is None for s in SEEDS)
        purge[m] = {"frac_removed_pct": stat(frac), "theta_null": nulls}
    return {
        "rel_idx": next(i for i, n in store.rel_by_idx[pop].items() if n == rel),
        "predictors": {k: predictor_stats(store, pop, rel, k) for k in PRED_KEYS},
        "gain_over_mlp_pp": gains,
        "tests_pp": tests,
        "purge": purge,
    }


def e3_block(store, pop):
    f1 = {lab: rec_series(store, pop, "e3", lab, None, "test_macro_f1") for lab in E3_LABELS}
    out = {"macro_f1_pct": {lab: stat(v) for lab, v in f1.items()}, "paired_pp": {}}
    c3 = f1["criterion_top3"]
    for other in ("adj_hom_top3", "edge_hom_top3", "all"):
        out["paired_pp"][f"criterion_top3_minus_{other}"] = paired(c3, f1[other])
    return out


def e2_block(store, pop, rels):
    out = {}
    for rel in rels:
        cw = rec_series(store, pop, "e2", "cw", rel, "test_macro_f1", SEEDS_E2)
        cwo = rec_series(store, pop, "e2", "cw_open", rel, "test_macro_f1", SEEDS_E2)
        rb = rec_series(store, pop, "e2", "remibot", rel, "test_macro_f1", SEEDS_E2)
        cs = rec_series(store, pop, "e2", "csna", rel, "test_macro_f1", SEEDS_E2)
        sage = rec_series(store, pop, "e1", "sage", rel, "test_macro_f1", SEEDS_E2)
        out[rel] = {
            "cw_minus_cw_open_pp": paired(cw, cwo),
            "remibot_minus_cw_pp": paired(rb, cw),
            "remibot_minus_sage_pp": paired(rb, sage),
            "cw_open_minus_sage_pp": paired(cwo, sage),
            "csna_minus_sage_pp": paired(cs, sage),
            "cw_edge_auc_tt_pct": nullable_stat(store, pop, "e2", "cw", rel, "edge_auc_tt",
                                                SEEDS_E2, scale=100.0),
            "cw_theta_achieved": nullable_stat(store, pop, "e2", "cw", rel, "theta_achieved", SEEDS_E2),
            "theta_star": predictor_stats(store, pop, rel, "theta_star", SEEDS_E2),
        }
    return out


def e4_block(store, pop):
    out = {}
    for model in E4_MODELS:
        out[model] = {}
        for thr in E4_THRESH:
            d = {}
            for metric in ("threshold",) + E4_FRACTION_METRICS:
                vals = []
                for s in SEEDS:
                    e = store.get((pop, "e4", model, None, s))["e4"][thr]
                    vals.append(float(e[metric]))
                scale = 1.0 if metric == "threshold" else 100.0
                d[metric] = stat(scale * np.array(vals))
            out[model][thr] = d
    return out


def oneway_block():
    recs = read_jsonl(ONEWAY_FILE, check_raw=False)
    seen = {}
    for r in recs:
        key = (r["pop"], norm_display(r["rel"]), r["model"], int(r["seed"]))
        if key in seen:
            raise ValueError(f"duplicate oneway record {key}")
        seen[key] = r
    out = defaultdict(lambda: defaultdict(dict))
    combos = sorted({(p, rel, m) for (p, rel, m, _) in seen})
    for p, rel, m in combos:
        rs = [seen[(p, rel, m, s)] if (p, rel, m, s) in seen else None for s in SEEDS]
        if any(r is None for r in rs):
            raise ValueError(f"oneway seeds incomplete for {p} {rel} {m}")
        block = {
            "n": len(rs),
            "rec0_pct": stat([r["rec0"] for r in rs]),
            "sym_pct": {k: stat([r[f"sym{k}"] for r in rs]) for k in ONEWAY_K},
            "one_pct": {k: stat([r[f"one{k}"] for r in rs]) for k in ONEWAY_K},
            "seeds_one4_lt_sym4": int(sum(r["one4"] < r["sym4"] for r in rs)),
        }
        out[p][rel][m] = block
    return {p: dict(v) for p, v in out.items()}


def spearman(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    rho, p = stats.spearmanr([a for a, _ in pairs], [b for _, b in pairs])
    return {"rho": r6(rho), "p": r6(p), "n": len(pairs)}


def sign_block(summary):
    """Sign agreement sign(predictor) == sign(mean GCN gain), per population and pooled."""
    rows = []
    for pop in POPS:
        for rel, blk in summary["populations"][pop]["relations"].items():
            p = blk["predictors"]
            rows.append({
                "pop": pop, "rel": rel,
                "crit_meas_minus_1": p["crit_meas"]["mean"] - 1.0,
                "h_adj": p["h_adj"]["mean"],
                "h_edge_minus_0.5": p["h_edge"]["mean"] - 0.5,
                "gcn_gain_pp": blk["gain_over_mlp_pp"]["gcn"]["mean"],
            })
    preds = {"sign(crit_meas-1)": "crit_meas_minus_1", "sign(h_adj)": "h_adj",
             "sign(h_edge-0.5)": "h_edge_minus_0.5"}
    acc = {}
    for label, col in preds.items():
        acc[label] = {}
        for pop in POPS + ("total",):
            sub = [r for r in rows if pop == "total" or r["pop"] == pop]
            matches = sum(int(np.sign(r[col]) == np.sign(r["gcn_gain_pp"])) for r in sub)
            zeros = sum(int(r[col] == 0 or r["gcn_gain_pp"] == 0) for r in sub)
            acc[label][pop] = {"matches": matches, "n": len(sub), "zero_values": zeros}
    return {"rows": rows, "accuracy": acc}


def build_summary(store):
    populations = {}
    for pop in POPS:
        rels = store.rels(pop)
        mlp = rec_series(store, pop, "e1", "mlp", "none", "test_macro_f1")
        populations[pop] = {
            "mlp_macro_f1_pct": stat(mlp),
            "relations": {rel: rel_block(store, pop, rel) for rel in rels},
            "e3": e3_block(store, pop),
        }
    e2 = {pop: e2_block(store, pop, store.rels(pop)) for pop in POPS}
    e4 = {pop: e4_block(store, pop) for pop in E4_POPS}
    sign = sign_block({"populations": populations})

    rows = []
    for pop in POPS:
        for rel, blk in populations[pop]["relations"].items():
            p = blk["predictors"]
            rows.append((pop, rel,
                         {k: p[k]["mean"] for k in PRED_KEYS},
                         blk["gain_over_mlp_pp"]["gcn"]["mean"],
                         blk["gain_over_mlp_pp"]["sage"]["mean"]))
    spear = {}
    for k in PRED_KEYS:
        xs = [r[2][k] for r in rows]
        spear[k] = {"vs_gcn_gain": spearman(xs, [r[3] for r in rows]),
                    "vs_sage_gain": spearman(xs, [r[4] for r in rows])}
    spear["_relations"] = [f"{POP_LABEL[r[0]]}: {r[1]}" for r in rows]

    checks = {
        "records_per_file": store.file_counts,
        "ignored_stages_per_file": {f: dict(c) for f, c in store.ignored.items()},
        "theta_star_null_by_population": {
            pop: sum(populations[pop]["relations"][r]["predictors"]["theta_star"]["n_null"]
                     for r in store.rels(pop)) for pop in POPS},
        "purge_theta_null_by_population": {
            pop: {m: sum(populations[pop]["relations"][r]["purge"][m]["theta_null"]
                         for r in store.rels(pop)) for m in ("purge_gcn", "purge_sage")} for pop in POPS},
        "rel_idx_to_name": {pop: {str(i): n for i, n in sorted(store.rel_by_idx[pop].items())} for pop in POPS},
    }
    return {
        "units": {
            "macro_f1, gains, paired differences, e2 AUC, e4 recall/FPR/retweet fractions": "percentage points or percent",
            "predictors, theta_star, theta_achieved, e4 threshold": "raw values (not percentages)",
            "statistics": "mean and sample SD (ddof=1) over seeds; Wilcoxon signed-rank two-sided p",
        },
        "checks": checks,
        "populations": populations,
        "e2": e2,
        "e4": e4,
        "e3_note": "e3 labels: criterion/adj_hom/edge_hom top1-3 plus all; one record may carry several labels",
        "sign_accuracy": sign,
        "spearman": spear,
        "oneway": oneway_block(),
    }


# ---------------------------------------------------------------- printing
def fmt(s, nd=2):
    if s["mean"] is None:
        return "NA"
    if s["sd"] is None:
        return f"{s['mean']:.{nd}f}"
    return f"{s['mean']:.{nd}f}+-{s['sd']:.{nd}f}"


def fp(p):
    return "NA" if p is None else f"{p:.3g}"


def print_table(headers, rows):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    line = "  ".join(str(h).ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))


def print_summary(summary):
    print("=== MLP macro-F1 (%), mean+-SD over seeds")
    for pop in POPS:
        print(f"  {POP_LABEL[pop]:10s} {fmt(summary['populations'][pop]['mlp_macro_f1_pct'])}")

    for pop in POPS:
        print(f"\n=== {POP_LABEL[pop]}: predictors (mean+-SD over seeds; raw units)")
        rows = []
        for rel, b in summary["populations"][pop]["relations"].items():
            p = b["predictors"]
            ts = p["theta_star"]
            rows.append([rel, fmt(p["crit_meas"], 3), fmt(p["h_edge"], 3), fmt(p["h_adj"], 3),
                         fmt(p["rho"], 3), fmt(p["eta"], 4), fmt(p["D"], 2), fmt(p["r_cal"], 3),
                         f"{fmt(ts, 3)} (null {ts['n_null']})"])
        print_table(["relation", "crit_meas", "h_edge", "h_adj", "rho", "eta", "D", "r_cal", "theta_star"], rows)

        print(f"\n=== {POP_LABEL[pop]}: gain over MLP (pp) and paired tests")
        rows = []
        for rel, b in summary["populations"][pop]["relations"].items():
            g = b["gain_over_mlp_pp"]
            t = b["tests_pp"]
            rows.append([rel] + [fmt(g[m]) for m in GAIN_MODELS] + [
                f"{t['gcn_vs_mlp']['wins']}/10 p={fp(t['gcn_vs_mlp']['p'])}",
                f"{t['sage_vs_mlp']['wins']}/10 p={fp(t['sage_vs_mlp']['p'])}",
                f"{fmt(t['purge_gcn_minus_gcn'])} w{t['purge_gcn_minus_gcn']['wins']} p={fp(t['purge_gcn_minus_gcn']['p'])}",
                f"{fmt(t['purge_sage_minus_sage'])} w{t['purge_sage_minus_sage']['wins']} p={fp(t['purge_sage_minus_sage']['p'])}",
            ])
        print_table(["relation", "gcn", "sage", "dir", "oracle", "purge_gcn", "purge_sage",
                     "gcn>mlp", "sage>mlp", "purgeG-G", "purgeS-S"], rows)
        purge_rows = []
        for rel, b in summary["populations"][pop]["relations"].items():
            pu = b["purge"]
            purge_rows.append([rel, fmt(pu["purge_gcn"]["frac_removed_pct"], 1),
                               fmt(pu["purge_sage"]["frac_removed_pct"], 1),
                               pu["purge_gcn"]["theta_null"], pu["purge_sage"]["theta_null"]])
        print(f"  purge: fraction of edges removed (%) and null theta counts")
        print_table(["relation", "removed gcn %", "removed sage %", "theta null gcn", "theta null sage"], purge_rows)

    print("\n=== e2 (seeds 0-4), differences in pp, paired")
    for pop in POPS:
        print(f"-- {POP_LABEL[pop]}")
        rows = []
        for rel, b in summary["e2"][pop].items():
            rows.append([rel,
                         fmt(b["cw_minus_cw_open_pp"]), fmt(b["remibot_minus_cw_pp"]),
                         fmt(b["remibot_minus_sage_pp"]), fmt(b["cw_open_minus_sage_pp"]),
                         fmt(b["csna_minus_sage_pp"]),
                         f"{fmt(b['cw_edge_auc_tt_pct'], 1)} (null {b['cw_edge_auc_tt_pct']['n_null']})",
                         f"{fmt(b['cw_theta_achieved'], 3)} (null {b['cw_theta_achieved']['n_null']})",
                         f"{fmt(b['theta_star'], 3)} (n={b['theta_star']['n']})"])
        print_table(["relation", "cw-cw_open", "remibot-cw", "remibot-sage", "cw_open-sage", "csna-sage",
                     "cw edge_auc_tt %", "cw theta_ach", "theta_star"], rows)

    print("\n=== e3 macro-F1 (%) by rule and k; paired criterion_top3 differences (pp)")
    for pop in POPS:
        e3 = summary["populations"][pop]["e3"]
        print(f"-- {POP_LABEL[pop]}")
        rows = [[lab, fmt(e3["macro_f1_pct"][lab]), e3["macro_f1_pct"][lab]["n"]] for lab in E3_LABELS]
        print_table(["label", "macro-F1 %", "n"], rows)
        rows = []
        for k, t in e3["paired_pp"].items():
            rows.append([k, fmt(t), f"{t['wins']}/{t['n']}", fp(t["p"])])
        print_table(["paired difference", "mean+-SD pp", "wins", "Wilcoxon p"], rows)

    print("\n=== e4 (%; threshold raw), mean+-SD over seeds")
    rows = []
    for pop in E4_POPS:
        for model in E4_MODELS:
            for thr in E4_THRESH:
                d = summary["e4"][pop][model][thr]
                rows.append([pop, model, thr, fmt(d["threshold"], 3), fmt(d["recall"], 1),
                             fmt(d["op_retweets_removed"], 1), fmt(d["genuine_retweets_lost"], 2),
                             fmt(d["test_fpr"], 2)])
    print_table(["population", "model", "thr", "threshold", "recall", "op_rt_removed", "genuine_rt_lost",
                 "test_fpr"], rows)

    print("\n=== Sign agreement: sign(predictor) == sign(mean GCN gain), 17 full-feature relations")
    acc = summary["sign_accuracy"]["accuracy"]
    rows = []
    for label, per in acc.items():
        rows.append([label] + [f"{per[p]['matches']}/{per[p]['n']}" for p in POPS + ("total",)])
    print_table(["predictor"] + [POP_LABEL[p] for p in POPS] + ["total"], rows)
    rows = [[r["pop"], r["rel"], f"{r['crit_meas_minus_1']:+.4f}", f"{r['h_adj']:+.4f}",
             f"{r['h_edge_minus_0.5']:+.4f}", f"{r['gcn_gain_pp']:+.2f}"] for r in summary["sign_accuracy"]["rows"]]
    print_table(["pop", "relation", "crit-1", "h_adj", "h_edge-0.5", "gcn gain pp"], rows)

    print("\n=== Spearman across 17 full-feature relations (predictor vs GCN gain / SAGE gain)")
    rows = []
    for k in PRED_KEYS:
        g = summary["spearman"][k]["vs_gcn_gain"]
        s = summary["spearman"][k]["vs_sage_gain"]
        rows.append([k,
                     "NA" if g is None else f"{g['rho']:+.3f} (p={fp(g['p'])}, n={g['n']})",
                     "NA" if s is None else f"{s['rho']:+.3f} (p={fp(s['p'])}, n={s['n']})"])
    print_table(["predictor", "vs GCN gain", "vs SAGE gain"], rows)

    print("\n=== One-way vs symmetric injected ties: recall (%), mean+-SD over seeds")
    rows = []
    for pop in POPS:
        for rel, models in summary["oneway"][pop].items():
            for m, b in models.items():
                rows.append([POP_LABEL[pop], rel, m.replace("e5_", "").replace("_full", ""), b["n"],
                             fmt(b["rec0_pct"], 1)]
                            + [f"{fmt(b['sym_pct'][k], 1)} / {fmt(b['one_pct'][k], 1)}" for k in ONEWAY_K]
                            + [f"{b['seeds_one4_lt_sym4']}/{b['n']}"])
    print_table(["pop", "rel", "model", "n", "rec0", "k=0.5 sym/one", "k=1 sym/one", "k=2 sym/one",
                 "k=4 sym/one", "one4<sym4"], rows)

    print("\n=== Checks")
    print(json.dumps(summary["checks"], indent=1)[:3000])


# ---------------------------------------------------------------- figures
def set_style():
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "text.color": "#1a1a1a",
        "axes.labelcolor": "#1a1a1a",
        "axes.edgecolor": "#333333",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
    })


PDF_META = {"Creator": "", "Producer": "", "Author": ""}


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def draw_gain(summary):
    set_style()
    rel_lists = {p: list(summary["populations"][p]["relations"].keys()) for p in POPS}
    heights = [len(rel_lists[p]) for p in POPS]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6.9, 5.0),
                             gridspec_kw={"height_ratios": heights, "hspace": 0.22})
    fig.subplots_adjust(left=0.125, right=0.998, top=0.93, bottom=0.1)
    series = [  # model, offset, marker, filled
        ("gcn", 0.22, "o", True, GCN_C),
        ("purge_gcn", 0.0, "o", False, GCN_C),
        ("sage", -0.22, "s", True, SAGE_C),
    ]
    lo, hi = 0.0, 0.0
    for pop in POPS:
        for rel in rel_lists[pop]:
            for m, _, _, _, _ in series:
                g = summary["populations"][pop]["relations"][rel]["gain_over_mlp_pp"][m]
                lo = min(lo, g["mean"] - g["sd"])
                hi = max(hi, g["mean"] + g["sd"])
    pad = 0.05 * (hi - lo)
    for ax, pop in zip(axes, POPS):
        rels = rel_lists[pop]
        n = len(rels)
        ys = np.arange(n)[::-1].astype(float)
        ax.axvline(0.0, color="0.55", lw=0.6, zorder=1)
        for m, dy, marker, filled, color in series:
            means = [summary["populations"][pop]["relations"][r]["gain_over_mlp_pp"][m]["mean"] for r in rels]
            sds = [summary["populations"][pop]["relations"][r]["gain_over_mlp_pp"][m]["sd"] for r in rels]
            ax.errorbar(means, ys + dy, xerr=sds, linestyle="none", marker=marker, markersize=4.2,
                        color=color, markerfacecolor=color if filled else "white",
                        markeredgecolor=color, markeredgewidth=0.9, ecolor=color,
                        elinewidth=0.6, capsize=0, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels(rels)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_xlim(lo - pad, hi + pad)
        ax.xaxis.grid(True, color="0.9", lw=0.5)
        ax.set_axisbelow(True)
        despine(ax)
        ax.set_title(POP_LABEL[pop], loc="left", fontsize=9)
    axes[-1].set_xlabel("Gain in macro-F1 over attribute-only MLP (pp)")
    handles = [
        Line2D([], [], linestyle="none", marker="o", markersize=4.2, color=GCN_C, markeredgecolor=GCN_C,
               label="Neighbour averaging (GCN)"),
        Line2D([], [], linestyle="none", marker="o", markersize=4.2, color=GCN_C, markerfacecolor="white",
               markeredgecolor=GCN_C, markeredgewidth=0.9, label="GCN after pruning"),
        Line2D([], [], linestyle="none", marker="s", markersize=4.2, color=SAGE_C, markeredgecolor=SAGE_C,
               label="Own attributes kept separate (GraphSAGE)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995),
               handletextpad=0.4, columnspacing=1.4)
    fig.savefig(GAIN_PDF, metadata=PDF_META, pad_inches=0.03)
    plt.close(fig)


def draw_ties(summary):
    set_style()
    panels = [("mgtab", "following"), ("mgtab", "shared hashtag"),
              ("honduras", "retweet"), ("honduras", "co-retweet"),
              ("uae", "retweet"), ("uae", "co-retweet")]
    xs = [0.0] + [float(k) for k in ONEWAY_K]
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.3), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.085, right=0.998, top=0.87, bottom=0.14, wspace=0.12, hspace=0.45)
    for ax, (pop, rel) in zip(axes.flat, panels):
        block = summary["oneway"][pop][rel]
        for model, color, marker in (("e5_gcn_full", GCN_C, "o"), ("e5_sage_full", SAGE_C, "s")):
            b = block[model]
            rec0 = b["rec0_pct"]["mean"]
            sym = [rec0] + [b["sym_pct"][k]["mean"] for k in ONEWAY_K]
            one = [rec0] + [b["one_pct"][k]["mean"] for k in ONEWAY_K]
            ax.plot(xs, sym, linestyle="-", color=color, marker=marker, markersize=3.6,
                    markerfacecolor=color, markeredgecolor=color, lw=1.6)
            ax.plot(xs, one, linestyle="--", color=color, marker=marker, markersize=3.6,
                    markerfacecolor="white", markeredgecolor=color, lw=1.6)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks(xs)
        ax.set_xticklabels(["0", "0.5", "1", "2", "4"])
        ax.set_title(f"{POP_LABEL[pop]}: {rel}", loc="left", fontsize=9)
        ax.yaxis.grid(True, color="0.9", lw=0.5)
        ax.set_axisbelow(True)
        despine(ax)
    fig.supxlabel("Injected ties per bot (multiple of degree)", fontsize=9, y=0.03)
    fig.supylabel("Bot recall (%)", fontsize=9, x=0.012)
    handles = [
        Line2D([], [], linestyle="-", marker="o", markersize=3.6, color=GCN_C, label="GCN, two-way ties"),
        Line2D([], [], linestyle="--", marker="o", markersize=3.6, color=GCN_C, markerfacecolor="white",
               label="GCN, one-way ties"),
        Line2D([], [], linestyle="-", marker="s", markersize=3.6, color=SAGE_C, label="GraphSAGE, two-way ties"),
        Line2D([], [], linestyle="--", marker="s", markersize=3.6, color=SAGE_C, markerfacecolor="white",
               label="GraphSAGE, one-way ties"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.995),
               handletextpad=0.4, columnspacing=1.2)
    fig.savefig(TIES_PDF, metadata=PDF_META, pad_inches=0.03)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    store = build_store()
    summary = build_summary(store)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print_summary(summary)
    os.makedirs(FIG_DIR, exist_ok=True)
    draw_gain(summary)
    draw_ties(summary)
    print(f"\nwrote {SUMMARY_PATH}\nwrote {GAIN_PDF}\nwrote {TIES_PDF}")


if __name__ == "__main__":
    main()
