"""Comparison with the methods published in 2026: tables and H6 to H8 of DESIGN_FULL.md.
usage: analyse_sota.py [--partial] FILE.jsonl[.gz] ...   (records of full.py, old and new; seeds 1000 to 1009)
--partial allows unfinished runs: a comparison uses the seeds both sides have, and no verdict is printed."""
import collections, gzip, json, sys
import numpy as np
from scipy import stats
files = [f for f in sys.argv[1:] if f != "--partial"]; PART = "--partial" in sys.argv
OURS, PUB = "aug_all", ("adv", "mps", "rem_p", "otp_s1", "tam", "nul10v")
DET = ("multi", OURS) + PUB + ("mps_aug", "rem_p_aug", "otp", "nul10p", "tam_f")
CLEAN, SH2 = ("clean", 0.0), ("shadow", 2.0)
R = collections.defaultdict(dict)
for f in files:
    for l in (gzip.open(f, "rt") if f.endswith(".gz") else open(f)):
        r = json.loads(l)
        if r["detector"] not in DET: continue
        k = (r["pop"], r["detector"], r["attack"], float(r["strength"]))
        assert r["seed"] not in R[k], ("duplicate", k, r["seed"]); R[k][r["seed"]] = r
ATT = list(dict.fromkeys(k[2:] for k in R)); SEEDS = list(range(1000, 1010))
def val(p, d, a, s, q="recal5", m="escaped"):
    r = R.get((p, d) + a, {}).get(s); return np.nan if r is None or not r.get(q) or r[q].get(m) is None else 100 * r[q][m]
def col(p, d, a, q="recal5", m="escaped"): return np.array([val(p, d, a, s, q, m) for s in SEEDS])
def ci(x):
    x = x[~np.isnan(x)]
    if len(x) < 2: return np.nan, np.nan, np.nan, len(x)
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return x.mean(), x.mean() - h, x.mean() + h, len(x)
def show(t, x):
    m, l, h, n = ci(x); print(f"  {t:62s}{m:7.1f} [{l:6.1f}, {h:6.1f}]  n={n}"); return m, l, h
def removed(p, base, aug, q="recal5"):
    c, h, a = (col(p, d, x, q) for d, x in ((base, CLEAN), (base, SH2), (aug, SH2))); ok = ~np.isnan(c + h + a)
    return 1 - (a - c)[ok].mean() / (h - c)[ok].mean() if ok.any() else np.nan
if not PART:
    for p in ("hond", "uae"):
        for d in DET:
            for a in ATT: assert sorted(R[(p, d) + a]) == SEEDS, ("missing seeds", p, d, a, sorted(R[(p, d) + a]))
verdict = collections.defaultdict(list)
for q in ("recal5", "fpr5", "recal1", "fpr1"):
    for p in ("hond", "uae"):
        print(f"\n######## {p}, threshold {q}")
        for d in ("multi", OURS) + PUB + ("otp", "nul10p", "tam_f"):
            m, l, h = show(f"{'H6 ' if d in PUB[1:] else '   '}{d}: rise clean to shadow 2", col(p, d, SH2, q) - col(p, d, CLEAN, q))
            if d in PUB[1:]: verdict[q, "H6 " + d].append(m >= 10 and l > 0)
        mean = {d: np.nanmean(col(p, d, SH2, q)) for d in PUB if not np.isnan(col(p, d, SH2, q)).all()}
        best = min(mean, key=mean.get)
        for d in mean:
            m, l, h = show(f"{'H7 (best) ' if d == best else '   '}{OURS} minus {d}, shadow 2", col(p, OURS, SH2, q) - col(p, d, SH2, q))
            if d == best: verdict[q, "H7"].append(h < 0)
        for b, g in (("mps", "mps_aug"), ("rem_p", "rem_p_aug")):
            x = removed(p, b, g, q); print(f"  H8 {g}: share of the rise of {b} removed {x:.2f}"); verdict[q, "H8 " + g].append(x >= .5)
            show(f"   {OURS} minus {g}, shadow 2", col(p, OURS, SH2, q) - col(p, g, SH2, q))
for p in ("hond", "uae"):
    for q, m in (("recal5", "escaped"), ("recal5", "missed_payload"), ("recal5", "gen_flag"), ("fpr5", "gen_flag"), ("recal1", "escaped")):
        print(f"\n{p} {q} {m}, % mean (sd)\n{'':11s}" + "".join(f"{d:>13s}" for d in DET))
        for a in ATT:
            xs = [col(p, d, a, q, m) for d in DET]
            print(f"{a[0] + ' ' + str(a[1]):11s}" + "".join(f"{'-':>13s}" if np.isnan(x).all() else f"{np.nanmean(x):6.1f} ({np.nanstd(x, ddof=1):4.1f})" if (~np.isnan(x)).sum() > 1 else f"{np.nanmean(x):13.1f}" for x in xs))
    print("clean AUC:", {d: round(float(np.mean([r["auc"] for r in R[(p, d) + CLEAN].values()])), 3) for d in DET if R.get((p, d) + CLEAN)})
print("\nsupported (both populations needed):" if not PART else "\nunfinished runs, no verdict")
if not PART:
    for k, x in verdict.items(): print(f"  {k[0]:7s}{k[1]:15s}{all(map(bool, x)) and len(x) == 2!s:6s} Honduras {bool(x[0])}, UAE {bool(x[1])}")
