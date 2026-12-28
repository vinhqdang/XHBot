"""Paired contrasts for the hypotheses, item coverage, realised budgets.  usage: contrasts.py > records/contrasts.txt

For H1, H2, H3, H5, H6, H7 and H8 the quantity named in the hypothesis is computed per seed, so that its interval carries the
uncertainty of every part. Column "margin": one-sided p value for a value beyond the margin of the hypothesis (doubled for H4 and H5, which predicted no direction); "zero": two-sided p
value against zero. Holm correction within each table over both operations and all rows."""
import collections, gzip, json, os
import numpy as np
from scipy import stats
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records")
R = {}
for f in ("full_main", "full_adv", "full_sota"):
    for l in gzip.open(f"{D}/{f}.jsonl.gz", "rt"):
        r = json.loads(l); R.setdefault((r["pop"], r["detector"], r["attack"], float(r["strength"])), {})[r["seed"]] = r
SH, CL, FL, ED = ("shadow", 2.0), ("clean", 0.0), ("flat", 2.0), ("edge", 2.0)
def v(p, d, a, m="escaped", q="recal5"):
    c = R[(p, d) + a]; assert len(c) == 10, (p, d, a); return np.array([100 * c[s][q][m] for s in sorted(c)])
def ci(x):
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return x.mean(), x.mean() - h, x.mean() + h
def pm(x, margin, two=False): return min(1, (1 + two) * stats.ttest_1samp(x, margin, alternative="greater").pvalue)  # two: direction not predicted (H4, H5)
def holm(p):
    o = np.argsort(p); a = np.empty(len(p)); a[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * np.array(p)[o])); return a
def rows(q):
    out = []
    for p in ("hond", "uae"):
        e = lambda d, a, m="escaped": v(p, d, a, m, q)
        add = lambda n, x, m: out.append((p, n, x, m))
        add("H1 rise of Multi", e("multi", SH) - e("multi", CL), 15)
        add("H2 escaped minus accounts missed", e("multi", SH) - e("multi", SH, "missed_payload"), 5)
        add("H3 removed minus half of the rise (no shadow)", (e("multi", SH) - e("aug_no_shadow", SH)) - (e("multi", SH) - e("multi", CL)) / 2, 0)
        add("H4 Adv minus Aug", e("adv", SH) - e("aug_all", SH), 0)
        x = e("multi", SH) - e("multi", ED); add("H5 cover minus added links (abs. margin 10)", x if x.mean() > 0 else -x, 10)
        for d, n in (("mps", "MPS"), ("rem_p", "ReMi"), ("otp_s1", "OTP-1"), ("tam", "Time"), ("nul10v", "Null-V")):
            add(f"H6 rise of {n}", e(d, SH) - e(d, CL), 10)
        for d, n in (("mps", "MPS"), ("rem_p", "ReMi"), ("otp_s1", "OTP-1"), ("tam", "Time"), ("nul10v", "Null-V"), ("adv", "Adv")):
            add(f"H7 {n} minus Aug", e(d, SH) - e("aug_all", SH), 0)
        for d, n in (("mps", "MPS"), ("rem_p", "ReMi")):
            add(f"H8 {n}: removed minus half of the rise", (e(d, SH) - e(d + "_aug", SH)) - (e(d, SH) - e(d, CL)) / 2, 0)
    return out
if __name__ == "__main__":
    print("detectors:", sorted({k[1] for k in R}))
    for q in ("recal5", "fpr5", "recal1", "fpr1"):
        rr = rows(q); z = [stats.ttest_1samp(x, 0).pvalue for *_, x, _ in rr]; m = [pm(x, g, n[:2] in ("H4", "H5")) for _, n, x, g in rr]; hz, hm = holm(z), holm(m)
        print(f"\n== {q}: points, mean [95% CI] | zero: p, Holm | margin: p, Holm")
        for (p, n, x, g), a, b, c, d in zip(rr, z, hz, m, hm):
            t = ci(x); print(f"{p:5s}{n:48s}{t[0]:7.1f} [{t[1]:6.1f},{t[2]:6.1f}] | {a:.4f} {b:.4f} | >{g:<3d} {c:.4f} {d:.4f}")
    print("\n== distinct tweets with an unflagged amplifier, escaped, accounts missed (reset 5%)")
    for p in ("hond", "uae"):
        for d in ("mlp", "multi", "aug_all", "adv", "mps", "rem_p", "otp_s1", "tam", "nul10v", "mps_aug", "rem_p_aug"):
            for a in (CL, SH):
                print(f"{p:5s}{d:10s}{a[0]:7s}" + "  ".join("%s %5.1f [%5.1f,%5.1f]" % ((k,) + ci(v(p, d, a, k))) for k in ("pushed_kept", "escaped", "missed_payload", "gen_flag")))
    print("\n== realised budgets: cover retweets added, equal budget relative to proportional")
    for p in ("hond", "uae"):
        g = lambda a: np.array([R[(p, "multi") + a][s]["n_added"] for s in sorted(R[(p, "multi") + a])], float)
        print(p, "flat/shadow", ci(100 * (g(FL) / g(SH) - 1)), "shortfall flat", [R[(p, "multi") + FL][s]["shortfall"] for s in range(1000, 1010)])
