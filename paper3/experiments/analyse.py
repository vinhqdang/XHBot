"""Tables and the hypotheses H1 to H5 of DESIGN_FULL.md.  usage: analyse.py FILE.jsonl ..."""
import collections, json, sys
import numpy as np
from scipy import stats
R = collections.defaultdict(dict)
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l); k = (r["pop"], r["detector"], r["attack"], float(r["strength"]))
        assert r["seed"] not in R[k], ("duplicate", k, r["seed"]); R[k][r["seed"]] = r
POP = list(dict.fromkeys(k[0] for k in R)); ATT = list(dict.fromkeys(k[2:] for k in R))
DET = [d for d in ("mlp", "sage_rt", "sage_crt", "multi", "aug_all", "aug_no_random", "aug_no_mid", "aug_no_shadow", "adv", "sim") if any(k[1] == d for k in R)]
def v(p, d, a, m, q="recal5"):
    c = R[(p, d) + a]; return np.array([100 * c[s][q][m] if c[s].get(q) and c[s][q].get(m) is not None else np.nan for s in sorted(c)])
def ci(x):
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return x.mean(), x.mean() - h, x.mean() + h
def show(n, x): m, l, h = ci(x); print(f"  {n:58s}{m:7.1f} [{l:6.1f}, {h:6.1f}]"); return m, l, h
CLEAN, SH2 = ("clean", 0.0), ("shadow", 2.0); FLAT = next(a for a in ATT if a[0] == "flat"); ED = ("edge", 2.0); ok = collections.defaultdict(list)
for p in POP:
    n = len(R[(p, "multi") + CLEAN]); print(f"\n######## {p}: {n} seeds")
    assert all(len(R[(p, d) + a]) == n for d in DET for a in ATT), "unequal seeds"
    e = lambda d, a, m="escaped": v(p, d, a, m)
    m, l, h = show("H1 multi, escaped, shadow 2 minus clean", e("multi", SH2) - e("multi", CLEAN)); ok["H1"].append(m >= 15 and l > 0)
    m, l, h = show("H2 multi, shadow 2, escaped minus accounts missed", e("multi", SH2) - e("multi", SH2, "missed_payload")); ok["H2"].append(m >= 5 and l > 0)
    show("   the same under flat 2", e("multi", FLAT) - e("multi", FLAT, "missed_payload"))
    rise = e("multi", SH2) - e("multi", CLEAN); left = e("aug_no_shadow", SH2) - e("multi", CLEAN)
    m, l, h = show("H3 rise left with aug_no_shadow", left); print(f"     removed share of the mean rise {1 - left.mean() / rise.mean():.2f}"); ok["H3"].append(1 - left.mean() / rise.mean() >= .5)
    show("H4 aug_all minus adv, shadow 2", e("aug_all", SH2) - e("adv", SH2)); show("   aug_no_shadow minus adv, shadow 2", e("aug_no_shadow", SH2) - e("adv", SH2))
    m, l, h = show("H5 multi, edge 2 minus shadow 2", e("multi", ED) - e("multi", SH2)); ok["H5"].append(abs(m) >= 10 and (l > 0 or h < 0))
    for x, t in (("random", "aug_no_random"), ("mid", "aug_no_mid")): show(f"   {t} minus aug_all under {x} 2 (unseen against seen)", e(t, (x, 2.0)) - e("aug_all", (x, 2.0)))
    for q, m in (("recal5", "escaped"), ("recal5", "missed_payload"), ("recal5", "escaped_hiders"), ("fpr5", "escaped"), ("fpr1", "escaped"), ("recal1", "escaped"), ("recal5", "pushed_kept"), ("fpr5", "gen_flag"), ("fpr5", "gen_ret_flag"), ("recal5", "gen_flag")):
        print(f"\n{p} {q} {m}, % mean (sd)\n{'':11s}" + "".join(f"{d:>14s}" for d in DET))
        for a in ATT: print(f"{a[0] + ' ' + str(a[1]):11s}" + "".join(f"{x.mean():7.1f} ({x.std(ddof=1):4.1f})" if not np.isnan(x).any() else f"{'-':>14s}" for x in (v(p, d, a, m, q) for d in DET)))
    print("\nclean macro-F1:", {d: round(100 * np.mean([r["macro_f1_clean"] for r in R[(p, d) + CLEAN].values()]), 1) for d in DET})
print("\nsupported (both populations needed):", {k: (all(map(bool, x)) and len(x) == 2, list(map(bool, x))) for k, x in ok.items()})
