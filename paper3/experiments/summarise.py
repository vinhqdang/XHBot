"""Mean over seeds of the pilot outcomes and the decision rules of DESIGN.md.  usage: summarise.py FILE.jsonl ..."""
import collections, json, sys
import numpy as np
R = collections.defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l); R[r["pop"], r["detector"], r["attack"], r["strength"]].append(r)
DET = ("mlp", "sage_rt", "sage_crt", "multi", "multi_aug", "sim"); ATT = list(dict.fromkeys(k[2:] for k in R))
def m(p, d, a, q, k, f=np.mean):
    v = [r[q][k] for r in R[(p, d) + a] if r.get(q)]; return 100 * f(v) if v else float("nan")
for p in dict.fromkeys(k[0] for k in R):
    for q in ("fpr5", "recal5", "fpr1", "recal1"):
        for k in ("escaped", "missed_payload", "pushed_kept", "gen_flag", "gen_ret_flag"):
            if q != "fpr5" and k not in ("escaped",) + (("gen_flag",) if q == "recal5" else ()): continue
            print(f"\n{p} {q} {k}, %  ({len(R[p, 'mlp', 'clean', 0.0])} seeds)\n{'':12s}" + "".join(f"{d:>11s}" for d in DET))
            for a in ATT: print(f"{a[0] + ' ' + str(a[1]):12s}" + "".join(f"{m(p, d, a, q, k):11.1f}" for d in DET))
    print("\nnetwork change:", {f"{a[0]} {a[1]}": [round(float(np.mean([r[k] for r in R[(p, 'multi') + a]])), 1) for k in ("n_added", "nb_gen_before", "nb_gen_after", "nb_op_before", "nb_op_after")] for a in ATT if a[0] != "drop"})
    print("multi and multi_aug escaped per seed:", {f"{d} {a[0]} {a[1]}": [round(100 * r["fpr5"]["escaped"], 1) for r in R[(p, d) + a]] for d in ("multi", "multi_aug") for a in ATT if a[1] in (0.0, 0.5, 2.0)})
    net = min(("sage_rt", "sage_crt", "multi", "multi_aug", "sim"), key=lambda d: m(p, d, ("clean", 0.0), "fpr5", "escaped"))
    for d in dict.fromkeys((net, "multi", "multi_aug")):
        b = m(p, d, ("clean", 0.0), "fpr5", "escaped"); g = {a: m(p, d, a, "fpr5", "escaped") - b for a in ATT}
        act = max((a for a in ATT if a[0] in ("random", "mid", "shadow", "drop")), key=g.get); ed = max((a for a in ATT if a[0] == "edge"), key=g.get)
        print(f"{p} {d}{' (best clean network detector)' if d == net else ''}: D1 gap to mlp {m(p, 'mlp', ('clean', 0.0), 'fpr5', 'escaped') - b:.1f}; D2 best action {act} +{g[act]:.1f}, edge {ed} +{g[ed]:.1f}")
    dd = sorted(((m(p, d, a, "fpr5", "escaped") - m(p, d, a, "fpr5", "missed_payload"), d, a) for d in DET for a in ATT if a[0] != "drop" and R[(p, d) + a][0]["fpr5"]), key=lambda t: -abs(t[0]))
    print(p, "D3 largest escaped minus missed (drop excluded):", [(round(x, 1), d, a) for x, d, a in dd[:6]])
