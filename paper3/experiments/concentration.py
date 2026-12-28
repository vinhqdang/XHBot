"""How unequal activity turns missed accounts into escaped payload.  usage: DATA_DIR=... concentration.py > records/concentration.json

E - M = rho * CV * sqrt(M (1 - M)), with E escaped payload, M share of missed accounts (accounts with payload), CV = coefficient of
variation of the payload sizes n (denominator N), rho = correlation of being missed and n. For a given M, E lies between the payload
share of the M N least active and of the M N most active accounts. E and M come from records, n and the split from the data."""
import gzip, json, os
import numpy as np
import pilot as P
R = {}
for f in ("full_main", "full_adv", "full_sota"):
    for l in gzip.open(os.path.join(P.HERE, "records", f + ".jsonl.gz"), "rt"):
        r = json.loads(l)
        if r["attack"] in ("clean", "shadow", "flat") and r["strength"] in (0, 2): R[r["pop"], r["detector"], r["attack"], r["seed"]] = r["recal5"]
out = {}
for pop in ("hond", "uae"):
    d = np.load(os.path.join(P.DATA_DIR, f"{pop}_rec.npz")); rec = {k: d[k] for k in ("acc", "item", "n_items", "y")}; y = rec["y"]
    n_all = np.bincount(P.pair_codes(rec) // (int(rec["n_items"]) + 1), minlength=len(y)); rows, det, low, high = [], {}, [], []; x = np.linspace(0, 1, 101)
    for s in range(1000, 1010):
        te = P.split(y, s)[2]; n = np.sort(n_all[te[(y[te] == 1) & (n_all[te] > 0)]]).astype(float); N = n.size
        L = np.r_[0, np.cumsum(n)] / n.sum(); g = np.arange(N + 1) / N
        cv = n.std() / n.mean(); gini = 1 - 2 * np.trapezoid(L, g); top = 1 - np.interp(.9, g, L)
        rows.append((N, cv, gini, top)); low.append(np.interp(x, g, L)); high.append(1 - np.interp(1 - x, g, L))
        for (p, dd, a, ss), q in R.items():
            if p != pop or ss != s: continue
            E, M = q["escaped"], q["missed_payload"]; lo, hi = np.interp(M, g, L), 1 - np.interp(1 - M, g, L)
            assert lo - 1e-6 <= E <= hi + 1e-6, (pop, dd, a, s, lo, E, hi)
            rho = (E - M) / (cv * (M * (1 - M)) ** .5) if 0 < M < 1 else None
            det.setdefault(f"{dd}|{a}", []).append((M, E, lo, hi, rho))
    mean = lambda v: [round(float(np.mean([z for z in c if z is not None])), 4) if any(z is not None for z in c) else None for c in zip(*v)]
    out[pop] = {"n_cv_gini_top10": mean(rows), "x": x.tolist(), "low": np.mean(low, 0).round(4).tolist(), "high": np.mean(high, 0).round(4).tolist(), "M_E_low_high_rho": {k: mean(v) for k, v in sorted(det.items())}}
print(json.dumps(out))
