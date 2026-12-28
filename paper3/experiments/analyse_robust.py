"""Summary of the robustness runs (DESIGN_ROBUST.md).  usage: analyse_robust.py RUNDIR > records/robust.jsonl
One line per run, detector and condition: accounts missed M, escaped payload E, coverage C and genuine accounts flagged FPR under the
four thresholds; for reference runs also the payload definitions and E over the nominal rate."""
import glob, json, os, sys
import numpy as np
Q = {"5": .95, "1": .99}; RATES = (.001, .0025, .005, .01, .02, .03, .05, .075, .1, .15, .2)
def out(z, det, cond, lim, pay=None):
    y, te, al = z["y"], z["te"], z[f"alive|{cond}"]; op = te[y[te] == 1]; gen = te[y[te] == 0]; s = z[f"s|{det}|{cond}"]; un = s <= lim; n = al[op]
    r = {"E": n[un[op]].sum() / n.sum(), "M": un[op][n > 0].mean(), "FPR": 1 - un[gen].mean()}
    if pay is not None:
        a, it = pay; r["E"] = un[a].mean(); r["C"] = np.unique(it[un[a]]).size / np.unique(it).size
        k = np.bincount(np.unique(a, return_inverse=True)[1]); r["M"] = un[np.unique(a)].mean()
    return {k: round(float(v), 6) for k, v in r.items()}
def thr(z, det, cond, q):
    v = z["va"]; return float(np.quantile(z[f"s|{det}|{cond}"][v[z["y"][v] == 0]], q))
np.seterr(invalid="ignore")
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.npz"))):
    z = np.load(f); z = {k: z[k] for k in z.files}; pop, seed, cfg = str(z["pop"]), int(z["seed"]), str(z["config"]); ref = cfg == "ref"
    y = z["y"]; base = {"pop": pop, "seed": seed, "config": cfg}
    print(json.dumps({**base, "n_op": int(y.sum()), "n_gen": int((y == 0).sum()), "test_op": int(y[z["te"]].sum()), "payload": int(z["alive|clean"][z["te"][y[z["te"]] == 1]].sum())}))
    pays = {}
    if ref:
        a, it, nop = z["pay_acc"], z["pay_item"], z["pay_nop"]; test_k = np.bincount(it)[it]
        pays = {"all": np.ones(a.size, bool), "camp": z["pay_camp"], "op2": nop >= 2, "op5": nop >= 5, "single": test_k == 1, "multi2": test_k >= 2, "multi5": test_k >= 5}
        print(json.dumps({**base, "share": {k: [round(float(m.mean()), 4), int(np.unique(it[m]).size)] for k, m in pays.items()}, "jac": z["jac"].mean(0).round(4).tolist(),
            "nb": {f"{c}_{h}": z[f"nb_{c}_{h}"].mean(1).round(3).tolist() for c in ("gen", "op") for h in ("clean", "hid")},
            "mean_share": {h: [round(float(np.mean((g / (g + o))[g + o > 0])), 4) for g, o in zip(z[f"nb_gen_{h}"].astype(float), z[f"nb_op_{h}"].astype(float))] for h in ("clean", "hid")}}))
    for key in z:
        if key[:2] != "s|": continue
        _, d, c = key.split("|"); ref_c = "early_clean" if c == "early_clean" else "clean"; r = {**base, "det": d, "cond": c}
        for t, q in Q.items():
            r["recal" + t], r["fpr" + t] = out(z, d, c, thr(z, d, c, q)), out(z, d, c, thr(z, d, ref_c, q))
            if ref and c in ("clean", "shadow2"): r["pay" + t] = {k: out(z, d, c, thr(z, d, c, q), (a[m], it[m])) for k, m in pays.items()}
        if c in ("clean", "shadow2"): r["curve"] = [[x, *(out(z, d, c, thr(z, d, c, 1 - x))[k] for k in ("FPR", "E", "M"))] for x in RATES]
        print(json.dumps(r))
