"""Summarise records/fixed_inputs.jsonl (Amendment 7): differences from own attributes, sign agreement, table rows."""
import collections, json, os, statistics as st
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records")
P = json.load(open(os.path.join(HERE, "summary.json")))["populations"]
D = collections.defaultdict(dict)
for line in open(os.path.join(HERE, "fixed_inputs.jsonl")):
    r = json.loads(line)
    k = (r["pop"], r["rel"].replace("co_retweet", "co-retweet").replace("shared_hashtag", "shared hashtag"))
    assert r["seed"] not in D[k]
    D[k][r["seed"]] = r
assert len(D) == 17 and all(len(v) == 10 for v in D.values())
gain = lambda k, c, i, m: st.mean(r[f"{c}_{i}_{m}"] - r[f"{c}_own_{m}"] for r in D[k].values())
for pop in P:
    for rel, v in P[pop]["relations"].items():
        k, q = (pop, rel), v["predictors"]
        print(pop, rel, "crit %.2f" % q["crit_meas"]["mean"], "n %d" % st.mean(r["n_test"] for r in D[k].values()),
              *["%s/%s %s" % (c, m, " ".join("%+.1f" % gain(k, c, i, m) for i in ("nbr", "mix", "cat")))
                for c in ("linear", "mlp") for m in ("f1", "bacc")], sep=" | ")
for c in ("linear", "mlp"):
    for m in ("f1", "bacc"):
        for i in ("nbr", "mix", "cat"):
            g = {k: gain(k, c, i, m) for k in D}
            q = lambda k: P[k[0]]["relations"][k[1]]["predictors"]
            right = [k for k in g if (q(k)["crit_meas"]["mean"] > 1) == (g[k] > 0)]
            hadj = sum((q(k)["h_adj"]["mean"] > 0) == (g[k] > 0) for k in g)
            print(c, m, i, f"criterion {len(right)}/17 h_adj {hadj}/17 range {min(g.values()):+.1f} {max(g.values()):+.1f}",
                  "wrong:", [k for k in g if k not in right] if i != "cat" else "")
