"""Print the LaTeX rows of the two defence tables from records/defence_*.jsonl."""
import json, os, statistics as st
from scipy.stats import wilcoxon
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records")
REL = [("mgtab", "following", "MGTAB following"), ("mgtab", "shared hashtag", "MGTAB shared hashtag"), ("honduras", "retweet", "Honduras retweet"),
       ("honduras", "co_retweet", "Honduras co-retweet"), ("uae", "retweet", "UAE retweet"), ("uae", "co_retweet", "UAE co-retweet")]
Q = ["f1", "rec_clean", "rec_one1", "rec_one4", "rec_one16", "rec_hard4", "rec_two4", "rec_cut", "fpr_clean", "fpr_two4"]
LAB = {"mlp": "MLP", "sage": "GraphSAGE", "sage_aug": "\\;\\;+ added ties", "both": "two aggregators", "both_aug": "\\;\\;+ added ties",
       "sum": "sum", "max": "maximum", "mono": "monotone, 1 round", "mono2": "monotone, 2 rounds"}


def load(*names):
    d = {}
    for n in names:
        p = os.path.join(R, n)
        if os.path.exists(p):
            for line in open(p):
                r = json.loads(line); d[r["pop"], r["rel"], r["seed"], r["model"]] = r
    return d


def vals(d, pop, rel, m, q): return [d[k][q] for k in sorted(d) if k[0] == pop and k[1] == rel and k[3] == m]


def row(name, cells): return name + " & " + " & ".join(cells) + " \\\\"


def mean_rows(d, models):
    return [row(LAB[m], ["%.1f" % st.mean(st.mean(vals(d, a, b, m, q)) for a, b, _ in REL) for q in Q]) for m in models]


if __name__ == "__main__":
    full, pilot = load("defence_full.jsonl", "defence_explore.jsonl"), load("defence_pilot.jsonl", "defence_pilot2.jsonl")
    ms = [m for m in LAB if any(k[3] == m for k in full)]
    for a, b, t in REL:
        print("\\multicolumn{11}{@{}l}{\\emph{%s}}\\\\" % t)
        for m in ms: print(row(LAB[m], ["%.1f" % st.mean(vals(full, a, b, m, q)) for q in Q]))
    print("MEAN"); print(*mean_rows(full, ms), sep="\n")
    print("PILOT"); print(*mean_rows(pilot, LAB), sep="\n")
    for x, y in (("sage_aug", "mlp"), ("sage_aug", "sage"), ("both_aug", "mlp"), ("both_aug", "sage_aug")):
        if x not in ms: continue
        for q in Q:
            o = []
            for a, b, t in REL:
                z = [i - j for i, j in zip(vals(full, a, b, x, q), vals(full, a, b, y, q))]
                o.append("%s %+.1f %d/10 p=%.3f" % (t, st.mean(z), sum(i > 0 for i in z), wilcoxon(z).pvalue if any(z) else 1))
            print(x, "-", y, q, "|", " | ".join(o))
    for m in ms: print("SD at 4x", m, ["%s %.1f" % (t, st.stdev(vals(full, a, b, m, "rec_one4"))) for a, b, t in REL])
