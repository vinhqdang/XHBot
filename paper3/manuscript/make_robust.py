"""Robustness tables and the figure over the false-positive rate, from ../experiments/records/robust.jsonl.gz.  usage: make_robust.py"""
import collections, gzip, json, os
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("pdf")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); POP = {"hond": "Honduras", "uae": "UAE"}
D, META = collections.defaultdict(dict), collections.defaultdict(list)
for l in gzip.open(os.path.join(H, "..", "experiments", "records", "robust.jsonl.gz"), "rt"):
    r = json.loads(l)
    if "det" in r: D[r["pop"], r["config"], r["det"], r["cond"]][r["seed"]] = r
    else: META[r["pop"], r["config"], "share" if "share" in r else "size"].append(r)
def v(p, cfg, d, c, m="E", q="recal5", pay=None):
    x = D[p, cfg, d, c]; return np.array([100 * (x[i][q][m] if pay is None else x[i]["pay" + q[-1]][pay][m]) for i in sorted(x)])
def ci(x): h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return x.mean(), x.mean() - h, x.mean() + h
def num(x): s = f"{x:.1f}"; return f"${'0.0' if s == '-0.0' else s}$"
def iv(x): m, l, h = ci(x); return f"{num(m)} [{num(l)}, {num(h)}]"
def mu(x): return f"{x.mean():.1f}"
def out(n, s): open(os.path.join(H, n), "w").write(s + "\n")
def tbl(cap, lab, cols, body, tc="3pt"): return f"\\begin{{table}}[!htbp]\n\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{{tc}}}\n\\caption{{{cap}}}\n\\label{{{lab}}}\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n{body}\\botrule\n\\end{{tabular}}\n\\end{{table}}"
ROWS = [("Main analysis", "ref", None), None, ("\\emph{Payload}",), ("campaign hashtag", "ref", "camp"), ("$\\ge2$ operation accounts", "ref", "op2"), ("$\\ge5$ operation accounts", "ref", "op5"), None,
        ("\\emph{Population}",), ("hashtags from training only", "poptrain", None), ("no hashtag filter", "popall", None), None,
        ("\\emph{Networks}",), ("$u_{\\max}=50$", "umax50", None), ("$u_{\\max}=200$", "umax200", None), ("$q=25$", "q25", None), ("$q=100$", "q100", None), ("weighted links", "weighted", None), ("24-hour window", "win24", None), None,
        ("\\emph{Operation labels retained}",), ("10\\%", "know10", None), ("25\\%", "know25", None), ("50\\%", "know50", None), None,
        ("\\emph{Transfer}",), ("temporal: network only", "time", None), ("temporal: restricted training", "prospective", None), ("cross-operation transfer", "cross", None)]
def fmt(p, c, pay, q="recal5"):
    if not D[p, c, "multi", "shadow2"]: return " & -- & -- & -- & --", None
    a, b, e = (v(p, c, *k, q=q, pay=pay) for k in (("multi", "clean"), ("multi", "shadow2"), ("aug", "shadow2"))); r, g = ci(b - a), ci(b - e)
    s = iv(b - e) if abs(g[1]) >= .05 else "${:.2f}$ [${:.2f}$, ${:.2f}$]".format(*g); return f" & {mu(a)} & {mu(b)} & {mu(e)} & {s}", (r, g, len(a))
def rob(q):
    b = " & \\multicolumn{4}{c}{Honduras} & \\multicolumn{4}{c}{UAE} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n & \\multicolumn{2}{c}{Multi} & Aug & & \\multicolumn{2}{c}{Multi} & Aug & \\\\\nVariant & none & hides & hides & benefit & none & hides & hides & benefit \\\\\n\\midrule\n"
    for x in ROWS:
        if x is None: b += "\\addlinespace\n"; continue
        if len(x) == 1: b += f"\\multicolumn{{9}}{{@{{}}l}}{{{x[0]}}}\\\\\n"; continue
        c = [fmt(p, x[1], x[2], q) for p in POP]; b += x[0] + "".join(t for t, _ in c) + " \\\\\n"
        for p, (_, s) in zip(POP, c):
            if s: print(q, p, x[0], "n", s[2], "rise %.1f [%.1f, %.1f]" % s[0], "benefit %.1f [%.1f, %.1f]" % s[1], "" if s[0][1] > 0 and s[1][1] > 0 else "FAILS")
    return b
CAP = r"Escaped payload in percent under changed settings, at the %s threshold: \emph{Multi} when nobody hides and under \emph{shadow} with $c=2$, \emph{Aug} under \emph{shadow}, and the benefit of \emph{Aug} (\emph{Multi} minus \emph{Aug} under hiding, in points with 95\%% $t$ interval, paired by run). Means over ten runs for the main analysis and the payload definitions, over five runs for the others. \emph{Network only} keeps the profiles and accounts of the full period; \emph{restricted training} takes the training networks, the training attributes and the choice of accounts from records before the cut."
out("tab_robust.tex", tbl(CAP % "reset 5\\%", "tab:robust", "@{}lrrrlrrrl@{}", rob("recal5"), "2.2pt"))
out("tab_robust1.tex", tbl(CAP % "reset 1\\%", "tab:robustone", "@{}lrrrlrrrl@{}", rob("recal1"), "2.2pt"))
# the same contrasts at the thresholds set before hiding, as a text file
b = "Contrasts of the robustness rule at thresholds fixed before hiding: percentage points, 95% t interval, paired by run.\nrise: Multi, shadow c=2 minus no hiding; benefit: Multi minus Aug under shadow c=2.\n"
for q, t in (("fpr5", "fixed 5%"), ("fpr1", "fixed 1%")):
    for x in ROWS:
        if x is None or len(x) == 1 or x[2] is not None: continue
        for p in POP:
            r, g, n = fmt(p, x[1], x[2], q)[1]; b += f"{t} | {p} | {x[0] + (' of labels retained' if x[1].startswith('know') else '')} | n={n} | rise {r[0]:.1f} [{r[1]:.1f}, {r[2]:.1f}] | benefit {g[0]:.1f} [{g[1]:.1f}, {g[2]:.1f}]\n"
open(os.path.join(H, "..", "experiments", "records", "robust_fixed.txt"), "w").write(b.replace("\\%", "%").replace("$", "").replace("\\max", "max"))
# both contrasts of the robustness rule, at both reset thresholds
b = " & \\multicolumn{2}{c}{Honduras} & \\multicolumn{2}{c}{UAE} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nVariant & rise of Multi & benefit of Aug & rise of Multi & benefit of Aug \\\\\n"
def ivs(c): return iv2(c) if abs(c[1]) < .05 else f"{num(c[0])} [{num(c[1])}, {num(c[2])}]"
def iv2(c): return "${:.2f}$ [${:.2f}$, ${:.2f}$]".format(*c)
for q, t in (("recal5", "Threshold reset, 5\\%"), ("recal1", "Threshold reset, 1\\%")):
    b += f"\\midrule\n\\multicolumn{{5}}{{@{{}}l}}{{{t}}}\\\\\n"
    for x in ROWS:
        if x is None or len(x) == 1: continue
        z = [fmt(p, x[1], x[2], q)[1] for p in POP]; b += x[0].replace("10\\%", "10\\% retained").replace("25\\%", "25\\% retained").replace("50\\%", "50\\% retained") + "".join(f" & {ivs(r)} & {ivs(g)}" for r, g, _ in z) + " \\\\\n"
out("tab_robust_ci.tex", tbl(r"The two contrasts of the rule for robustness, in percentage points with 95\% $t$ intervals, paired by run and not adjusted for multiple comparisons. Rise of \emph{Multi}: escaped payload under \emph{shadow} with $c=2$ minus escaped payload without hiding. Benefit of \emph{Aug}: escaped payload of \emph{Multi} minus that of \emph{Aug}, both under hiding. A conclusion counts as robust to a variant if both intervals lie above zero in both operations. Ten runs for the main analysis and the payload definitions, five for the others.", "tab:robustci", "@{}lllll@{}", b, "1.8pt"))
# three outcomes under the payload definitions
PD = [("all retweets", "all"), ("campaign hashtag", "camp"), ("$\\ge2$ operation accounts", "op2"), ("$\\ge5$ operation accounts", "op5")]
b = " & \\multicolumn{3}{c}{Multi} & \\multicolumn{3}{c}{Aug} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nPayload & $M$ & $E$ & $C$ & $M$ & $E$ & $C$ \\\\\n"
for p in POP: b += f"\\midrule\n\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{POP[p]}}}}}\\\\\n" + "".join(n + "".join(f" & {mu(v(p, 'ref', d, 'shadow2', 'M', pay=k))} & {mu(v(p, 'ref', d, 'shadow2', pay=k))} & {iv(v(p, 'ref', d, 'shadow2', 'C', pay=k))}" for d in ("multi", "aug")) + " \\\\\n" for n, k in PD)
out("tab_robust_pay.tex", tbl(r"Three outcomes under hiding (\emph{shadow}, $c=2$) for four definitions of the payload, in percent at the reset 5\% threshold: accounts missed $M$ among those with payload under the definition, escaped payload $E$ and coverage $C$. Means over ten runs, for $C$ with 95\% $t$ intervals. The limits of two and five accounts are counted over all operation accounts of the population, whereas the numbers of amplifiers per tweet in Section~\ref{sec:exp-coverage} are counted over the test accounts only.", "tab:robustpay", "@{}lrrlrrl@{}", b, "4pt"))
# from added links to rebuilt networks
ST = [("clean", "nobody hides"), ("edge", "links as in the literature"), ("one_way", "+ per network as many as hiding creates"), ("two_way", "+ in both directions"), ("partners", "+ with the same partners"), ("shadow2", "rebuilt networks")]
b = " & \\multicolumn{2}{c}{Honduras} & \\multicolumn{2}{c}{UAE} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nCondition & Multi & Aug & Multi & Aug \\\\\n"
for q, t in (("recal5", "Threshold reset, 5\\%"), ("fpr5", "Threshold fixed, 5\\%")):
    b += f"\\midrule\n\\multicolumn{{5}}{{@{{}}l}}{{{t}}}\\\\\n" + "".join(n + "".join(f" & {mu(v(p, 'ref', d, c, q=q))} / {mu(v(p, 'ref', d, c, 'FPR', q))}" for p in POP for d in ("multi", "aug")) + " \\\\\n" for c, n in ST)
out("tab_ladder.tex", tbl(r"From added links to rebuilt networks: payload escaped / genuine test accounts flagged, in percent, means over ten runs. The second row adds two one-way links per original retweet in the retweet and co-retweet networks (\emph{ties} 2). The next rows bring the links closer to those of hiding step by step: in each of the five networks as many links per account as hiding creates there, but with random genuine partners; the same links in both directions; and the partners that hiding creates. The last row also contains all other changes to the networks.", "tab:ladder", "@{}lrrrr@{}", b, "4pt"))
# which network carries the effect
NN = ("retweet", "mention", "reply", "co-retweet", "shared hashtag"); b = " & \\multicolumn{2}{c}{Honduras} & \\multicolumn{2}{c}{UAE} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nNetwork & only this one & all others & only this one & all others \\\\\n\\midrule\n"
b += "".join(n + "".join(f" & {mu(v(p, 'ref', 'multi', c + str(r)))}" for p in POP for c in ("only", "but")) + " \\\\\n" for r, n in enumerate(NN)) + "\\addlinespace\nall five" + "".join(f" & \\multicolumn{{2}}{{c}}{{{mu(v(p, 'ref', 'multi', 'shadow2'))}}}" for p in POP) + " \\\\\n"
out("tab_layers.tex", tbl(r"Escaped payload in percent for \emph{Multi} when only some networks reflect the hiding (\emph{shadow}, $c=2$): the named network is rebuilt and the others are left as they were, or the reverse. Means over ten runs, threshold reset at the nominal 5\% rate.", "tab:layers", "@{}lrrrr@{}", b, "6pt"))
# escaped payload over the observed false-positive rate
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "axes.edgecolor": "#666666", "xtick.color": "#444444", "ytick.color": "#444444", "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
for x, p in zip(ax, POP):
    x.grid(axis="y", color="#e3e3e3", lw=.5); x.set_axisbelow(True)
    for d, n, c in (("multi", "Multi", "#257de0"), ("aug", "Aug", "#00b894")):
        for cond, t, ls, m in (("clean", "nobody hides", ":", "o"), ("shadow2", "accounts hide", "-", "s")):
            z = 100 * np.array([[k[1:] for k in D[p, "ref", d, cond][i]["curve"] if .0025 <= k[0] <= .2] for i in sorted(D[p, "ref", d, cond])])  # run, rate, (FPR, E, M)
            f = z[:, :, 0].mean(0); e = np.array([ci(z[:, j, 1]) for j in range(z.shape[1])]); x.fill_between(f, np.clip(e[:, 1], 0, 100), np.clip(e[:, 2], 0, 100), color=c, alpha=.15, lw=0)
            x.plot(f, e[:, 0], color=c, ls=ls, marker=m, ms=3, lw=1.3, mfc="white" if cond == "clean" else c, label=f"{n}, {t}", clip_on=False)
            print(p, d, cond, " ".join(f"{a:.2f}:{b_:.1f}" for a, b_ in zip(f, e[:, 0])))
    x.set_xscale("log"); x.set_xticks((.3, 1, 3, 10, 20), ("0.3", "1", "3", "10", "20")); x.minorticks_off(); x.set_title(POP[p], fontsize=8); x.set_xlabel("genuine test accounts flagged (%)"); x.set_ylim(0, 100)
ax[0].set_ylabel("escaped payload (%)"); fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=7); fig.tight_layout(rect=(0, .07, 1, 1))
fig.savefig(os.path.join(H, "figures", "curves.pdf"), metadata={"Creator": None, "Producer": None, "CreationDate": None})
# further numbers for the text
for p in POP:
    for d in ("multi", "aug"):
        for c, base in (("clean_tie", "clean"), ("shadow2_tie", "shadow2")):
            T = np.array([v(p, "ref", d, f"{c}{j}") for j in range(1, 6)]); print(p, d, c, "SD over tie-breaks (mean over runs) %.2f, max %.2f; SD over runs %.2f" % (T.std(0, ddof=1).mean(), T.std(0, ddof=1).max(), v(p, "ref", d, base).std(ddof=1)))
    s = META[p, "ref", "share"]; print(p, "jaccard clean/hidden x co-retweet/hashtag", np.mean([x["jac"] for x in s], 0).round(3).tolist())
    print(p, "payload shares [retweets, items]", {k: np.mean([x["share"][k] for x in s], 0).round(3).tolist() for k in s[0]["share"]})
    print(p, "nb", {k: np.mean([x["nb"][k] for x in s], 0).round(1).tolist() for k in s[0]["nb"]}, "mean of ratios", {h: np.mean([x["mean_share"][h] for x in s], 0).round(3).tolist() for h in ("clean", "hid")})
    for c in ("ref", "poptrain", "popall"): print(p, c, [(x["n_op"], x["n_gen"]) for x in META[p, c, "size"]])
    for pay in ("all", "camp", "op2", "op5"): print(p, pay, *(f"{d} {c} M {mu(v(p, 'ref', d, c, 'M', pay=pay))} E {mu(v(p, 'ref', d, c, pay=pay))} C {mu(v(p, 'ref', d, c, 'C', pay=pay))};" for d in ("multi", "aug") for c in ("clean", "shadow2")))
    for c in ("early_clean",):
        if D[p, "time", "multi", c]: print(p, c, mu(v(p, "time", "multi", c)), mu(v(p, "time", "aug", c)))
