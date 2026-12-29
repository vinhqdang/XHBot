"""Tables and figures of the manuscript, from ../experiments/records.  usage: make_results.py"""
import collections, gzip, json, os
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("pdf")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); REC = os.path.join(H, "..", "experiments", "records")
D = collections.defaultdict(dict)
for f in ("full_main", "full_adv", "full_sota"):
    for l in gzip.open(os.path.join(REC, f + ".jsonl.gz"), "rt"):
        r = json.loads(l); k = r["pop"], r["detector"], r["attack"], float(r["strength"]); assert r["seed"] not in D[k], (f, k, r["seed"]); D[k][r["seed"]] = r
SEEDS = range(1000, 1010); POP = {"hond": "Honduras", "uae": "UAE"}
def v(p, d, a, s=0., m="escaped", q="recal5"): return np.array([100 * D[p, d, a, s][i][q][m] for i in SEEDS])
def ci(x):
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return x.mean(), x.mean() - h, x.mean() + h
def num(x, n=1): s = f"{x:.{n}f}"; s = s[1:] if float(s) == 0 and s[0] == "-" else s; return f"${s}$"
def iv(x): m, l, h = ci(x); return f"{num(m)} [{num(l)}, {num(h)}]"
def cell(x): return f"{x.mean():.1f} ({x.std(ddof=1):.1f})"
def mu(x): return f"{x.mean():.1f}"
def na(p, d, a, s, q): return any(D[p, d, a, s][i][q] is None for i in SEEDS)  # no metric (no edges), printed as --
def out(n, s): open(os.path.join(H, n), "w").write(s + "\n")
MAIN = [("mlp", "MLP"), ("sim", "Simil."), ("sage_rt", "SAGE-R"), ("sage_crt", "SAGE-C"), ("multi", "Multi"), ("adv", "Adv"), ("aug_all", "Aug")]
ROWS = [("clean", 0., "none"), None] + [x for g in (("random", "random"), ("mid", "mid"), ("shadow", "shadow"), ("target", "target")) for x in [(g[0], s, f"{g[1]} {s:g}") for s in (.5, 1., 2.)]] \
    + [("shadow", 4., "shadow 4"), None, ("flat", 2., "shadow 2, equal"), ("part25", 2., "shadow 2, 25\\%"), ("part50", 2., "shadow 2, 50\\%"), ("drop", .5, "drop half"), None] + [("edge", s, f"ties {s:g}") for s in (.5, 1., 2.)]
def big(q, cap, lab, rows, dets, tc="3.5pt", f=cell):
    s = f"\\begin{{table}}[!htbp]\n\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{{tc}}}\n\\caption{{{cap}}}\n\\label{{{lab}}}\n\\begin{{tabular}}{{@{{}}l{'r' * len(dets)}@{{}}}}\n\\toprule\nHiding & " + " & ".join(n for _, n in dets) + " \\\\\n"
    for p in POP:
        s += f"\\midrule\n\\multicolumn{{{len(dets) + 1}}}{{@{{}}l}}{{\\emph{{{POP[p]}}}}}\\\\\n"
        for r in rows:
            if r is None: s += "\\addlinespace\n"; continue
            s += r[2] + "".join(" & --" if na(p, d, r[0], r[1], q) else " & " + f(v(p, d, r[0], r[1], q=q)) for d, _ in dets) + " \\\\\n"
    return s + "\\botrule\n\\end{tabular}\n\\end{table}"
out("tab_full.tex", big("recal5", "Escaped payload in percent, mean (standard deviation) over ten runs, threshold reset at the nominal 5\\% rate. The number after a strategy is the count of cover retweets per original one. MLP uses profiles only, so cover retweets cannot change it. Simil.\\ is not defined for added ties.", "tab:full", ROWS, MAIN))
AUGS = [("aug_all", "all three"), ("aug_no_random", "no random"), ("aug_no_mid", "no mid"), ("aug_no_shadow", "no shadow")]
R2 = [("clean", 0., "none")] + [(a, 2., f"{a} 2") for a in ("random", "mid", "shadow", "target")] + [("shadow", 4., "shadow 4")]
out("tab_unseen.tex", big("recal5", "Escaped payload in percent for detectors trained with different sets of hiding strategies, mean (standard deviation) over ten runs, threshold reset at the nominal 5\\% rate. \\emph{Target} is absent from every training set.", "tab:unseen", R2, AUGS))
STR = [("clean", 0., "none"), ("random", 2., "random 2"), ("mid", 2., "mid 2"), ("shadow", 2., "shadow 2"), ("target", 2., "target 2"), ("edge", 2., "ties 2")]
out("tab_strict.tex", big("recal1", "Escaped payload in percent with the threshold reset at the nominal 1\\% rate, mean (standard deviation) over ten runs.", "tab:strict", STR, [x for x in MAIN if x[0] in ("mlp", "sage_crt", "multi", "adv", "aug_all")]))
S = ("shadow", 2.)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "axes.edgecolor": "#666666", "xtick.color": "#444444", "ytick.color": "#444444", "pdf.fonttype": 42})
LINE = [("multi", "Multi (no defence)", "#257de0", "o", "-"), ("adv", "Adv", "#f47230", "s", "--"), ("aug_all", "Aug", "#00b894", "^", "-.")]
fig, ax = plt.subplots(2, 4, figsize=(6.6, 3.5), sharex=True, sharey=True)
for i, p in enumerate(POP):
    for j, a in enumerate(("random", "mid", "shadow", "target")):
        x = ax[i, j]; x.grid(axis="y", color="#e3e3e3", lw=.5); x.set_axisbelow(True)
        for d, n, c, m, ls in LINE:
            y = [ci(v(p, d, "clean"))] + [ci(v(p, d, a, s)) for s in (.5, 1., 2.)]
            x.errorbar((0, .5, 1, 2), [t[0] for t in y], yerr=[[t[0] - t[1] for t in y], [t[2] - t[0] for t in y]], color=c, marker=m, ms=4, lw=1.4, ls=ls, elinewidth=.8, label=n, clip_on=False)
        if i == 0: x.set_title(a, fontsize=8)
        if j == 0: x.set_ylabel(f"{POP[p]}\nescaped payload (%)")
        x.set_xticks((0, .5, 1, 2), ("0", ".5", "1", "2")); x.set_ylim(0, 80)
fig.supxlabel("cover retweets per original one", fontsize=8, y=.075); fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(os.path.join(H, "figures", "budget.pdf"), metadata={"Creator": None, "Producer": None, "CreationDate": None})
# robustness to the threshold: hypotheses under the four thresholds, and genuine accounts flagged at the fixed one
TH = [("recal5", "reset, 5\\%"), ("fpr5", "fixed, 5\\%"), ("recal1", "reset, 1\\%"), ("fpr1", "fixed, 1\\%")]
def hyp(p, q):
    c, sh = v(p, "multi", "clean", q=q), v(p, "multi", *S, q=q); r = sh - c
    return [iv(r), iv(sh - v(p, "multi", *S, m="missed_payload", q=q)), f"${100 * (1 - (v(p, 'aug_no_shadow', *S, q=q) - c).mean() / r.mean()):.0f}\\%$",
            iv(v(p, "aug_all", *S, q=q) - v(p, "adv", *S, q=q)), iv(v(p, "multi", "edge", 2., q=q) - sh)]
s = "\\begin{table}[!htbp]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\caption{The quantities behind the hypotheses under four thresholds, with 95\\% $t$ intervals over ten runs. H1: rise of \\emph{Multi} under \\emph{shadow} 2. H2: escaped payload minus accounts missed. H3: share of the rise removed by training without \\emph{shadow}. H4: \\emph{Aug} minus \\emph{Adv}. H5: ties 2 minus \\emph{shadow} 2. Points except for H3. The first row of each block is the main analysis.}\n\\label{tab:thresholds}\n\\begin{tabular}{@{}llllll@{}}\n\\toprule\nThreshold & H1 & H2 & H3 & H4 & H5 \\\\\n"
for p in POP: s += f"\\midrule\n\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{POP[p]}}}}}\\\\\n" + "".join(n + " & " + " & ".join(hyp(p, q)) + " \\\\\n" for q, n in TH)
out("tab_thresholds.tex", s + "\\botrule\n\\end{tabular}\n\\end{table}")
G = [x for x in MAIN if x[0] in ("sage_crt", "multi", "adv", "aug_all")]
s = "\\begin{table}[!htbp]\n\\centering\\footnotesize\n\\caption{Payload escaped / genuine test accounts flagged, in percent, when the 5\\% threshold set before hiding is kept. Means over ten runs.}\n\\label{tab:genuine}\n\\begin{tabular}{@{}l" + "r" * len(G) + "@{}}\n\\toprule\nHiding & " + " & ".join(n for _, n in G) + " \\\\\n"
for p in POP: s += f"\\midrule\n\\multicolumn{{{len(G) + 1}}}{{@{{}}l}}{{\\emph{{{POP[p]}}}}}\\\\\n" + "".join(n + "".join(f" & {v(p, d, a, x, q='fpr5').mean():.1f} / {v(p, d, a, x, 'gen_flag', 'fpr5').mean():.1f}" for d, _ in G) + " \\\\\n" for a, x, n in STR)
out("tab_genuine.tex", s + "\\botrule\n\\end{tabular}\n\\end{table}")
# detectors from 2026: columns Aug, then the methods, then the descriptive variants
NEW = [("mps", "MPS"), ("rem_p", "ReMi"), ("otp_s1", "OTP-1"), ("tam", "Time"), ("nul10v", "Null-V")]
PLUS = [("mps_aug", "MPS+"), ("rem_p_aug", "ReMi+")]
DESC = [("otp", "OTP-2"), ("nul10p", "Null-P"), ("tam_f", "Time-H")]
# rise from no hiding to shadow 2, and Aug minus each method under shadow 2 (paired by seed)
s = "\\begin{table}[!htbp]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\caption{Rise of the escaped payload from no hiding to \\emph{shadow} 2, and difference between \\emph{Aug} and each method under \\emph{shadow} 2, in percentage points with 95\\% $t$ intervals over ten runs, threshold reset at the nominal 5\\% rate. Negative differences favour \\emph{Aug}. The last three rows are descriptive: the full two-stage OTPCL, the product rule of the null-model paper, and \\emph{Time} when the operation also hides in time.}\n\\label{tab:sotaeffects}\n"
s += "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{Honduras} & \\multicolumn{2}{c}{UAE} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nMethod & rise & Aug minus method & rise & Aug minus method \\\\\n\\midrule\n"
def eff(d, n): return n + " & " + " & ".join(f"{iv(v(p, d, *S) - v(p, d, 'clean'))} & {iv(v(p, 'aug_all', *S) - v(p, d, *S))}" for p in POP) + " \\\\\n"
s += eff("adv", "Adv") + "".join(eff(d, n) for d, n in NEW) + "\\addlinespace\n" + "".join(eff(d, n) for d, n in PLUS) + "\\addlinespace\n" + "".join(eff(d, n) for d, n in DESC)
out("tab_sota_effects.tex", s + "\\botrule\n\\end{tabular}\n\\end{table}")
# escaped / genuine flagged under shadow 2: one row per detector, one column per operation and threshold
s = "\\begin{table}[!htbp]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{2.5pt}\n\\caption{Payload escaped / genuine test accounts flagged under \\emph{shadow} 2, in percent, for four thresholds. Means over ten runs.}\n\\label{tab:sotathr}\n"
s += "\\begin{tabular}{@{}l" + "r" * 8 + "@{}}\n\\toprule\n & \\multicolumn{4}{c}{Honduras} & \\multicolumn{4}{c}{UAE} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nMethod" + (" & " + " & ".join(n for _, n in TH)) * 2 + " \\\\\n\\midrule\n"
for d, n in [("aug_all", "Aug"), ("adv", "Adv")] + NEW + PLUS:
    s += ("\\addlinespace\n" if d == PLUS[0][0] else "") + n + "".join(f" & {v(p, d, *S, q=q).mean():.1f} / {v(p, d, *S, m='gen_flag', q=q).mean():.1f}" for p in POP for q, _ in TH) + " \\\\\n"
out("tab_sota_thresholds.tex", s + "\\botrule\n\\end{tabular}\n\\end{table}")
out("tab_sota_full.tex", big("recal5", "Escaped payload in percent for the detectors from 2026 under all strategies, means over ten runs, threshold reset at the nominal 5\\% rate. Names as in Table~\\ref{tab:detectors} and Appendix~\\ref{app:methods}.", "tab:sotafull", ROWS, NEW + PLUS + DESC, f=mu))
# paired analysis of hiding: tables and the figure of the same name, all with 5% false positives unless stated
def tbl(cap, lab, spec, body, tc="4pt"): return f"\\begin{{table}}[!htbp]\n\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{{tc}}}\n\\caption{{{cap}}}\n\\label{{{lab}}}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{body}\\botrule\n\\end{{tabular}}\n\\end{{table}}"
PH = [("Profile only", [("mlp", "MLP")]), ("Networks, this study", [("sim", "Simil."), ("sage_rt", "SAGE-R"), ("sage_crt", "SAGE-C"), ("multi", "Multi")]), ("Proposed in 2026", [("mps", "MPS"), ("rem_p", "ReMi"), ("otp_s1", "OTP-1"), ("tam", "Time"), ("nul10v", "Null-V")])]
def chg(p, d):
    x = v(p, d, *S) - v(p, d, "clean")
    if d == "mlp": assert np.abs(x).max() < 1e-9; return "0"
    return iv(x)
b = " & \\multicolumn{3}{c}{Honduras} & \\multicolumn{3}{c}{UAE} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nDetector" + " & without & with & change" * 2 + " \\\\\n\\midrule\n"
for i, (g, dets) in enumerate(PH):
    b += ("\\addlinespace\n" if i else "") + f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{g}}}}}\\\\\n"
    b += "".join(n + "".join(f" & {mu(v(p, d, 'clean'))} & {mu(v(p, d, *S))} & {chg(p, d)}" for p in POP) + " \\\\\n" for d, n in dets)
out("tab_pair_hiding.tex", tbl(r"Without and with hiding: escaped payload in percent, means over ten runs, threshold reset at the nominal 5\% rate. With hiding means \emph{shadow} with two cover retweets per original one. Change in points with 95\% $t$ interval, paired by run.", "tab:pairhiding", "@{}lrrrrrr@{}", b, "2.5pt"))
# neighbours in the co-retweet network of an operation account, after hiding (top-level fields of the records)
NR = [("none", "clean", 0.), ("random", "random", 2.), ("mid", "mid", 2.), ("shadow", "shadow", 2.), ("target", "target", 2.), ("shadow, equal budget", "flat", 2.)]
def nbc(p, a, s):
    o, g = [np.mean([D[p, "multi", a, s][i][k] for i in SEEDS]) for k in ("nb_op_after", "nb_gen_after")]
    return f"{o:.1f} & {g:.1f} & {100 * g / (o + g):.1f}"
b = " & \\multicolumn{3}{c}{Honduras} & \\multicolumn{3}{c}{UAE} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nHiding" + " & operation & genuine & share (\\%)" * 2 + " \\\\\n\\midrule\n"
b += "".join(n + "".join(" & " + nbc(p, a, s) for p in POP) + " \\\\\n" for n, a, s in NR)
out("tab_pair_neigh.tex", tbl(r"What hiding changes in the co-retweet network: mean number of neighbours of an operation account in the test set, by class, before and after hiding with two cover retweets per original one. Means over ten runs. The share is the mean number of genuine neighbours divided by the mean number of all neighbours.", "tab:pairneigh", "@{}lrrrrrr@{}", b, "3pt"))
# training on hiding accounts: rise from no hiding removed by training, per detector pair
TR = [("Multi", "multi", "aug_all"), ("MPS", "mps", "mps_aug"), ("ReMi", "rem_p", "rem_p_aug")]
def rise(p, u, t): cu = v(p, u, "clean").mean(); return 100 * (1 - (v(p, t, *S).mean() - cu) / (v(p, u, *S).mean() - cu))
b = " & \\multicolumn{2}{c}{nobody hides} & \\multicolumn{2}{c}{accounts hide (shadow 2)} & rise removed \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nDetector & without & with & without & with & \\\\\n\\midrule\n"
for i, p in enumerate(POP):
    b += ("\\addlinespace\n" if i else "") + f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{POP[p]}}}}}\\\\\n"
    b += "".join(n + f" & {mu(v(p, u, 'clean'))} & {mu(v(p, t, 'clean'))} & {mu(v(p, u, *S))} & {mu(v(p, t, *S))} & {rise(p, u, t):.0f}\\%" + " \\\\\n" for n, u, t in TR)
out("tab_pair_training.tex", tbl(r"Without and with training on hiding accounts: escaped payload in percent, means over ten runs, threshold reset at the nominal 5\% rate. The last column of each block is the share of the rise caused by hiding that training removes.", "tab:pairtraining", "@{}lrrrrr@{}", b, "3pt"))
# threshold reset after hiding: escaped / genuine flagged, per detector and operation
def fl(p, d, a, s, q): return f"{v(p, d, a, s, q=q).mean():.1f} / {v(p, d, a, s, m='gen_flag', q=q).mean():.1f}"
b = " & nobody hides & \\multicolumn{4}{c}{accounts hide} \\\\\n\\cmidrule(lr){3-6}\nDetector & fixed 5\\% & fixed 5\\% & reset 5\\% & fixed 1\\% & reset 1\\% \\\\\n\\midrule\n"
for i, p in enumerate(POP):
    b += ("\\addlinespace\n" if i else "") + f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{POP[p]}}}}}\\\\\n"
    b += "".join(n + f" & {fl(p, d, 'clean', 0., 'fpr5')}" + "".join(f" & {fl(p, d, *S, q)}" for q in ("fpr5", "recal5", "fpr1", "recal1")) + " \\\\\n" for d, n in (("multi", "Multi"), ("adv", "Adv"), ("aug_all", "Aug")))
out("tab_pair_threshold.tex", tbl(r"Without and with resetting the threshold after the accounts hide: payload escaped / genuine test accounts flagged, in percent, means over ten runs. With hiding means \emph{shadow} 2.", "tab:pairthreshold", "@{}lrrrrr@{}", b, "3pt"))
# one row per detector: grey no hiding, blue with 95% interval shadow 2, green trained on hiding
from matplotlib.lines import Line2D
PP = [("sim", "Simil."), ("sage_rt", "SAGE-R"), ("sage_crt", "SAGE-C"), ("multi", "Multi"), None, ("mps", "MPS"), ("rem_p", "ReMi"), ("otp_s1", "OTP-1"), ("tam", "Time"), ("nul10v", "Null-V")]
TRN = {"multi": "aug_all", "mps": "mps_aug", "rem_p": "rem_p_aug"}
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.1), sharey=True)
for x, p in zip(ax, POP):
    x.grid(axis="x", color="#e3e3e3", lw=.5); x.set_axisbelow(True); k = 0; ys, names = [], []
    for row in PP:
        if row is None: k += 1; continue
        d, n = row; c, m = ci(v(p, d, "clean")), ci(v(p, d, *S)); ys.append(k); names.append(n)
        x.plot((c[0], m[0]), (k, k), color="#b5b5b5", lw=1.6, zorder=1, clip_on=False)
        x.scatter(c[0], k, s=16, marker="s", color="#8a8a8a", zorder=2, clip_on=False)
        x.errorbar(m[0], k, xerr=[[m[0] - m[1]], [m[2] - m[0]]], fmt="o", ms=4, color="#257de0", elinewidth=.8, capsize=0, zorder=3, clip_on=False)
        if d in TRN: x.scatter(ci(v(p, TRN[d], *S))[0], k, s=18, marker="^", color="#00b894", zorder=4, clip_on=False)
        k += 1
    mlp = ci(v(p, "mlp", "clean"))[0]
    x.plot((mlp, mlp), (-.6, k - .6), ls="--", lw=.6, color="#8a8a8a", zorder=0, clip_on=False)
    x.text(mlp, -.7, "MLP", fontsize=5.5, color="#8a8a8a", ha="center", va="bottom")
    x.set_ylim(k - .4, -1.2); x.set_yticks(ys, names); x.set_title(POP[p], fontsize=8, pad=2)
    if p == "uae": x.tick_params(axis="y", length=0)
    x.set_xlim(0, 100); x.set_xticks((0, 25, 50, 75, 100)); x.set_xlabel("escaped payload (%)")
LG = [Line2D([], [], ls="", marker="s", ms=4, color="#8a8a8a", label="nobody hides"), Line2D([], [], ls="", marker="o", ms=4, color="#257de0", label="accounts hide, shadow 2 (95% interval)"), Line2D([], [], ls="", marker="^", ms=4, color="#00b894", label="accounts hide, detector trained on hiding")]
fig.legend(handles=LG, loc="lower center", ncol=3, frameon=False, fontsize=7); fig.tight_layout(rect=(0, .1, 1, 1))
fig.savefig(os.path.join(H, "figures", "pairs.pdf"), metadata={"Creator": None, "Producer": None, "CreationDate": None})

# hypotheses: paired contrasts per run, with Holm correction over all rows of the table (experiments/contrasts.py)
import sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(H, "..", "experiments"))
import contrasts as K
HY = [("H1 rise of Multi", "H1", r"rise of \emph{Multi}"), ("H2 escaped minus accounts missed", "H2", r"$E-M$ of \emph{Multi} under hiding"), ("H3 removed minus half of the rise (no shadow)", "H3", r"rise removed without \emph{shadow} in training, minus half the rise"), ("H4 Adv minus Aug", "H4", r"\emph{Adv} minus \emph{Aug}"), ("H5 cover minus added links (abs. margin 10)", "H5", r"cover retweets minus added links")]
HY += [(f"H6 rise of {n}", "H6", rf"rise of \emph{{{n}}}") for n in ("MPS", "ReMi", "OTP-1", "Time", "Null-V")] + [(f"H7 {n} minus Aug", "H7", rf"\emph{{{n}}} minus \emph{{Aug}}") for n in ("MPS", "ReMi", "OTP-1", "Time", "Null-V", "Adv")] + [(f"H8 {n}: removed minus half of the rise", "H8", rf"rise of \emph{{{n}}} removed by training, minus half the rise") for n in ("MPS", "ReMi")]
rr = K.rows("recal5"); PV = dict(zip([(a, b) for a, b, *_ in rr], K.holm([K.pm(x, g, n[:2] in ("H4", "H5")) for _, n, x, g in rr]))); XV = {(a, b): (x, g) for a, b, x, g in rr}; assert len(PV) == 2 * len(HY) == len(rr)
def pf(x): return "$<$0.001" if x < .001 else f"{x:.3f}"
b = " & & & \\multicolumn{2}{c}{Honduras} & \\multicolumn{2}{c}{UAE} \\\\\n\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n & Contrast & Margin & mean [95\\% interval] & $p$ & mean [95\\% interval] & $p$ \\\\\n\\midrule\n"; last = ""
for k, h, n in HY:
    b += ("\\addlinespace\n" if last and h != last else "") + (h if h != last else "") + f" & {n} & {XV['hond', k][1]} & " + " & ".join(f"{iv(XV[p, k][0])} & {pf(PV[p, k])}" for p in POP) + " \\\\\n"; last = h
out("tab_tests.tex", tbl(r"The contrasts behind the hypotheses, computed for each run and in percentage points, at the reset 5\% threshold. Intervals are pointwise and unadjusted; the $p$ values are Holm-adjusted across the 36 contrasts of the table. $p$: one-sided $t$ test that the contrast exceeds the margin; for H4 a two-sided test of a zero difference, and for H5 a test of $|\Delta|\le10$ against larger differences in either direction (one-sided $p$ in the observed direction, doubled). The runs share accounts, so the intervals and $p$ values describe variation between runs and not between operations.", "tab:tests", "@{}lp{4.1cm}rlrlr@{}", b, "2.5pt"))
# operating points: precision, recall and F1 of the operation class at the nominal rates
NC = {"hond": (454, 433), "uae": (559, 8768)}; b = " & & \\multicolumn{4}{c}{Honduras} & \\multicolumn{4}{c}{UAE} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\nDetector & rate & P & R & F1 & FPR & P & R & F1 & FPR \\\\\n"
def prf(p, d, a, q):
    fl_, rc = v(p, d, *a, m="gen_flag", q=q) / 100, 1 - v(p, d, *a, m="missed_all", q=q) / 100; o, g = NC[p]; tp, fp = rc * o, fl_ * g; assert np.abs(tp - tp.round()).max() < 1e-2 and np.abs(fp - fp.round()).max() < 1e-2; pr = tp / (tp + fp)
    return " & ".join(mu(100 * x) for x in (pr, rc, 2 * pr * rc / (pr + rc), fl_))
for t, a in (("Nobody hides", ("clean", 0.)), ("Accounts hide (\\emph{shadow}, $c=2$)", S)):
    b += f"\\midrule\n\\multicolumn{{10}}{{@{{}}l}}{{{t}}}\\\\\n" + "".join(f"{n if i == 0 else ''} & {r_} & " + " & ".join(prf(p, d, a, q) for p in POP) + " \\\\\n" for d, n in (("mlp", "MLP"), ("multi", "Multi"), ("aug_all", "Aug")) for i, (r_, q) in enumerate((("5\\%", "recal5"), ("1\\%", "recal1"))))
out("tab_operating.tex", tbl(r"Precision (P), recall (R) and F1 of the operation class, and observed false-positive rate (FPR) on the genuine test accounts, in percent, at the nominal rates of 5\% and 1\% (threshold reset). Means over ten runs. Recall is computed over all operation accounts in the test set, including those without original retweets. It therefore differs from $1-M$ in Table~\ref{tab:outcomes}, where only accounts with at least one original retweet count.", "tab:operating", "@{}llrrrrrrrr@{}", b, "3.5pt"))
# three outcomes: accounts missed, escaped payload, coverage
OC = [("multi", "Multi"), ("adv", "Adv"), ("aug_all", "Aug"), None] + NEW; b = " & \\multicolumn{3}{c}{Nobody hides} & \\multicolumn{3}{c}{Accounts hide (\\emph{shadow}, $c=2$)} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nDetector & $M$ & $E$ & $C$ & $M$ & $E$ & $C$ \\\\\n"
for p in POP:
    b += f"\\midrule\n\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{POP[p]}}}}}\\\\\n"
    for x in OC: b += "\\addlinespace\n" if x is None else x[1] + "".join(f" & {mu(v(p, x[0], *a, m='missed_payload'))} & {mu(v(p, x[0], *a))} & {iv(v(p, x[0], *a, m='pushed_kept'))}" for a in (("clean", 0.), S)) + " \\\\\n"
out("tab_outcomes.tex", tbl(r"Three outcomes in percent at the reset 5\% threshold: accounts missed $M$ among the operation accounts with at least one original retweet, escaped payload $E$, and residual coverage $C$, the share of distinct tweets that keep an undetected amplifier. Lower values indicate better detection for all three. Means over ten runs, for $C$ with 95\% $t$ intervals.", "tab:outcomes", "@{}lrrlrrl@{}", b, "3.5pt"))
# accounts missed against escaped payload, with the Lorenz bounds; filled: budget follows payload, hollow: equal budget
CO = json.load(open(os.path.join(REC, "concentration.json"))); LF = [("multi", "Multi", "o", "#257de0"), ("adv", "Adv", "s", "#f47230"), ("aug_all", "Aug", "^", "#00b894")]
fig, ax = plt.subplots(1, 2, figsize=(5.3, 3.4), sharex=True, sharey=True)
AT = {("hond", "otp_s1"): ((-1, 6), "right"), ("hond", "nul10v"): ((-5, -9), "left"), ("uae", "mps"): ((-2, 6), "center"), ("uae", "tam"): ((-2, -10), "center")}
for x, p in zip(ax, POP):
    g = 100 * np.array(CO[p]["x"]); x.fill_between(g, 100 * np.array(CO[p]["low"]), 100 * np.array(CO[p]["high"]), color="#eeeeee", lw=0, zorder=0); x.plot((0, 100), (0, 100), color="#8a8a8a", lw=.7, ls="--", zorder=1)
    for d, n, m, c in LF:
        f_, e_ = [(v(p, d, *a, m="missed_payload").mean(), v(p, d, *a).mean()) for a in (("shadow", 2.), ("flat", 2.))]
        x.annotate("", f_, e_, arrowprops=dict(arrowstyle="-", color="#b5b5b5", lw=.8), zorder=1); x.scatter(*e_, s=26, marker=m, fc="white", ec=c, lw=1.1, zorder=3); x.scatter(*f_, s=28, marker=m, color=c, ec="white", lw=.4, zorder=4)
    for d, n in NEW:
        q = v(p, d, *S, m="missed_payload").mean(), v(p, d, *S).mean(); x.scatter(*q, s=18, marker="D", color="#666666", ec="white", lw=.4, zorder=3)
        x.annotate(n, q, xytext=AT.get((p, d), ((5, -3), "left"))[0], ha=AT.get((p, d), (0, "left"))[1], textcoords="offset points", fontsize=7, color="#444444")
    x.set_title(POP[p], fontsize=8); x.set_xlabel("accounts missed $M$ (%)"); x.set_xlim(0, 100); x.set_ylim(0, 100); x.set_aspect("equal")
ax[0].set_ylabel("escaped payload $E$ (%)")
LG = [Line2D([], [], ls="", marker=m, ms=5, color=c, label=f"{n}, budget follows payload") for _, n, m, c in LF] + [Line2D([], [], ls="", marker=m, ms=5, mfc="white", mec=c, label=f"{n}, equal budget") for _, n, m, c in LF] + [Line2D([], [], ls="", marker="D", ms=4, color="#666666", label="methods from 2026"), plt.Rectangle((0, 0), 1, 1, fc="#eeeeee", label="Lorenz bounds on $E$"), Line2D([], [], color="#8a8a8a", lw=.7, ls="--", label="$E=M$")]
fig.legend(handles=LG, loc="lower center", ncol=3, frameon=False, fontsize=6.5, columnspacing=1, handletextpad=.3); fig.tight_layout(rect=(0, .14, 1, 1))
fig.savefig(os.path.join(H, "figures", "lorenz.pdf"), metadata={"Creator": None, "Producer": None, "CreationDate": None})
