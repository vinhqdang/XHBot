"""Summary figures drawn from the stored results; no quantity is estimated here.

 camouflage_schematic   small network without and with camouflage, and the density of neighbour averages in the model
 crossover_shift        shift_table.json
 mgtab_camouflage       directed_degree.json
 mgtab_classifiers      ../experiments/records
 review_pruning         review_pruning_*.json

Usage: python figures_summary.py OUTPUT_DIRECTORY     prints the plotted values
"""
import json, os, statistics as st, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binom, norm

BLUE, VERM, GREEN, INK, GREY = "#0072B2", "#D55E00", "#009E73", "#333333", "#777777"
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]
REC = os.path.join(HERE, "..", "experiments", "records")
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5,
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True, "legend.frameon": False})
GRID = dict(color="#dddddd", lw=0.6)
load = lambda f: json.load(open(os.path.join(HERE, f)))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight"); plt.close(fig)


def schematic():
    c, D, r = 3 / 7, 16, 2.0
    circ = [(i, (i + s) % 7) for i in range(7) for s in (1, 2)]
    tri = [(0, 1), (1, 2), (0, 2)]
    # humans 0 and 1 have two bot ties and give up the tie between them: every account has five ties
    cross = [(0, 5), (0, 6), (0, 0), (1, 0), (1, 1), (1, 2), (2, 1), (2, 3), (2, 4)]
    human = [e for e in circ if e != (0, 1)]
    deg = [2 + sum(b == i for b, _ in cross) for i in range(3)] + [
        sum(i in e for e in human) + sum(h == i for _, h in cross) for i in range(7)]
    assert deg == [5] * 10
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.3), gridspec_kw=dict(height_ratios=[1.7, 1], hspace=.02, wspace=.12))
    ang = np.pi / 2 - 2 * np.pi * (np.arange(7)) / 7
    ring = np.c_[np.cos(ang), np.sin(ang)]
    for j, (title, rho) in enumerate((("(a) Bots tied to one another, $\\rho=0$", 0), ("(b) Relation camouflage, $\\rho=0.6$", .6))):
        a = ax[0, j]; a.set_aspect("equal"); a.axis("off"); a.set_title(title, loc="center")
        if rho:
            H = ring
            ba = np.pi / 2 - 2 * np.pi * np.array([-.6, .95, 3.0]) / 7
            B = np.c_[np.cos(ba), np.sin(ba)] * .42
            for b, h in cross: a.plot(*zip(B[b], H[h]), color=VERM, lw=1.1, zorder=1)
        else:
            H = ring * .8 + [-.55, 0]
            B = np.array([[1.0, .38], [1.0, -.38], [1.6, 0]])
        for u, v in (human if rho else circ): a.plot(*zip(H[u], H[v]), color="#b8c4cc", lw=1, zorder=0)
        for u, v in tri: a.plot(*zip(B[u], B[v]), color=INK, lw=1.3, zorder=1)
        a.scatter(*H.T, s=95, color=BLUE, edgecolor="white", lw=1.2, zorder=3)
        a.scatter(*B.T, s=95, color=VERM, marker="s", edgecolor="white", lw=1.2, zorder=3)
        a.set_xlim(-1.55, 1.75); a.set_ylim(-1.12, 1.12)
        a = ax[1, j]; x = np.linspace(-2.6, 2.6, 700)
        def dens(p, m):
            k = np.arange(D + 1); mu = m * r / 2 * (1 - 2 * k / D)
            return binom.pmf(k, D, p) @ norm.pdf((x[None] - mu[:, None]) * D ** .5) * D ** .5
        for p, m, col, name in ((c * rho, -1, BLUE, "humans"), (rho, 1, VERM, "bots")):
            y = dens(p, m); a.fill_between(x, y, color=col, alpha=.18, lw=0); a.plot(x, y, color=col, lw=2)
            a.plot(x, norm.pdf(x, m * r / 2), color=col, lw=1.1, ls=":")
        a.set_ylim(0, 1.75); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlim(-2.6, 2.6)
        a.set_xlabel("average attribute of the neighbours")
        a.set_xticks([-1, 1]); a.set_xticklabels(["human mean", "bot mean"])
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=7, color=BLUE, label="human"),
                        Line2D([], [], ls="none", marker="s", ms=7, color=VERM, label="bot"),
                        Line2D([], [], color=VERM, lw=1.3, label="camouflage tie"),
                        Line2D([], [], color=INK, lw=2, label="neighbour average"),
                        Line2D([], [], color=INK, lw=1.1, ls=":", label="own attribute")],
               loc="lower center", ncol=5, bbox_to_anchor=(.5, -.08), columnspacing=1.4, handletextpad=.5)
    save(fig, "camouflage_schematic")


def shift():
    rows = load("shift_table.json")["rows"]; fig, a = plt.subplots(figsize=(4.4, 2.9))
    for r, col, ls, mk in ((3, "#08306b", "-", "o"), (2, "#2171b5", "-", "s"), (1, "#6baed6", "-", "^")):
        v = sorted((x["D"], 100 * x["shift"]) for x in rows if x["r"] == r and abs(x["c"] - 3 / 7) < 1e-9)
        print("shift", r, [(d, round(s, 1)) for d, s in v])
        a.plot(*zip(*v), color=col, ls=ls, marker=mk, ms=5, lw=2)
        a.annotate(f"$r={r}$", v[0], xytext=(7, 4), textcoords="offset points", ha="left", va="bottom", color=INK)
    a.set_xscale("log", base=2); a.set_xticks([4, 9, 16, 25, 64, 256]); a.set_xticklabels([4, 9, 16, 25, 64, 256])
    a.minorticks_off(); a.set_xlim(3.4, 300); a.set_ylim(0, 48)
    a.set_xlabel("neighbourhood size $D$"); a.set_ylabel("reduction of the crossover (%)"); a.grid(True, **GRID)
    save(fig, "crossover_shift")


RELS = [("follow", "follow, both records"), ("mention", "mention"), ("reply", "reply"), ("quote", "quote"),
        ("shared URL", "shared URL"), ("shared hashtag", "shared hashtag")]
Y = [6.4, 5.4, 4.4, 3.4, 2.0, 1.0]


def rows_axis(a, left):
    a.set_yticks(Y); a.set_yticklabels([n for n, _ in RELS] if left else []); a.tick_params(axis="y", length=0)
    a.set_ylim(.4, 7); a.grid(True, axis="x", **GRID); a.spines["left"].set_visible(False)


def camouflage():
    R = load("directed_degree.json")["relations"]
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(wspace=.08))
    for y, (n, k) in zip(Y, RELS):
        q = R[k + "|union"]; print("mgtab", n, *(round(q[z], 3) for z in ("rho", "rho_star", "ratio")))
        ax[0].plot([q["rho_star"], q["rho"]], [y, y], color="#c9c9c9", lw=2, zorder=1)
        for a, z, col in ((ax[0], "rho", BLUE), (ax[1], "ratio", BLUE)):
            a.errorbar(q[z], y, xerr=[[max(0, q[z] - q[z + "_ci"][0])], [max(0, q[z + "_ci"][1] - q[z])]], fmt="o", ms=6, color=col,
                       elinewidth=1.4, capsize=2.5, zorder=3, label="measured $\\hat\\rho$" if z == "rho" and y == Y[0] else None)
        ax[0].plot(q["rho_star"], y, "D", ms=6, color=VERM, zorder=2, label="crossover $\\rho^\\star$" if y == Y[0] else None)
    ax[1].axvline(1, color=GREEN, lw=1.6, ls="-")
    ax[1].text(.975, 5.0, "own attributes", rotation=90, ha="right", va="center", fontsize=8, color=INK)
    for a, l in zip(ax, (True, False)): rows_axis(a, l)
    ax[0].set_xlim(0, 1.04); ax[1].set_xlim(-.03, 1.1)
    ax[0].set_xlabel("camouflage ratio"); ax[1].set_xlabel("SNR ratio of neighbour averages")
    ax[0].set_title("(a) Camouflage and crossover", loc="left"); ax[1].set_title("(b) Averages against own attributes", loc="left")
    ax[0].legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    save(fig, "mgtab_camouflage")


def classifiers():
    lin, net = {}, {}
    for line in open(os.path.join(REC, "fixed_inputs.jsonl")):
        d = json.loads(line)
        if d["pop"] == "mgtab": lin[d["rel"], d["seed"]] = [d[f"linear_{i}_bacc"] - d["linear_own_bacc"] for i in ("nbr", "cat")]
    for line in open(os.path.join(REC, "directed_inputs.jsonl")):
        d = json.loads(line)
        if (d["rel"], d["view"]) == ("follow", "union"): lin["follow", d["seed"]] = [d[f"{i}_bacc"] - d["own_bacc"] for i in ("nbr", "cat")]
    for f in ("mgtab", "mgtab_follow_union"):
        rec = {}
        for line in open(os.path.join(REC, f + ".jsonl")):
            d = json.loads(line)
            if d["stage"] == "e1" and d["model"] in ("mlp", "gcn", "sage"):
                rec[d["model"], "+".join(d["rels"]), d["seed"]] = 100 * d["test_macro_f1"]
        for (m, rel, s), v in rec.items():
            if m != "mlp": net[m, "follow" if "+" in rel else rel, s] = v - rec["mlp", "", s]
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(wspace=.08))
    for y, (n, _) in zip(Y, RELS):
        P = [(ax[0], [lin[n, s][0] for s in range(10)], 0), (ax[0], [lin[n, s][1] for s in range(10)], 1),
             (ax[1], [net["gcn", n, s] for s in range(10)], 0), (ax[1], [net["sage", n, s] for s in range(10)], 1)]
        print("classifiers", n, *("%+.1f±%.1f" % (st.mean(v), st.stdev(v)) for _, v, _ in P))
        for a, v, sep in P:
            a.errorbar(st.mean(v), y, xerr=st.stdev(v), fmt="o" if sep else "s", ms=6, color=BLUE if sep else VERM, elinewidth=1.4,
                       capsize=2.5, label=str(sep) if y == Y[0] else None)
    for a, l in zip(ax, (True, False)):
        rows_axis(a, l); a.axvline(0, color=GREEN, lw=1.6, ls="-", zorder=0)
    ax[0].set_xlabel("difference in balanced accuracy (points)"); ax[1].set_xlabel("difference in macro-F1 (points)")
    ax[0].set_title("(a) Linear classifiers", loc="left"); ax[1].set_title("(b) Networks", loc="left")
    ax[1].set_xticks(range(-12, 3, 3)); ax[1].set_xlim(-12.8, 2.4)
    h, _ = ax[0].get_legend_handles_labels()
    fig.legend(h, ["neighbours averaged (average only; GCN)", "own attributes kept apart (side by side; GraphSAGE)"], loc="lower center", ncol=2, bbox_to_anchor=(.5, -.13))
    save(fig, "mgtab_classifiers")


def review():
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.0), gridspec_kw=dict(wspace=.08))
    spec = [("equal degrees", "equal"), ("unequal degrees", "compatible"), ("observed per account", "accounts")]
    for i, (a, name) in enumerate(zip(ax, ("(a) YelpChi", "(b) Amazon"))):
        for y, (_, k) in zip((3, 2, 1), spec):
            d = load(f"review_pruning_{i}_{k}.json"); u, p, own = d[k]["unpruned"], d[k]["test"], d["own_attributes"]
            print("review", name, k, *(round(z, 3) for z in (own, u, p)))
            a.annotate("", (p, y), (u, y), arrowprops=dict(arrowstyle="-", color="#c9c9c9", lw=2), zorder=1)
            a.plot(u, y, "s", ms=6, color=VERM, label="averages, no pruning" if y == 3 else None)
            a.plot(p, y, "o", ms=6, color=BLUE, label="averages, best pruning" if y == 3 else None)
        a.axvline(own, color=GREEN, lw=1.6, ls="-", label="own attributes", zorder=0)
        a.set_yticks((3, 2, 1)); a.set_yticklabels([s for s, _ in spec] if i == 0 else []); a.tick_params(axis="y", length=0)
        a.set_ylim(.5, 3.5); a.set_xlim(0, .46); a.grid(True, axis="x", **GRID); a.spines["left"].set_visible(False)
        a.set_xlabel("balanced error in the model"); a.set_title(name, loc="left")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(.5, -.24))
    save(fig, "review_pruning")


if __name__ == "__main__":
    schematic(); shift(); camouflage(); classifiers(); review()
