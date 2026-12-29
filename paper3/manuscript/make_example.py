"""Worked example (Part A) and pipeline schematic (Part B) of the hiding analysis.

Writes figures/example.pdf, figures/pipeline.pdf and tab_example.tex next to this file.
The worked example is computed with the co-use network of paper2/experiments/build_io.py.
"""
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "paper2", "experiments")))
import build_io as B

DARK = "#333333"
ORANGE = "#f47230"
BLUE = "#257de0"
LIGHT = "#b5b5b5"
GREEN = "#00b894"
BOXGREY = "#9a9a9a"
META = {"Creator": None, "Producer": None, "CreationDate": None}
WIDTH = 6.6

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.color": DARK,
    "axes.labelcolor": DARK,
    "axes.edgecolor": DARK,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "lines.linewidth": 1.0,
    "axes.linewidth": 0.6,
})


# ----------------------------------------------------------------------------- Part A: computation

NAMES = ["K1", "K2", "A", "B", "C", "G1", "G2", "G3", "G4"]
KNOWN = {"K1", "K2"}
GENUINE = {"G1", "G2", "G3", "G4"}
HIDDEN = ["A", "B", "C"]
BASE = {
    "K1": "p1 p2 p3 v", "K2": "p2 p3 v", "A": "p1 p2 p3 p4", "B": "p2 p3", "C": "p1",
    "G1": "g1 g2 g3 g4", "G2": "g2 g3 v", "G3": "g2 g5 v", "G4": "g1 g4 g6 v",
}
SITUATIONS = {
    "none": {},
    "after": {"A": "g1 g2 g3 g4", "B": "g5 g2", "C": "g6"},
    "equal": {"A": "g1 g2 g4", "B": "g5 g2", "C": "g1 g4"},
}
ADDED_FROM = {
    "after": {"A": "$G_1$", "B": "$G_3$", "C": "$G_4$"},
    "equal": {"A": "$G_1$", "B": "$G_3$", "C": "$G_4$"},
}
PAYLOAD = {h: sorted({t for t in BASE[h].split() if t.startswith("p")}) for h in HIDDEN}
PAYLOAD_SIZE = {h: len(PAYLOAD[h]) for h in HIDDEN}
EXPECTED_SCORE = {
    "none": {"A": (2, 2), "B": (2, 2), "C": (1, 1)},
    "after": {"A": (2, 5), "B": (2, 3), "C": (1, 2)},
    "equal": {"A": (2, 4), "B": (2, 3), "C": (0, 2)},
}
EXPECTED_MISSED = {"none": 0, "after": 1, "equal": 1}
EXPECTED_ESCAPED = {"none": 0, "after": 4, "equal": 1}


def run_network(extra):
    """Co-use network over 20 seeds; asserts that all seeds give the same edge set."""
    tokens = {n: BASE[n].split() + extra.get(n, "").split() for n in NAMES}
    item_ids, acc, itm = {}, [], []
    for k, n in enumerate(NAMES):
        for t in tokens[n]:
            acc.append(k)
            itm.append(item_ids.setdefault(t, len(item_ids)))
    acc, itm = np.array(acc, np.int64), np.array(itm, np.int64)
    outcomes = set()
    for seed in range(20):
        lo, hi, _ = B.co_use(acc, itm, len(NAMES), 4, 3, np.random.default_rng(seed), 100)
        outcomes.add(frozenset(frozenset((NAMES[x], NAMES[y])) for x, y in zip(lo, hi)))
    assert len(outcomes) == 1, f"expected one outcome over 20 seeds, got {len(outcomes)}"
    return outcomes.pop()


def neighbours(edges, node):
    return [next(iter(e - {node})) for e in edges if node in e]


def known_genuine(edges, node):
    nb = neighbours(edges, node)
    return sum(n in KNOWN for n in nb), sum(n in GENUINE for n in nb)


def flagged(k, n):
    return n > 0 and 2 * k >= n


EDGES = {s: run_network(extra) for s, extra in SITUATIONS.items()}
SCORE = {}
MISSED = {}
ESCAPED = {}
for s in SITUATIONS:
    for h in HIDDEN:
        k, g = known_genuine(EDGES[s], h)
        SCORE[s, h] = (k, k + g, g)
        assert (k, k + g) == EXPECTED_SCORE[s][h], (s, h, k, k + g)
    for n in GENUINE:
        k, g = known_genuine(EDGES[s], n)
        assert k == 0, (s, n)  # genuine accounts all score 0
    MISSED[s] = [h for h in HIDDEN if not flagged(SCORE[s, h][0], SCORE[s, h][1])]
    ESCAPED[s] = sum(PAYLOAD_SIZE[h] for h in MISSED[s])
    assert len(MISSED[s]) == EXPECTED_MISSED[s], (s, MISSED[s])
    assert ESCAPED[s] == EXPECTED_ESCAPED[s], (s, ESCAPED[s])
assert [PAYLOAD_SIZE[h] for h in HIDDEN] == [4, 2, 1]
assert sum(PAYLOAD_SIZE.values()) == 7
for s in ("after", "equal"):  # both budgets add the same number of cover retweets
    assert sum(len(t.split()) for t in SITUATIONS[s].values()) == 7, s
assert all(flagged(SCORE["none", h][0], SCORE["none", h][1]) for h in HIDDEN)  # no hiding: all flagged
print("asserts passed: outcomes, scores, genuine scores, payload sizes, escaped payload, accounts missed")


# ----------------------------------------------------------------------------- geometry helpers

def seg_point_dist(p, a, b):
    p, a, b = map(np.asarray, (p, a, b))
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def seg_hits_rect(a, b, rect, margin=0.01, n=400):
    x0, y0, x1, y1 = rect[0] - margin, rect[1] - margin, rect[2] + margin, rect[3] + margin
    for t in np.linspace(0, 1, n):
        x = a[0] + t * (b[0] - a[0])
        y = a[1] + t * (b[1] - a[1])
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False


def circle_hits_rect(c, r, rect, margin=0.02):
    cx = min(max(c[0], rect[0] - margin), rect[2] + margin)
    cy = min(max(c[1], rect[1] - margin), rect[3] + margin)
    return np.hypot(c[0] - cx, c[1] - cy) < r + margin


def rects_overlap(a, b, margin=0.01):
    return not (a[2] + margin < b[0] or b[2] + margin < a[0] or a[3] + margin < b[1] or b[3] + margin < a[1])


def text_rect(ax, fig, t):
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    return (x0, y0, x1, y1)


# ----------------------------------------------------------------------------- Part A: figure

PW, PH = 2.15, 2.2  # panel size in inches; data units are inches
NODE_R = 8 / 72.0  # 16 pt diameter
POS = {
    "K1": (0.38, 1.90), "K2": (0.38, 0.48),
    "A": (0.98, 1.78), "B": (1.16, 1.18), "C": (0.98, 0.46),
    "G1": (1.74, 2.02), "G2": (1.98, 1.40), "G3": (1.50, 0.70), "G4": (1.90, 0.36),
}
CANDIDATES = [  # anchor alignment and direction of the score label relative to the node
    ("left", "center", -1, 0), ("right", "center", 1, 0),
    ("center", "bottom", 0, 1), ("center", "top", 0, -1),
    ("left", "bottom", 1, 1), ("right", "bottom", -1, 1),
    ("left", "top", 1, -1), ("right", "top", -1, -1),
]


def pair(e):
    a, b = sorted(e)
    return a, b


def draw_panel(fig, x0, y0, title, edges, footer, show_missed):
    ax = fig.add_axes([x0 / WIDTH, y0 / FIG_H, PW / WIDTH, PH / FIG_H])
    ax.set_xlim(0, PW)
    ax.set_ylim(0, PH)
    ax.axis("off")
    ax.set_title(title, fontsize=8, pad=4, color=DARK)
    base = EDGES["none"]
    drawn = []
    for e in sorted(base | edges, key=lambda e: tuple(sorted(e))):
        a, b = pair(e)
        if e in base and e in edges:
            style = dict(color=LIGHT, lw=1.2, ls="-", zorder=1)
        elif e in edges:
            style = dict(color=DARK, lw=1.2, ls="-", zorder=1)
        else:
            style = dict(color=LIGHT, lw=1.2, ls=(0, (1.0, 1.6)), zorder=1)
        ax.plot([POS[a][0], POS[b][0]], [POS[a][1], POS[b][1]], solid_capstyle="round", **style)
        drawn.append((a, b))
    for n, (x, y) in POS.items():
        if n in KNOWN:
            ax.add_patch(Circle((x, y), NODE_R, fc=ORANGE, ec=ORANGE, lw=0.8, zorder=3))
            ax.text(x, y, n, ha="center", va="center", fontsize=7, color="white", zorder=4)
        elif n in GENUINE:
            ax.add_patch(Circle((x, y), NODE_R, fc=BLUE, ec=BLUE, lw=0.8, zorder=3))
            ax.text(x, y, n, ha="center", va="center", fontsize=7, color="white", zorder=4)
        else:
            missed = show_missed and n in MISSED_NOW
            ax.add_patch(Circle((x, y), NODE_R, fc="white", ec=ORANGE, lw=2.0 if missed else 1.0,
                                ls=(0, (2.2, 1.4)) if missed else "-", zorder=3))
            ax.text(x, y, n, ha="center", va="center", fontsize=7, color=DARK, zorder=4)
    # node positions must not sit on another link
    for a, b in drawn:
        for n in POS:
            if n in (a, b):
                continue
            assert seg_point_dist(POS[n], POS[a], POS[b]) > NODE_R + 0.03, ("link through node", a, b, n)
    # score labels next to the hidden accounts
    rects = []
    for h in HIDDEN:
        k, n, _ = SCORE[SCENE_KEY, h]
        frac = f"{k}/{n}"
        text = frac + ("\n$\\mathbf{missed}$" if h in MISSED_NOW else "")
        x, y = POS[h]
        placed = False
        for (ha, va, dx, dy), off in [(c, d) for d in (NODE_R + 0.04, NODE_R + 0.16, NODE_R + 0.28) for c in CANDIDATES]:
            t = ax.text(x + dx * off, y + dy * off, text, ha=ha, va=va, fontsize=7, color=DARK,
                        linespacing=1.1, zorder=5,
                        bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
            rect = text_rect(ax, fig, t)
            clash = any(rects_overlap(rect, r) for r in rects)
            clash |= any(circle_hits_rect(POS[m], NODE_R, rect) for m in POS)
            clash |= any(seg_hits_rect(POS[a], POS[b], rect) for a, b in drawn)
            clash |= rect[0] < 0 or rect[1] < 0 or rect[2] > PW or rect[3] > PH
            if not clash:
                rects.append(rect)
                placed = True
                break
            t.remove()
        assert placed, ("no free place for label", title, h)
    fig.text((x0 + PW / 2) / WIDTH, (y0 - 0.22) / FIG_H, footer, ha="center", va="center", fontsize=7)
    return ax


FIG_H = 3.3
MISSED_NOW = set()
SCENE_KEY = "none"


def draw_example(path):
    global SCENE_KEY, MISSED_NOW
    fig = plt.figure(figsize=(WIDTH, FIG_H))
    panels = [
        ("(a) no hiding", "none"),
        ("(b) budget follows payload", "after"),
        ("(c) equal budget", "equal"),
    ]
    xs = [0.10, 2.225, 4.35]
    for (title, s), x0 in zip(panels, xs):
        SCENE_KEY = s
        MISSED_NOW = set(MISSED[s])
        m, e = len(MISSED[s]), ESCAPED[s]
        cv = len(set().union(*(PAYLOAD[h] for h in MISSED[s])))
        footer = f"accounts missed {m}/3, payload escaped {e}/7,\nitems with an undetected amplifier {cv}/4"
        draw_panel(fig, x0, 0.74, title, EDGES[s], footer, show_missed=True)
    handles = [
        Line2D([], [], marker="o", ls="none", ms=7, mfc=ORANGE, mec=ORANGE, label="known operation account"),
        Line2D([], [], marker="o", ls="none", ms=7, mfc="white", mec=ORANGE, mew=1.0,
               label="operation account to be found"),
        Line2D([], [], marker="o", ls="none", ms=7, mfc=BLUE, mec=BLUE, label="genuine account"),
        Line2D([], [], color=LIGHT, lw=1.2, label="link"),
        Line2D([], [], color=DARK, lw=1.2, label="new link"),
        Line2D([], [], color=LIGHT, lw=1.2, ls=(0, (1.0, 1.6)), label="lost link"),
    ]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.16 / FIG_H), ncol=3,
               frameon=False, fontsize=7, handlelength=2.0, columnspacing=1.4, labelspacing=0.5)
    fig.savefig(path, metadata=META, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- Part A: table

def fmt_frac(a, b):
    return f"{a}/{b}"


def write_table(path):
    def nb(s, h):
        k, n, g = SCORE[s, h]
        return f"{k}/{g}"

    def sc(s, h):
        k, n, _ = SCORE[s, h]
        return fmt_frac(k, n)

    def outcome(s, h):
        return "missed" if h in MISSED[s] else "flagged"

    rows = []
    for h in HIDDEN:
        cells = [h, str(PAYLOAD_SIZE[h]), nb("none", h), sc("none", h)]
        for s in ("after", "equal"):
            added = ", ".join(f"{t[0]}_{t[1]}" if len(t) > 1 else t for t in sorted(SITUATIONS[s][h].split()))
            cells += [f"${added}$", nb(s, h), sc(s, h), outcome(s, h)]
        rows.append(" & ".join(cells) + " \\\\")
    miss = ["\\multicolumn{2}{@{}l}{Accounts missed}", f"\\multicolumn{{2}}{{c}}{{{len(MISSED['none'])}/3}}"]
    esc = ["\\multicolumn{2}{@{}l}{Payload escaped}", f"\\multicolumn{{2}}{{c}}{{{ESCAPED['none']}/7}}"]
    cov = ["\\multicolumn{2}{@{}l}{Item coverage}", "\\multicolumn{2}{c}{0/4}"]
    assert len(set().union(*PAYLOAD.values())) == 4 and not MISSED["none"]
    for s in ("after", "equal"):
        kept = len(set().union(*(PAYLOAD[h] for h in MISSED[s])))
        cov.append(f"\\multicolumn{{4}}{{c}}{{{kept}/4 ({25 * kept}\\%)}}")
        miss.append(f"\\multicolumn{{4}}{{c}}{{{len(MISSED[s])}/3}}")
        pct = round(100 * ESCAPED[s] / 7)
        esc.append(f"\\multicolumn{{4}}{{c}}{{{ESCAPED[s]}/7 ({pct}\\%)}}")
    tex = "\n".join([
        "\\begin{table}[!htbp]",
        "\\centering\\footnotesize",
        "\\setlength{\\tabcolsep}{1.8pt}",
        "\\caption{The worked example in numbers. Neighbours are written as known operation / genuine; "
        "the score is the share of known operation accounts among them. An account is flagged if the "
        "score is at least one half. Both budgets add seven cover retweets in total.}",
        "\\label{tab:example}",
        "\\begin{tabular}{@{}lrrrlrrllrrl@{}}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{(a) no hiding} & \\multicolumn{4}{c}{(b) budget follows payload} "
        "& \\multicolumn{4}{c}{(c) equal budget} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}\\cmidrule(lr){9-12}",
        "\\shortstack{Ac-\\\\count} & \\shortstack{Pay-\\\\load} & \\shortstack{Known/\\\\genuine} & Score & Added & "
        "\\shortstack{Known/\\\\genuine} & Score & Outcome & Added & "
        "\\shortstack{Known/\\\\genuine} & Score & Outcome \\\\",
        "\\midrule",
        *rows,
        "\\midrule",
        " & ".join(miss) + " \\\\",
        " & ".join(esc) + " \\\\",
        " & ".join(cov) + " \\\\",
        "\\botrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    with open(path, "w") as f:
        f.write(tex)


# ----------------------------------------------------------------------------- Part B: pipeline

def draw_pipeline(path):
    W, H = 6.6, 3.4
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    texts, boxes, arrows, free = [], [], [], []

    def box(x, y, w, h, label, edge, lw, face="white", fs=7.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=face, ec=edge, lw=lw, zorder=2))
        t = ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, color=DARK,
                    linespacing=1.15, zorder=3)
        texts.append(t)
        boxes.append((x, y, x + w, y + h, t))

    def arrow(x1, y1, x2, y2, color=DARK, lw=0.8):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7,
                                     color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=1))
        arrows.append((x1, y1, x2, y2))

    def label(x, y, s, ha="left", fs=7.5, weight="normal"):
        t = ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=DARK, weight=weight, linespacing=1.15)
        texts.append(t)
        free.append(t)
        return t

    BW, BH = 0.96, 0.86
    COL_X = [0.95 + i * (BW + 0.20) for i in range(5)]
    TOP_Y, BOT_Y = 1.80, 0.42
    top = ["Tweet\nrecords",
           "Five networks\nretweet, mention,\nreply, co-retweet,\nshared hashtag",
           "Detector\ntrained on\nknown accounts",
           "Threshold\nnominal\nvalidation\nFPR of 5%",
           "Accounts\nmissed $M$\nEscaped payload $E$\nCoverage $C$"]
    bottom = ["Records +\ncover retweets\nof the accounts\nto be found",
              "Five networks,\nrebuilt",
              "Same detector,\nnot retrained",
              "Threshold:\nkept, or reset\nto 5%",
              "Accounts\nmissed $M'$\nEscaped payload $E'$\nCoverage $C'$"]
    changed = [True, True, False, True, True]
    for i in range(5):
        box(COL_X[i], TOP_Y, BW, BH, top[i], BOXGREY, 0.9)
        box(COL_X[i], BOT_Y, BW, BH, bottom[i], ORANGE if changed[i] else BOXGREY,
            1.4 if changed[i] else 0.9)
    for i in range(4):
        arrow(COL_X[i] + BW, TOP_Y + BH / 2, COL_X[i + 1], TOP_Y + BH / 2)
        arrow(COL_X[i] + BW, BOT_Y + BH / 2, COL_X[i + 1], BOT_Y + BH / 2)

    c1 = COL_X[0] + BW / 2
    c3 = COL_X[2] + BW / 2
    gap_mid = (TOP_Y + BOT_Y + BH) / 2
    arrow(c1, TOP_Y, c1, BOT_Y + BH)
    label(c1 + 0.09, gap_mid, "hide: strategy, budget $c$")
    arrow(c3, TOP_Y, c3, BOT_Y + BH)
    label(c3 + 0.09, gap_mid, "same weights")

    DEF_Y, DEF_H, DEF_W = 2.90, 0.44, 2.6
    box(c3 - DEF_W / 2, DEF_Y, DEF_W, DEF_H,
        "Defence: six copies of the records\nin which known operation accounts hide",
        GREEN, 1.2, face="#e9faf5")
    arrow(c3, DEF_Y, c3, TOP_Y + BH, color=GREEN, lw=1.0)
    label(c3 + 0.09, (DEF_Y + TOP_Y + BH) / 2, "training only")

    label(0.10, TOP_Y + BH / 2, "Without\nhiding", fs=8, weight="bold")
    label(0.10, BOT_Y + BH / 2, "With\nhiding", fs=8, weight="bold")
    label(0.10, 0.14, "Orange edge: changed by hiding.   Grey edge: unchanged.   Green: defence.", fs=7)

    # ---- checks: text inside its box, no text overlaps, no arrow crosses text, free text clear of boxes
    fig.canvas.draw()
    rects = {}
    for x0, y0, x1, y1, t in boxes:
        r = text_rect(ax, fig, t)
        rects[id(t)] = r
        assert r[0] >= x0 + 0.03 and r[2] <= x1 - 0.03 and r[1] >= y0 + 0.02 and r[3] <= y1 - 0.02, (
            "text leaves its box", t.get_text())
    for t in free:
        r = text_rect(ax, fig, t)
        rects[id(t)] = r
        for x0, y0, x1, y1, _ in boxes:
            assert not rects_overlap(r, (x0, y0, x1, y1), 0.0), ("free text in a box", t.get_text())
    all_t = list(rects.values())
    for i in range(len(all_t)):
        for j in range(i + 1, len(all_t)):
            assert not rects_overlap(all_t[i], all_t[j], 0.0), "text overlap"
    for x1, y1, x2, y2 in arrows:
        for r in all_t:
            assert not seg_hits_rect((x1, y1), (x2, y2), r, margin=0.02), "arrow crosses text"
    print("pipeline checks passed: text in boxes, no text overlap, no arrow through text")
    fig.savefig(path, metadata=META, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- main

if __name__ == "__main__":
    out_dir = os.path.join(HERE, "figures")
    os.makedirs(out_dir, exist_ok=True)
    draw_example(os.path.join(out_dir, "example.pdf"))
    draw_pipeline(os.path.join(out_dir, "pipeline.pdf"))
    write_table(os.path.join(HERE, "tab_example.tex"))
    print("wrote figures/example.pdf, figures/pipeline.pdf, tab_example.tex")
