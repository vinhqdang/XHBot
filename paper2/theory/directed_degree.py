"""Direction, degree and uncertainty of the camouflage measurements on MGTAB.

An arc (u, v) means that u acts on v: u follows, mentions, replies to or quotes v. The release
stores the follower relation the other way round (source is followed by target), so it is reversed.
Views of a relation, each a set of (reader, alter) entries over which the reader averages:
  union   alters tied in either direction (the measurement of the submitted version)
  out     accounts the reader acts on
  in      accounts that act on the reader
  recip   alters tied in both directions
For every view: rho, eta, class degrees, the endpoint identity, the criterion with class-specific
degrees, and the account-level error, which uses each account's own degree and composition.

Usage: python directed_degree.py --npz mgtab.npz   (arrays edge_index, edge_type, X, label_bot)
"""
import argparse, json
import numpy as np
from scipy.stats import norm
import mgtab

NAMES = ["follower", "friend", "mention", "reply", "quote", "shared URL", "shared hashtag"]


def criterion(rho, eta, DB, DH, r):
    sB = np.sqrt((1 + rho * (1 - rho) * r * r) / DB); sH = np.sqrt((1 + eta * (1 - eta) * r * r) / DH)
    return 2 * abs(1 - rho - eta) / (sB + sH)


def rho_star(kappa, DB, DH, r, n=200001):
    """Smallest rho at which the ratio falls to one when eta = kappa * rho; None if it never exceeds one."""
    x = np.linspace(0, min(1, 1 / kappa) if kappa > 0 else 1, n)
    below = np.where(criterion(x, kappa * x, DB, DH, r) <= 1)[0]
    return None if len(below) == 0 or below[0] == 0 else float(x[below[0]])


def account_error(mB, dB, mH, dH, r, grid=801):
    """Balanced error of the best threshold, either orientation, when account i has a N(m_i, 1/d_i) mean."""
    t = np.linspace(-r / 2 - 1.5, r / 2 + 1.5, grid)
    def cdf(m, d):   # accounts grouped by (mean, degree) to keep this fast
        u, w = np.unique(np.stack([m, d], 1), axis=0, return_counts=True)
        return (w[:, None] * norm.cdf((t[None] - u[:, :1]) * np.sqrt(u[:, 1:]))).sum(0) / w.sum()
    e = .5 * (cdf(mB, dB) + 1 - cdf(mH, dH))
    return float(min(e.min(), (1 - e).min()))


def views(s, d, n, directed):
    k = np.unique(s.astype(np.int64) * n + d); k = k[k // n != k % n]
    rev = np.unique((k % n) * n + k // n)
    out = {"union": np.union1d(k, rev)}
    if directed:
        out.update(out=k, **{"in": rev}, recip=np.intersect1d(k, rev))
    return {a: (v // n, v % n) for a, v in out.items()}


def describe(rd, al, y, c, r, rs, rng, boot=200):
    n = len(y); deg = np.bincount(rd, minlength=n)
    x = np.bincount(rd, weights=(y[rd] != y[al]).astype(float), minlength=n)
    B, H = y == 1, y == 0; b, h = B & (deg > 0), H & (deg > 0)
    q = lambda i: x[i] / deg[i]
    hm = lambda i: 1 / np.mean(1 / deg[i])
    def stats(ib, ih, r):
        rho, eta = q(ib).mean(), q(ih).mean()
        return rho, eta, criterion(rho, eta, hm(ib), hm(ih), r), account_error(
            r / 2 * (1 - 2 * q(ib)), deg[ib], -r / 2 * (1 - 2 * q(ih)), deg[ih], r)
    ib, ih = np.where(b)[0], np.where(h)[0]
    rho, eta, g, e = stats(ib, ih, r)
    bs = np.array([stats(rng.choice(ib, len(ib)), rng.choice(ih, len(ih)), rs[j % len(rs)]) +
                   (norm.cdf(-rs[j % len(rs)] / 2),) for j in range(boot)])
    ci = lambda v: [float(np.quantile(v, p)) for p in (.025, .975)]
    rS, eS = x[B].sum() / deg[B].sum(), x[H].sum() / deg[H].sum()
    kappa = c * deg[B].mean() / deg[H].mean()
    return dict(entries=int(len(rd)), share_bots_tied=float(b.sum() / B.sum()), share_humans_tied=float(h.sum() / H.sum()),
                rho=float(rho), rho_ci=ci(bs[:, 0]), eta=float(eta), eta_ci=ci(bs[:, 1]),
                rho_sums=float(rS), eta_sums=float(eS), kappa=float(kappa), kappa_rho=float(kappa * rS),
                mean_deg_bot=float(deg[B].mean()), mean_deg_human=float(deg[H].mean()),
                median_deg_bot=float(np.median(deg[b])), median_deg_human=float(np.median(deg[h])),
                harm_deg_bot=float(hm(ib)), harm_deg_human=float(hm(ih)),
                ratio=float(g), ratio_ci=ci(bs[:, 2]), ratio_sums=float(criterion(rS, eS, hm(ib), hm(ih), r)),
                rho_star=rho_star(kappa, hm(ib), hm(ih), r),
                rho_star_shares=rho_star(eta / rho, hm(ib), hm(ih), r) if eta > 0 else None,   # slope of the mean shares
                err=e, err_ci=ci(bs[:, 3]), err_attr=float(norm.cdf(-r / 2)),
                excess_ci=ci(bs[:, 3] - bs[:, 4]), bb=int(((y[rd] == 1) & (y[al] == 1)).sum()),
                bot_reads_human=int(((y[rd] == 1) & (y[al] == 0)).sum()),
                human_reads_bot=int(((y[rd] == 0) & (y[al] == 1)).sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--npz", required=True)
    ap.add_argument("--out", default="directed_degree.json"); a = ap.parse_args()
    d = np.load(a.npz); ei, et, X, y = d["edge_index"], d["edge_type"], d["X"], d["label_bot"].astype(int)
    c = float((y == 1).sum() / (y == 0).sum()); n = len(y)
    rs = json.load(open("r_splits.json"))["r"]; r = float(np.mean(rs)); rng = np.random.default_rng(0)
    arcs = {}
    for t, nm in enumerate(NAMES):
        s, q = ei[:, et == t]
        arcs[nm] = (q, s) if t == 0 else (s, q)
    f, g = arcs["follower"], arcs["friend"]
    arcs["follow, both records"] = (np.r_[f[0], g[0]], np.r_[f[1], g[1]])
    key = lambda p: np.unique(p[0].astype(np.int64) * n + p[1])
    res = dict(c=c, r=r, follower_arcs_also_in_friend=float(np.isin(key(f), key(g)).mean()), relations={})
    print(f"c={c:.4f} r={r:.3f} follower arcs also in friend {res['follower_arcs_also_in_friend']:.3f}")
    for nm, (s, q) in arcs.items():
        for v, (rd, al) in views(s, q, n, not nm.startswith("shared")).items():
            o = describe(rd, al, y, c, r, rs, rng); res["relations"][f"{nm}|{v}"] = o
            F = lambda p: f"[{p[0]:.3f},{p[1]:.3f}]"
            print(f"{nm:>20} {v:>5} n={o['entries']:>6} tied {o['share_bots_tied']:.2f}/{o['share_humans_tied']:.2f} rho {o['rho']:.3f}{F(o['rho_ci'])} "
                  f"eta {o['eta']:.3f} | sums {o['rho_sums']:.3f} {o['eta_sums']:.4f} k*rho {o['kappa_rho']:.4f} kap {o['kappa']:.3f} | hD {o['harm_deg_bot']:.2f}/{o['harm_deg_human']:.2f} "
                  f"ratio {o['ratio']:.2f}{F(o['ratio_ci'])} sums {o['ratio_sums']:.2f} rho* {o['rho_star']} | err {o['err']:.3f}{F(o['err_ci'])} vs {o['err_attr']:.3f} exc {F(o['excess_ci'])}")
    # directed endpoint identities on the follow relation: arcs of one class are the entries of the other
    U, I = res["relations"]["friend|out"], res["relations"]["friend|in"]
    res["directed_identity"] = dict(
        eta_in=I["eta_sums"], from_rho_out=c * U["rho_sums"] * U["mean_deg_bot"] / I["mean_deg_human"],
        eta_out=U["eta_sums"], from_rho_in=c * I["rho_sums"] * I["mean_deg_bot"] / U["mean_deg_human"])
    print(res["directed_identity"])
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
