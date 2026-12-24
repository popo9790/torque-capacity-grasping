"""Guidance arms (scripts/run_power.sh, run_thumb.sh): static torque tolerance per arm, differences vs control, and
the effect of post-hoc selection with a FIXED feature score.

Per grasp (4 copies): balance (+x run), capacities cap+ / cap- (weightless, 5 Nm ramps, re-referenced at motor onset);
end-to-end weaker-direction tolerance y = min(cap+, cap-) if balanced in both runs (>= half the copies), else 0.
Selection score (fixed in advance from the split-half study): rank-z of n_links + has_rf + has_lf + has_th.

usage: python tools/power_report.py
"""
import os
import numpy as np
from scipy.stats import rankdata

R = __file__.rsplit("/tools/", 1)[0]; S = f"{R}/res_study"
ARMS = [a for a in ["control", "wrap", "power", "power_wrap", "power_wrap_thumb"] if os.path.exists(f"{S}/p_{a}_neg.npz")]
rng = np.random.default_rng(0)


def per_grasp(f):
    d = np.load(f, allow_pickle=True); tp, tr, tau, gi = d["ts_pos_err"], d["ts_rot_err"], d["ts_tau"], d["grasp_idx"]
    k = tp.shape[1] - tau.shape[1]
    bad = (tp >= 0.02) | (tr >= 10); first = np.where(bad.any(1), bad.argmax(1), 10 ** 6)
    b = (np.nan_to_num(d["take_t"], nan=99.0) < 2.0) & (first >= k)
    cp = np.full(len(tp), float(tau.max())); mid = b & (first < 10 ** 6); cp[mid] = tau[mid, np.minimum(first[mid] - k, tau.shape[1] - 1)]
    G = gi.max() + 1
    return (np.array([b[gi == g].mean() for g in range(G)]),
            np.array([np.median(cp[(gi == g) & b]) if ((gi == g) & b).any() else np.nan for g in range(G)]))


D = {}
for a in ARMS:
    bp, cp = per_grasp(f"{S}/p_{a}_pos.npz"); bn, cn = per_grasp(f"{S}/p_{a}_neg.npz"); bw, cw = per_grasp(f"{S}/p_{a}_w.npz")
    M = np.load(f"{S}/p_{a}_metrics.npz")
    y = np.where((bp >= 0.5) & (bn >= 0.5), np.fmin(cp, cn), 0.0)
    raw = 512
    D[a] = dict(bal=bp, cp=cp, cn=cn, y=y, bw=bw, cw=cw, M=M, n=len(y), raw=raw)
z = lambda x: (rankdata(x) - rankdata(x).mean()) / max(rankdata(x).std(), 1e-9)


def bdiff(xa, xb, f, B=3000):
    return np.array([f(xa[rng.integers(0, len(xa), len(xa))]) - f(xb[rng.integers(0, len(xb), len(xb))]) for _ in range(B)])


print("=== guidance arms (static grip; capacities = medians over balanced grasps, Nm)")
print(f"{'arm':17s} {'pass':>8s} {'balance':>8s} {'cap+':>5s} {'cap-':>5s} {'weaker':>7s} {'e2e mean':>9s} {'>=1.5':>6s} {'bal_w':>6s} {'cap_w':>6s} {'good/512':>9s}")
for a, r in D.items():
    bm = r["bal"] >= 0.5; w = np.fmin(r["cp"], r["cn"])[bm]
    print(f"{a:17s} {r['n']:4d}/512 {100 * r['bal'].mean():7.0f}% {np.nanmedian(r['cp'][bm]):5.2f} {np.nanmedian(r['cn'][bm]):5.2f} "
          f"{np.nanmedian(w):7.2f} {r['y'].mean():9.2f} {100 * np.mean(r['y'] >= 1.5):5.0f}% {100 * r['bw'].mean():5.0f}% "
          f"{np.nanmedian(r['cw']):6.2f} {r['n'] * np.mean(r['y'] >= 1.5):9.0f}")
c0 = D["control"]
print("\ndifference vs control (95% CI):")
for a in ARMS[1:]:
    r = D[a]
    d1 = bdiff(r["y"], c0["y"], np.mean); d2 = bdiff(r["y"], c0["y"], lambda x: np.mean(x >= 1.5)); d3 = bdiff(r["bal"], c0["bal"], np.mean)
    print(f"  {a:17s} e2e {r['y'].mean() - c0['y'].mean():+.2f} [{np.percentile(d1, 2.5):+.2f},{np.percentile(d1, 97.5):+.2f}] Nm | "
          f">=1.5 {100 * (np.mean(r['y'] >= 1.5) - np.mean(c0['y'] >= 1.5)):+.0f} [{100 * np.percentile(d2, 2.5):+.0f},{100 * np.percentile(d2, 97.5):+.0f}] | "
          f"balance {100 * (r['bal'].mean() - c0['bal'].mean()):+.0f} [{100 * np.percentile(d3, 2.5):+.0f},{100 * np.percentile(d3, 97.5):+.0f}]")
if "power_wrap_thumb" in D:
    r, b = D["power_wrap_thumb"], D["power_wrap"]
    d1 = bdiff(r["y"], b["y"], np.mean); d3 = bdiff(r["bal"], b["bal"], np.mean)
    print(f"  thumb vs power_wrap: e2e {r['y'].mean() - b['y'].mean():+.2f} [{np.percentile(d1, 2.5):+.2f},{np.percentile(d1, 97.5):+.2f}] | "
          f"balance {100 * (r['bal'].mean() - b['bal'].mean()):+.0f} [{100 * np.percentile(d3, 2.5):+.0f},{100 * np.percentile(d3, 97.5):+.0f}]")

print("\n=== contact features")
print(f"{'arm':17s} {'palm':>5s} {'ring':>5s} {'little':>6s} {'thumb':>6s} {'th_opp':>7s} {'n_links':>8s} {'sectors':>8s}")
for a, r in D.items():
    M = r["M"]
    print(f"{a:17s} {100 * np.mean(M['has_palm'] > .5):4.0f}% {100 * np.mean(M['has_rf'] > .5):4.0f}% {100 * np.mean(M['has_lf'] > .5):5.0f}% "
          f"{100 * np.mean(M['has_th'] > .5):5.0f}% {np.nanmedian(M['thumb_opp']):7.0f} {np.median(M['n_links']):8.1f} {np.median(M['sectors']):8.1f}")

print("\n=== guidance + selection (fixed score; keep the top quarter of each arm's filtered grasps)")
print(f"{'arm':17s} {'all: e2e':>9s} {'>=1.5':>6s} | {'top 25%: e2e':>13s} {'>=1.5':>6s} {'balance':>8s} | {'good/512 kept':>13s}")
for a, r in D.items():
    M = r["M"]; sc = z(M["n_links"]) + z(M["has_rf"]) + z(M["has_lf"]) + z(M["has_th"])
    top = sc >= np.quantile(sc, 0.75)
    print(f"{a:17s} {r['y'].mean():9.2f} {100 * np.mean(r['y'] >= 1.5):5.0f}% | {r['y'][top].mean():13.2f} {100 * np.mean(r['y'][top] >= 1.5):5.0f}% "
          f"{100 * r['bal'][top].mean():7.0f}% | {np.sum(r['y'][top] >= 1.5):13d}")
