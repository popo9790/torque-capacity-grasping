"""Dexonomy grasps vs the refined DGA arms in the same IsaacLab clean torque test (tools/torque_test.py --hold_drill).

Per grasp: tolerance = median over copies (0 = dropped before the torque started, i.e. did not hold the weight).
both = min(+x, -x). Dexonomy: res_dexo/<set>_<cond>_d<delta>.npz; DGA: res_ref/<arm>_<cond>_d<delta>_c<chunk>.npz.

usage: python tools/dexo_report.py
"""
import os
import numpy as np
from scipy.stats import mannwhitneyu

R = __file__.rsplit("/tools/", 1)[0]
TH = [0.5, 1.0, 2.0]
rng = np.random.default_rng(0)


def per_grasp(files):
    if not files or not all(os.path.exists(f) for f in files):
        return None
    out = []
    for f in files:
        z = np.load(f, allow_pickle=True); g = z["grasp_idx"]; t = z["tolerance"]
        out += [np.median(t[g == i]) for i in range(g.max() + 1)]
    return np.array(out)


def dexo(s, tag, d):
    return per_grasp([f"{R}/res_dexo/{s}_{tag}_d{d}.npz"])


def dga(a, tag, d):
    return per_grasp([f"{R}/res_ref/{a}_{tag}_d{d}_c{c}.npz" for c in range(4)])


ROWS = [("Dexonomy (handle sampling)", dexo, "dexoh"), ("Dexonomy (full drill)", dexo, "dexof"),
        ("Dexonomy squeeze pose (handle)", dexo, "dexohsq"), ("Dexonomy squeeze pose (full)", dexo, "dexofsq"),
        ("DGA original (refined)", dga, "orig"), ("DGA + handle (refined)", dga, "handle"), ("DGA all terms (refined)", dga, "all")]


def both(fn, k, w, d):
    p, n = fn(k, f"{w}_pos", d), fn(k, f"{w}_neg", d)
    return None if p is None or n is None else np.minimum(p, n)


def table(title, w, d):
    T = {lab: both(fn, k, w, d) for lab, fn, k in ROWS}; T = {k: v for k, v in T.items() if v is not None}
    if not T:
        return
    print(f"\n=== {title}")
    print(f"{'':32s} {'n':>4s} {'held weight':>11s} {'mean Nm':>8s} {'median':>7s} " + " ".join(f"{'>=' + str(t):>6s}" for t in TH))
    for lab, x in T.items():
        print(f"{lab:32s} {len(x):4d} {100 * np.mean(x > 0):10.0f}% {x.mean():8.2f} {np.median(x):7.2f} " +
              " ".join(f"{100 * np.mean(x >= t):5.0f}%" for t in TH))
    ref = "DGA all terms (refined)"
    if ref in T:
        for lab in [l for l in T if l.startswith("Dexonomy")]:
            x, y = T[lab], T[ref]
            bd = [x[rng.integers(0, len(x), len(x))].mean() - y[rng.integers(0, len(y), len(y))].mean() for _ in range(3000)]
            print(f"  {lab} - {ref}: mean {x.mean() - y.mean():+.2f} Nm [{np.percentile(bd, 2.5):+.2f},{np.percentile(bd, 97.5):+.2f}], "
                  f"p={mannwhitneyu(x, y).pvalue:.1e}")


table("WITH WEIGHT, both directions, squeeze delta 0.3 (main protocol)", "g", "0.3")
table("WITH WEIGHT, both directions, NO squeeze (delta 0)", "g", "0.0")
table("weightless, both directions, delta 0.3", "w", "0.3")
for lab, k in [("handle", "dexoh"), ("full", "dexof")]:
    p = os.path.join(R, "grasps/c", f"{k}_grasp_off.npz")
    if os.path.exists(p) and dexo(k, "g_pos", "0.3") is not None:
        s = np.load(p)["dexo_succ"]
        for d in ["0.0", "0.3"]:
            x = both(dexo, k, "g", d)
            if x is not None:
                print(f"  Dexonomy {lab}, delta {d}: Dexonomy-eval success {100 * np.mean(x[s] > 0):.0f}% held (n={s.sum()}) "
                      f"vs failed {100 * np.mean(x[~s] > 0):.0f}% (n={(~s).sum()}); mean Nm {x[s].mean():.2f} vs {x[~s].mean():.2f}")
