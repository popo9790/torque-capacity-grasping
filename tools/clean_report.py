"""Report for the clean protocol (scripts/run_clean.sh, tools/torque_test.py). All sampled grasps, no filtering.

Per grasp: torque tolerance = median over its copies (0 = dropped before the torque started).
  both = min(tolerance +x, tolerance -x)  (a drill runs in both directions)
Per arm: median / mean tolerance, share still holding at each torque (survival curve), share that held the weight;
differences vs a reference arm with 95% CIs (independent grasp resampling, 5000) and Mann-Whitney p.
Also: squeeze sensitivity (delta 0 / 0.1 / 0.2 / 0.3) and the contact-force distribution over the hand during the ramp.

usage: python tools/clean_report.py
"""
import glob, os
import numpy as np
from scipy.stats import mannwhitneyu

import sys
R = __file__.rsplit("/tools/", 1)[0]; D = f"{R}/" + (sys.argv[1] if len(sys.argv) > 1 else "res_clean")
ARMS = ["orig", "handle", "palm", "rl", "thumb", "all", "no_palm", "no_rl", "no_thumb"]
LABEL = {"orig": "DGA (original)", "handle": "+ handle", "palm": "+ handle + palm", "rl": "+ handle + ring/little",
         "thumb": "+ handle + thumb", "all": "all terms", "no_palm": "all - palm", "no_rl": "all - ring/little",
         "no_thumb": "all - thumb"}
TH = [0.5, 1.0, 2.0, 3.0, 4.0]
rng = np.random.default_rng(0)


def tol(arm, tag, d="0.3"):
    fs = [f"{D}/{arm}_{tag}_d{d}_c{c}.npz" for c in range(4)]
    if not all(os.path.exists(f) for f in fs):
        return None
    out = []
    for f in fs:
        z = np.load(f, allow_pickle=True); g = z["grasp_idx"]; t = z["tolerance"]
        out += [np.median(t[g == i]) for i in range(g.max() + 1)]
    return np.array(out)


def summary(x):
    return {"median": np.median(x), "mean": np.mean(x), "held": np.mean(x > 0), **{f">={t}": np.mean(x >= t) for t in TH}}


def table(cond_label, get, ref="handle"):
    T = {a: get(a) for a in ARMS}; T = {a: v for a, v in T.items() if v is not None}
    if not T:
        return T
    print(f"\n=== {cond_label}")
    print(f"{'arm':24s} {'n':>4s} {'median':>7s} {'mean':>6s} {'held':>6s} " + " ".join(f"{'>=' + str(t):>6s}" for t in TH))
    for a, x in T.items():
        s = summary(x)
        print(f"{LABEL[a]:24s} {len(x):4d} {s['median']:7.2f} {s['mean']:6.2f} {100 * s['held']:5.0f}% " +
              " ".join(f"{100 * s['>=' + str(t)]:5.0f}%" for t in TH))
    for r in [ref, "all"]:
        if r not in T:
            continue
        print(f"  differences vs {LABEL[r]} (mean tolerance, Nm; share >= 1 Nm, pts) [95% CI], Mann-Whitney p")
        for a, x in T.items():
            if a == r or (r == "all" and not a.startswith("no_")):
                continue
            y = T[r]
            bd = np.array([x[rng.integers(0, len(x), len(x))].mean() - y[rng.integers(0, len(y), len(y))].mean() for _ in range(5000)])
            bs = np.array([np.mean(x[rng.integers(0, len(x), len(x))] >= 1) - np.mean(y[rng.integers(0, len(y), len(y))] >= 1) for _ in range(5000)])
            p = mannwhitneyu(x, y).pvalue
            print(f"    {LABEL[a]:24s} {x.mean() - y.mean():+.2f} [{np.percentile(bd, 2.5):+.2f},{np.percentile(bd, 97.5):+.2f}]  "
                  f"{100 * (np.mean(x >= 1) - np.mean(y >= 1)):+4.0f} [{100 * np.percentile(bs, 2.5):+.0f},{100 * np.percentile(bs, 97.5):+.0f}]  p={p:.1e}")
    return T


both = lambda a, w="g": (None if tol(a, f"{w}_pos") is None or tol(a, f"{w}_neg") is None else np.minimum(tol(a, f"{w}_pos"), tol(a, f"{w}_neg")))
table("WITH WEIGHT, both directions (min of +x and -x)  <- main result", lambda a: both(a, "g"))
table("with weight, +x", lambda a: tol(a, "g_pos"))
table("with weight, -x", lambda a: tol(a, "g_neg"))
table("weightless, both directions", lambda a: both(a, "w"))

print("\n=== squeeze sensitivity (with weight, both directions): mean tolerance Nm / share >= 1 Nm")
for a in ["orig", "handle", "all"]:
    row = f"  {LABEL[a]:24s}"
    for d in ["0.0", "0.1", "0.2", "0.3"]:
        p, n = tol(a, "g_pos", d), tol(a, "g_neg", d)
        row += f"  d={d}: " + (f"{np.minimum(p, n).mean():.2f} / {100 * np.mean(np.minimum(p, n) >= 1):3.0f}%" if p is not None and n is not None else "   -   ")
    print(row)

print("\n=== contact-force distribution during the ramp (with weight; grasps that held the weight)")
GROUPS = {"palm": ["palm"], "thumb": ["th"], "index": ["ff"], "middle": ["mf"], "ring": ["rf"], "little": ["lf"]}
for tag in ["g_pos", "g_neg"]:
    print(f"  torque {tag[-3:]}: share of total contact force at torque onset -> just before failure (or at 3 Nm if held)")
    for a in ARMS:
        f = f"{D}/forces_{a}_{tag}.npz"
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True); F = z["contact_force"].astype(float); T = z["force_tau"]; t = z["tolerance"]
        names = [str(n).replace("robot0_", "") for n in z["body_names"]]
        ok = t > 0.2
        if ok.sum() < 5:
            continue
        on = np.argmax(T > 0.05, axis=1)
        end = np.array([np.searchsorted(T[i], min(0.9 * t[i], 3.0)) for i in range(len(t))]).clip(0, F.shape[1] - 1)
        def share(idx):
            tot = np.array([F[i, idx[i]].sum() for i in np.where(ok)[0]]) + 1e-6
            return {g: np.median([F[i, idx[i]][[j for j, n in enumerate(names) if any(n.startswith(p) for p in ps)]].sum() / tt
                                  for i, tt in zip(np.where(ok)[0], tot)]) for g, ps in GROUPS.items()}
        s0, s1 = share(on), share(end)
        print(f"    {LABEL[a]:24s} " + " ".join(f"{g} {100 * s0[g]:3.0f}->{100 * s1[g]:3.0f}%" for g in GROUPS))
