"""Experiments U / U2 (scripts/run_expU.sh, run_expU2.sh): which part of the v2 structure objective is torque-specific, and
do the objective's other parts or the test interact with it? Converged protocol C (torque and pushes), first seed per hand.
Per comparison B vs A (same generated grasps):
  paired   Q over all generated grasps (0 = dropped by the static screen or before the torque), mean difference and t
  dS_min   paired S_min difference on grasps tested in both arms
  equal S_min: 1-to-1 matching |dS| <= 1 N (as before), and regression over both arms' tested grasps
           Q ~ arm + S_min + S_min^2 (arm coefficient, t) = the shift of the torque-vs-stability frontier
  grip     (U2 contact-force runs, +x, 300-grasp subsets) Q+x ~ arm + F + F^2, F = total hand-object normal force at the
           torque onset: the arm effect at equal grip force
plus a frontier table: mean Q per pooled S_min quintile.
usage (dga env, repo root): python tools/expU_analysis.py
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage
from v2_compare import matched
from handfree_features import features, NAMES
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]; I = {n: i for i, n in enumerate(NAMES)}
HANDS = {"Shadow": ("dtq", "fc", "s121", "fcbase_s121", "fcv2_s121"), "Allegro": ("al", "", "s141", "base_s141", "v2_s141"),
         "LEAP": ("lp", "", "s151", "base_s151", "v2_s151"), "Dex3-1": ("d3", "", "s191", "base_s191", "v2_s191"),
         "MANO": ("mn", "", "s201", "base_s201", "v2_s201")}


def arm(D, a):
    S = f"{R}/res_{D}/{a}_C"
    if not (os.path.exists(f"{S}_unisq_torque_neg.npz") and os.path.exists(f"{S}_force_nz.npz")):
        return None
    r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"]); q = np.where(r["held"], r["both"], 0.0)
    sm = np.min(np.stack([load([f"{S}_force_{d}.npz"])[0] for d in DIRS]), 0)
    if D == "mn":
        g = f"{R}/grasps/{D}/{a}_offref.npz"; src = np.arange(len(np.load(g)["qpos"]))
    else:
        g = f"{R}/grasps/{D}/{a}_held.npz"; src = np.load(g)["held_src_idx"]
    N = len(np.load(f"{R}/grasps/{D}/{a}_offref.npz")["qpos"])
    return dict(q=q, sm=sm, src=src, N=N)


def ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; cov = e @ e / (len(y) - X.shape[1]) * np.linalg.pinv(X.T @ X)
    return b, np.sqrt(np.diag(cov))


def compare(D, a, b):
    """B (b) vs A (a)"""
    A, B = arm(D, a), arm(D, b)
    if A is None or B is None:
        return None
    QA = np.zeros(A["N"]); QA[A["src"]] = A["q"]; QB = np.zeros(B["N"]); QB[B["src"]] = B["q"]; d = QB - QA
    out = dict(qa=QA.mean(), qb=QB.mean(), pd=d.mean(), pt=d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
    both = np.intersect1d(A["src"], B["src"]); ia = np.searchsorted(A["src"], both); ib = np.searchsorted(B["src"], both)
    ds = B["sm"][ib] - A["sm"][ia]; out.update(sa=A["sm"].mean(), sb=B["sm"].mean(), ds=ds.mean(), dst=ds.mean() / (ds.std(ddof=1) / np.sqrt(len(ds))))
    m, se, ratio = matched(B["q"], B["sm"], A["q"], A["sm"]); out.update(mm=m, mse=se, mr=ratio)
    y = np.r_[A["q"], B["q"]]; s = np.r_[A["sm"], B["sm"]]; z = (s - s.mean()) / s.std(); arm_ = np.r_[np.zeros(len(A["q"])), np.ones(len(B["q"]))]
    bb, se2 = ols(y, np.c_[arm_, np.ones_like(z), z, z ** 2]); out.update(rb=bb[0], rt=bb[0] / se2[0])
    return out


def frontier(D, arms):
    X = {a: arm(D, a) for a in arms}; X = {a: x for a, x in X.items() if x is not None}
    if not X:
        return
    s = np.concatenate([x["sm"] for x in X.values()]); edges = np.percentile(s, [0, 20, 40, 60, 80, 100]); edges[-1] += 1e-6
    print(f"     frontier (mean Q per pooled S_min quintile; edges {' / '.join(f'{e:.0f}' for e in edges)} N):")
    for a, x in X.items():
        k = np.clip(np.searchsorted(edges, x["sm"], side="right") - 1, 0, 4)
        print(f"       {a:16s} " + "  ".join(f"{x['q'][k == i].mean():4.2f}({(k == i).sum():3d})" if (k == i).any() else "   -     " for i in range(5)))


def grip(D, a):
    f = f"{R}/res_{D}/{a}_CF_unisq_torque_pos.npz"
    if not os.path.exists(f):
        return None
    z = np.load(f); F = z["contact_force"].astype(float).sum(2)   # [N, samples]
    k_on = int(z["rows_before_motor"]) - 1; j = min(F.shape[1] - 1, max(0, k_on // 3))
    ff, kk = z["first_fail_row"], int(z["rows_before_motor"]); held = ~((ff >= 0) & (ff < kk))
    return np.where(held, z["tolerance"], 0.0), F[:, j], held


def grip_compare(D, a, b):
    A, B = grip(D, a), grip(D, b)
    if A is None or B is None:
        return None
    y = np.r_[A[0], B[0]]; f = np.r_[A[1], B[1]]; arm_ = np.r_[np.zeros(len(A[0])), np.ones(len(B[0]))]
    ok = np.isfinite(f)          # float16 overflow (> 65 kN) = a solver blow-up sample: excluded and counted
    y, f, arm_ = y[ok], f[ok], arm_[ok]; z = (f - f.mean()) / (f.std() + 1e-9)
    bb, se = ols(y, np.c_[arm_, np.ones_like(z), z, z ** 2])
    return dict(fa=np.median(f[arm_ == 0]), fb=np.median(f[arm_ == 1]), qa=y[arm_ == 0].mean(), qb=y[arm_ == 1].mean(), gb=bb[0], gt=bb[0] / se[0], nbad=int((~ok).sum()))


def line(lab, o):
    if o is None:
        return f"     {lab:30s} missing"
    return (f"     {lab:30s} Q {o['qa']:.2f} -> {o['qb']:.2f} paired {o['pd']:+.3f} (t {o['pt']:+5.1f}) | S_min {o['sa']:.1f} -> {o['sb']:.1f} "
            f"(paired {o['ds']:+.1f}, t {o['dst']:+.1f}) | equal S_min: match {o['mm']:+.2f}+-{o['mse']:.2f} ({o['mr']:.2f}x), regression {o['rb']:+.2f} (t {o['rt']:+.1f})")


if __name__ == "__main__":
    for h, (D, P, SD, BA, VA) in HANDS.items():
        n = lambda x: f"{P}{x}_{SD}"
        print(f"== {h}")
        comps = [("wrapU vs base", BA, n("wrapU")), ("v2 vs base", BA, VA), ("v2 vs wrapU", n("wrapU"), VA)]
        if D in ("dtq", "mn"):
            comps = [("PRIMARY spanU vs wrapU", n("wrapU"), n("spanU"))] + comps + [("spanU vs base", BA, n("spanU")), ("wsU vs wrapU", n("wrapU"), n("wsU"))]
        comps += [("regU vs base", BA, n("regU")), ("wrapU vs regU", n("regU"), n("wrapU")), ("v2 vs regU", n("regU"), VA), ("v2sel vs v2", VA, n("v2sel"))]
        for lab, a, b in comps:
            print(line(lab, compare(D, a, b)))
        arms_ = [BA, n("regU"), n("wrapU"), VA, n("v2sel")] + ([n("spanU"), n("wsU")] if D in ("dtq", "mn") else [])
        frontier(D, arms_)
        for lab, a, b in [("grip: wrapU vs base", BA, n("wrapU")), ("grip: v2 vs base", BA, VA), ("grip: regU vs base", BA, n("regU")),
                          ("grip: spanU vs wrapU", n("wrapU"), n("spanU"))]:
            o = grip_compare(D, a, b)
            if o is not None:
                print(f"     {lab:30s} grip force (median) {o['fa']:.0f} -> {o['fb']:.0f} N [{o['nbad']} non-finite excluded], Q+x {o['qa']:.2f} -> {o['qb']:.2f}; at equal grip force {o['gb']:+.2f} (t {o['gt']:+.1f})")
