"""Experiment Z (scripts/run_expZ.sh): the drill. H1 / H2 (capacity as a criterion, base arm, blind selection
res_z/select_<hand>.npz) as tools/expX_analysis.py, H3 (capacity in the refinement, cap vs base) as tools/expY_analysis.py.
usage (dga env, repo root): python tools/expZ_analysis.py
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage
from v2_compare import matched
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]; HANDS = ["shadow", "allegro", "leap", "dex3", "mano"]


def arm(a, h):
    S = f"{R}/res_z/{a}_{h}_C"
    if not (os.path.exists(f"{S}_unisq_torque_neg.npz") and os.path.exists(f"{S}_force_nz.npz")):
        return None
    r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"])
    tm = [str(t) for t in np.load(f"{R}/grasps/z/{a}_{h}_test.npz", allow_pickle=True)["tmpl"]]; T = sorted(set(tm))
    hs = np.load(f"{R}/grasps/z/{a}_{h}_held.npz"); N = len(np.load(f"{R}/grasps/z/{a}_{h}_offref.npz")["qpos"])
    return dict(q=np.where(r["held"], r["both"], 0.0), sm=np.min(np.stack([load([f"{S}_force_{d}.npz"])[0] for d in DIRS]), 0),
                cap=np.load(f"{R}/res_z/capHF_{a}_{h}.npz")["cap"], fe=np.array([T.index(t) for t in tm]), nheld=len(hs["qpos"]), N=N)


def fit(y, x, sm, fe):
    z = (sm - sm.mean()) / (sm.std() + 1e-9); A = np.c_[x, z, z ** 2, np.eye(fe.max() + 1)[fe]]
    b = np.linalg.lstsq(A, y, rcond=None)[0]; e = y - A @ b; cov = e @ e / (len(y) - A.shape[1]) * np.linalg.pinv(A.T @ A)
    return b[0], b[0] / np.sqrt(cov[0, 0])


def pooled(P):
    Y = np.concatenate([p[0] for p in P]); cols = [np.concatenate([p[1] for p in P])]; off = 0
    for y, x, sm, fe in P:
        z = (sm - sm.mean()) / (sm.std() + 1e-9)
        for f in [z, z ** 2] + [(fe == k).astype(float) for k in range(fe.max() + 1)]:
            c = np.zeros(len(Y)); c[off:off + len(y)] = f; cols.append(c)
        off += len(y)
    A = np.stack(cols, 1); b = np.linalg.lstsq(A, Y, rcond=None)[0]; e = Y - A @ b; cov = e @ e / (len(Y) - A.shape[1]) * np.linalg.pinv(A.T @ A)
    return b[0], b[0] / np.sqrt(cov[0, 0])


if __name__ == "__main__":
    P1, P2, P3 = [], [], []
    for h in HANDS:
        A, B = arm("base", h), arm("cap", h)
        if A is None or B is None:
            print(f"== {h}: missing"); continue
        top = np.load(f"{R}/res_z/select_{h}.npz")["top"]; zc = (A["cap"] - A["cap"].mean()) / (A["cap"].std() + 1e-9)
        b1, t1 = fit(A["q"], zc, A["sm"], A["fe"]); b2, t2 = fit(A["q"], top.astype(float), A["sm"], A["fe"])
        m2, s2, r2 = matched(A["q"][top], A["sm"][top], A["q"][~top], A["sm"][~top])
        y = np.r_[A["q"], B["q"]]; sm = np.r_[A["sm"], B["sm"]]; fe = np.r_[A["fe"], B["fe"] + A["fe"].max() + 1] * 0
        b3, t3 = fit(y, np.r_[np.zeros(len(A["q"])), np.ones(len(B["q"]))], sm, fe.astype(int)); m3, s3, r3 = matched(B["q"], B["sm"], A["q"], A["sm"])
        print(f"== {h}: n base {len(A['q'])} cap {len(B['q'])} | held {A['nheld']}/{A['N']} -> {B['nheld']}/{B['N']} | capacity median {np.median(A['cap']):.2f} -> {np.median(B['cap']):.2f} N m"
              f" | Q {A['q'].mean():.2f} -> {B['q'].mean():.2f}, S_min {A['sm'].mean():.1f} -> {B['sm'].mean():.1f} N")
        print(f"      H1 capacity per SD {b1:+.2f} (t {t1:+.1f}) | H2 top third vs rest: regression {b2:+.2f} (t {t2:+.1f}), matching {m2:+.2f} +- {s2:.2f} ({r2:.2f}x), "
              f"raw Q top {A['q'][top].mean():.2f} vs all {A['q'].mean():.2f} | H3 cap vs base: regression {b3:+.2f} (t {t3:+.1f}), matching {m3:+.2f} +- {s3:.2f} ({r3:.2f}x)")
        P1.append((A["q"], zc, A["sm"], A["fe"])); P2.append((A["q"], top.astype(float), A["sm"], A["fe"]))
        P3.append((y, np.r_[np.zeros(len(A["q"])), np.ones(len(B["q"]))], sm, np.zeros(len(y), int)))
    for lab, P in (("H1 capacity", P1), ("H2 top third", P2), ("H3 cap vs base", P3)):
        if len(P) > 1:
            b, t = pooled(P); print(f"== pooled over {len(P)} hands: {lab} {b:+.2f} (t {t:+.1f})")
