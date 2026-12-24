"""Experiment Y (scripts/run_expY.sh): torque-capacity objective in the refinement (cap) vs the standard refinement (base) of
the same generated grasps (seed 601), five hands, protocol C.
  manipulation  capacity of the tested grasps (tools/torque_capacity_hf.py)
  primary       cap vs base at equal S_min: regression Q ~ arm + S_min + S_min^2 (t) AND 1-to-1 matching |dS| <= 1 N;
                pooled over hands with hand-specific intercept / quadratic
  secondary     raw Q, S_min, held share, paired Q on source grasps tested in both arms (0 = dropped before the torque)
usage (dga env, repo root): python tools/expY_analysis.py
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage
from v2_compare import matched
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]; HANDS = ["shadow", "allegro", "leap", "dex3", "mano"]


def arm(a, h):
    S = f"{R}/res_y/{a}_{h}_C"
    if not (os.path.exists(f"{S}_unisq_torque_neg.npz") and os.path.exists(f"{S}_force_nz.npz")):
        return None
    r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"])
    sm = np.min(np.stack([load([f"{S}_force_{d}.npz"])[0] for d in DIRS]), 0)
    g = np.load(f"{R}/grasps/y/{a}_{h}_test.npz"); hs = np.load(f"{R}/grasps/y/{a}_{h}_held.npz")
    src = hs["held_src_idx"][g["test_idx"]] if "held_src_idx" in hs else g["test_idx"]
    N = len(np.load(f"{R}/grasps/y/{a}_{h}_offref.npz")["qpos"])
    return dict(q=np.where(r["held"], r["both"], 0.0), held=r["held"], sm=sm, cap=np.load(f"{R}/res_y/capHF_{a}_{h}.npz")["cap"], src=src, N=N, nheld=len(hs["qpos"]))


def ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; cov = e @ e / (len(y) - X.shape[1]) * np.linalg.pinv(X.T @ X)
    return b, np.sqrt(np.diag(cov))


if __name__ == "__main__":
    pool = []
    for h in HANDS:
        A, B = arm("base", h), arm("cap", h)
        if A is None or B is None:
            print(f"== {h}: missing"); continue
        m, se, ratio = matched(B["q"], B["sm"], A["q"], A["sm"])
        y = np.r_[A["q"], B["q"]]; s = np.r_[A["sm"], B["sm"]]; z = (s - s.mean()) / s.std(); a_ = np.r_[np.zeros(len(A["q"])), np.ones(len(B["q"]))]
        b, e = ols(y, np.c_[a_, np.ones_like(z), z, z ** 2]); pool.append((y, z, a_))
        both = np.intersect1d(A["src"], B["src"]); ia = np.searchsorted(A["src"], both, sorter=np.argsort(A["src"])); ib = np.searchsorted(B["src"], both, sorter=np.argsort(B["src"]))
        ia = np.argsort(A["src"])[ia]; ib = np.argsort(B["src"])[ib]; d = B["q"][ib] - A["q"][ia]
        print(f"== {h}: capacity median {np.median(A['cap']):.2f} -> {np.median(B['cap']):.2f} N m (mean {A['cap'].mean():.2f} -> {B['cap'].mean():.2f}) | "
              f"held {A['nheld']}/{A['N']} -> {B['nheld']}/{B['N']} | Q {A['q'].mean():.2f} -> {B['q'].mean():.2f} ({B['q'].mean() / max(A['q'].mean(), 1e-9):.2f}x), "
              f"S_min {A['sm'].mean():.1f} -> {B['sm'].mean():.1f} N | paired on {len(both)} common grasps {d.mean():+.3f} (t {d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12):+.1f})")
        print(f"      PRIMARY cap vs base at equal S_min: regression {b[0]:+.2f} (t {b[0] / e[0]:+.1f}), matching {m:+.2f} +- {se:.2f} ({ratio:.2f}x)")
    if len(pool) > 1:
        Y = np.concatenate([p[0] for p in pool]); cols = [np.concatenate([p[2] for p in pool])]; off = 0
        for y, z, a_ in pool:
            for f in (np.ones_like(z), z, z ** 2):
                c = np.zeros(len(Y)); c[off:off + len(y)] = f; cols.append(c)
            off += len(y)
        b, e = ols(Y, np.stack(cols, 1)); print(f"== pooled over {len(pool)} hands: cap vs base at equal S_min {b[0]:+.2f} (t {b[0] / e[0]:+.1f})")
