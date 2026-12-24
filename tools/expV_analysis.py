"""Experiment V (scripts/run_expV.sh): hand-agnostic structure filter at the generation stage (hfV) vs unfiltered (fc), five
hands, converged protocol C. Per hand and pooled (hand fixed effects + hand-specific quadratic in S_min):
  manipulation   span / leaf_rest / prox / nchain of the tested grasps (tools/handfree_features.py)
  raw            held-to-torque share, Q (0 if dropped before the torque) and S_min of the tested grasps
  equal S_min    regression Q ~ arm + S_min + S_min^2 (arm coefficient, t) AND 1-to-1 matching |dS| <= 1 N
  yield          static-screen held grasps (MANO: all) per initialisation, and Q >= 1 grasps per initialisation
usage (dga env, repo root): python tools/expV_analysis.py
"""
import os, re, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage
from v2_compare import matched
from handfree_features import features, NAMES
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]; I = {n: i for i, n in enumerate(NAMES)}; LOG = f"{os.path.dirname(R)}/logs/run_expV.out"
HANDS = ["shadow", "allegro", "leap", "dex3", "mano"]


def arm(a, h):
    S = f"{R}/res_v/{a}_{h}_C"
    if not (os.path.exists(f"{S}_unisq_torque_neg.npz") and os.path.exists(f"{S}_force_nz.npz")):
        return None
    r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"])
    sm = np.min(np.stack([load([f"{S}_force_{d}.npz"])[0] for d in DIRS]), 0)
    txt = open(LOG).read(); ninit = sum(int(x) for x in re.findall(rf"v_{a}_{h}_\S+: init (\d+)", txt))
    m = re.search(rf"{a}_{h}: generated (\d+), held (\d+), tested (\d+)", txt); gen, held, tested = (int(x) for x in m.groups())
    c = f"{R}/res_v/hf3_{a}_{h}.npz"
    if not os.path.exists(c):
        np.savez(c, F=features(f"{R}/grasps/v/{a}_{h}_test.npz"))
    return dict(q=np.where(r["held"], r["both"], 0.0), held=r["held"], sm=sm, F=np.load(c)["F"], ninit=ninit, gen=gen, nheld=held, ntest=tested)


def ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; cov = e @ e / (len(y) - X.shape[1]) * np.linalg.pinv(X.T @ X)
    return b, np.sqrt(np.diag(cov))


if __name__ == "__main__":
    pool = []
    for h in HANDS:
        A, B = arm("fc", h), arm("hfV", h)
        if A is None or B is None:
            print(f"== {h}: missing"); continue
        print(f"== {h}")
        for lab, x in (("fc ", A), ("hfV", B)):
            F = x["F"]; good = x["nheld"] * np.mean(x["q"] >= 1) / x["ninit"] * 1000
            print(f"   {lab} span {np.nanmean(F[:, I['span']]):.2f} leaf_rest {np.nanmean(F[:, I['leaf_rest']]):.2f} prox {np.nanmean(F[:, I['prox']]):.3f} nchain {np.nanmean(F[:, I['nchain']]):.2f}"
                  f" | init {x['ninit']} generated {x['gen']} held {x['nheld']} tested {x['ntest']} | held-to-torque {x['held'].mean():.0%} Q {x['q'].mean():.2f} S_min {x['sm'].mean():.1f}"
                  f" | Q>=1 per 1000 init {good:.1f}")
        m, se, ratio = matched(B["q"], B["sm"], A["q"], A["sm"])
        y = np.r_[A["q"], B["q"]]; s = np.r_[A["sm"], B["sm"]]; z = (s - s.mean()) / s.std(); a_ = np.r_[np.zeros(len(A["q"])), np.ones(len(B["q"]))]
        b, e = ols(y, np.c_[a_, np.ones_like(z), z, z ** 2])
        print(f"   hfV vs fc: raw Q {B['q'].mean() - A['q'].mean():+.2f} ({B['q'].mean() / max(A['q'].mean(), 1e-9):.2f}x), S_min {B['sm'].mean() - A['sm'].mean():+.1f} N"
              f" | equal S_min: regression {b[0]:+.2f} (t {b[0] / e[0]:+.1f}), matching {m:+.2f} +- {se:.2f} ({ratio:.2f}x)")
        pool.append((y, z, a_, len(pool)))
    if len(pool) > 1:
        Y = np.concatenate([p[0] for p in pool]); arm_ = np.concatenate([p[2] for p in pool]); cols = [arm_]
        for y, z, a_, k in pool:
            for f in (np.ones_like(z), z, z ** 2):
                c = np.zeros(len(Y)); off = sum(len(p[0]) for p in pool[:k]); c[off:off + len(y)] = f; cols.append(c)
        b, e = ols(Y, np.stack(cols, 1))
        print(f"== pooled over {len(pool)} hands (hand-specific quadratic in S_min): hfV vs fc at equal S_min {b[0]:+.2f} (t {b[0] / e[0]:+.1f})")
