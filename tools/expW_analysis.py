"""Experiment W (scripts/run_expW.sh): structure terms inside Dexonomy's optimisation with free finger joints (jall) vs
original Dexonomy (base) and the joint-only control (jreg), five hands, converged protocol C. Per hand and pooled (hand fixed effects + hand-specific quadratic in S_min):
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
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]; I = {n: i for i, n in enumerate(NAMES)}; LOG = f"{os.path.dirname(R)}/logs/run_expW.out"; LOGD = f"{os.path.dirname(R)}/logs"
HANDS = ["shadow", "allegro", "leap", "dex3", "mano"]


def arm(a, h):
    S = f"{R}/res_w/{a}_{h}_C"
    if not (os.path.exists(f"{S}_unisq_torque_neg.npz") and os.path.exists(f"{S}_force_nz.npz")):
        return None
    r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"])
    sm = np.min(np.stack([load([f"{S}_force_{d}.npz"])[0] for d in DIRS]), 0)
    txt = open(LOG).read(); ninit = sum(int(x) for x in re.findall(rf"w_{a}_{h}_\S+: init (\d+)", txt))
    m = re.search(rf"{a}_{h}: generated (\d+), held (\d+), tested (\d+)", txt); gen, held, tested = (int(x) for x in m.groups())
    c = f"{R}/res_w/hf3_{a}_{h}.npz"
    if not os.path.exists(c):
        np.savez(c, F=features(f"{R}/grasps/w/{a}_{h}_test.npz"))
    import glob
    M = np.array([[float(x) for x in t] for f in glob.glob(f"{LOGD}/expW_w_{a}_{h}_*_grasp.log")
                  for t in re.findall(r"HFMETRIC span ([0-9.]+) leaf ([0-9.]+) nchain \d+ couple ([0-9.]+)", open(f).read())])
    return dict(q=np.where(r["held"], r["both"], 0.0), held=r["held"], sm=sm, F=np.load(c)["F"], ninit=ninit, gen=gen, nheld=held, ntest=tested, dexo=M)


def ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; cov = e @ e / (len(y) - X.shape[1]) * np.linalg.pinv(X.T @ X)
    return b, np.sqrt(np.diag(cov))


def compare(A, B):
    m, se, ratio = matched(B["q"], B["sm"], A["q"], A["sm"])
    y = np.r_[A["q"], B["q"]]; s = np.r_[A["sm"], B["sm"]]; z = (s - s.mean()) / s.std(); a_ = np.r_[np.zeros(len(A["q"])), np.ones(len(B["q"]))]
    b, e = ols(y, np.c_[a_, np.ones_like(z), z, z ** 2])
    return b[0], b[0] / e[0], m, se, ratio, (y, z, a_)


if __name__ == "__main__":
    pools = {("base", "jall"): [], ("jreg", "jall"): [], ("base", "jreg"): []}
    for h in HANDS:
        X = {a: arm(a, h) for a in ("base", "jreg", "jall")}
        if any(v is None for v in X.values()):
            print(f"== {h}: missing"); continue
        print(f"== {h}")
        for a, x in X.items():
            F, Dm = x["F"], x["dexo"]; good = x["nheld"] * np.mean(x["q"] >= 1) / max(x["ninit"], 1) * 1000
            print(f"   {a:4s} Dexonomy contacts: span {np.median(Dm[:, 0]) if len(Dm) else float('nan'):.4f} couple {np.median(Dm[:, 2]) if len(Dm) else float('nan'):.4f} leaf {np.median(Dm[:, 1]) if len(Dm) else float('nan'):.2f}"
                  f" | refined: span {np.nanmean(F[:, I['span']]):.2f} leaf_rest {np.nanmean(F[:, I['leaf_rest']]):.2f} prox {np.nanmean(F[:, I['prox']]):.3f}"
                  f" | init {x['ninit']} gen {x['gen']} held {x['nheld']} tested {x['ntest']} | Q {x['q'].mean():.2f} S_min {x['sm'].mean():.1f} | Q>=1 /1000 init {good:.1f}")
        for (a, b) in pools:
            rb, rt, m, se, ratio, pk = compare(X[a], X[b]); pools[(a, b)].append(pk)
            print(f"   {b} vs {a}: raw Q {X[b]['q'].mean() - X[a]['q'].mean():+.2f} ({X[b]['q'].mean() / max(X[a]['q'].mean(), 1e-9):.2f}x), S_min {X[b]['sm'].mean() - X[a]['sm'].mean():+.1f} N"
                  f" | equal S_min: regression {rb:+.2f} (t {rt:+.1f}), matching {m:+.2f} +- {se:.2f} ({ratio:.2f}x)")
    for (a, b), pool in pools.items():
        if len(pool) > 1:
            Y = np.concatenate([p[0] for p in pool]); arm_ = np.concatenate([p[2] for p in pool]); cols = [arm_]; off = 0
            for y, z, a_ in pool:
                for f in (np.ones_like(z), z, z ** 2):
                    c = np.zeros(len(Y)); c[off:off + len(y)] = f; cols.append(c)
                off += len(y)
            bb, ee = ols(Y, np.stack(cols, 1))
            print(f"== pooled over {len(pool)} hands: {b} vs {a} at equal S_min {bb[0]:+.2f} (t {bb[0] / ee[0]:+.1f})")
