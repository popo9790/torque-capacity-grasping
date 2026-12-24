"""Direction 1: does the mechanical torque capacity (tools/torque_capacity_hf.py, res_*/capHF_<arm>.npz) predict the
simulated torque resistance Q at the converged protocol, at equal static stability, on every hand?
Per data set: Spearman(capacity, Q); t of capacity in Q ~ z(x) + S_min + S_min^2 + arm x template fixed effects (the same
model as the descriptor analyses), next to the span / prox descriptors; and capacity with span and prox in the model too.
usage (dga env, repo root): python tools/capacity_analysis.py
"""
import os, sys
import numpy as np
from scipy.stats import spearmanr
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage
from handfree_features import NAMES
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]; I = {n: i for i, n in enumerate(NAMES)}
H5 = ["shadow", "allegro", "leap", "dex3", "mano"]; SH = [f"{g}_s{s}" for g in ("fc", "tqb", "fcst", "tqbst") for s in (81, 82)]
SETS = {}
for h in H5:
    SETS[f"W {h}"] = [("w", f"{a}_{h}", f"grasps/w/{a}_{h}_test.npz", f"res_w/hf3_{a}_{h}.npz") for a in ("base", "jreg", "jall")]
    SETS[f"V {h}"] = [("v", f"{a}_{h}", f"grasps/v/{a}_{h}_test.npz", f"res_v/hf3_{a}_{h}.npz") for a in ("fc", "hfV")]
SETS["T Shadow D"] = [("dtq", a, f"grasps/dtq/{a}_held.npz", f"res_dtq/hf3_{a}.npz") for a in SH]
SETS["T Shadow E"] = [("dtqo", a, f"grasps/dtqo/{a}_held.npz", f"res_dtqo/hf3_{a}.npz") for a in SH]
SETS["T Allegro K"] = [("al", a, f"grasps/al/{a}_held.npz", f"res_al/hf3_{a}.npz") for a in ("base_s141", "base_s142")]
SETS["T LEAP L"] = [("lp", a, f"grasps/lp/{a}_held.npz", f"res_lp/hf3_{a}.npz") for a in ("base_s151", "base_s152")]
SETS["T Dex3-1 Q"] = [("d3", a, f"grasps/d3/{a}_held.npz", f"res_d3/hf3_{a}.npz") for a in ("base_s191", "base_s192")]
SETS["S MANO"] = [("mn", a, f"grasps/mn/{a}_offref.npz", f"res_mn/hf3_{a}.npz") for a in ("base_s201", "base_s202")]


def load_set(parts):
    out = {k: [] for k in ("q", "sm", "cap", "F", "fe")}
    for k, (D, a, gf, hf) in enumerate(parts):
        S = f"{R}/res_{D}/{a}_C"; cf = f"{R}/res_{D}/capHF_{a}.npz"
        if not (os.path.exists(f"{S}_unisq_torque_neg.npz") and os.path.exists(f"{S}_force_nz.npz") and os.path.exists(cf)):
            return None
        r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"]); out["q"].append(np.where(r["held"], r["both"], 0.0))
        out["sm"].append(np.min(np.stack([load([f"{S}_force_{d}.npz"])[0] for d in DIRS]), 0)); out["cap"].append(np.load(cf)["cap"])
        out["F"].append(np.load(f"{R}/{hf}")["F"] if os.path.exists(f"{R}/{hf}") else np.full((len(out["q"][-1]), len(NAMES)), np.nan))
        out["fe"].append([f"{k}:{t}" for t in np.load(f"{R}/{gf}", allow_pickle=True)["tmpl"]])
    o = {k: (np.concatenate(v) if k != "fe" else sum(v, [])) for k, v in out.items()}
    T = sorted(set(o["fe"])); o["fe"] = np.array([T.index(t) for t in o["fe"]]); return o


def tvals(y, X, sm, fe):
    """t of the columns of X (z-scored) in y ~ X + S_min + S_min^2 + FE"""
    ok = np.isfinite(X).all(1); y, X, sm, fe = y[ok], X[ok], sm[ok], fe[ok]; z = (sm - sm.mean()) / (sm.std() + 1e-9)
    A = np.c_[(X - X.mean(0)) / (X.std(0) + 1e-9), z, z ** 2, np.eye(fe.max() + 1)[fe]]
    b = np.linalg.lstsq(A, y, rcond=None)[0]; e = y - A @ b; cov = e @ e / (len(y) - A.shape[1]) * np.linalg.pinv(A.T @ A)
    return b[:X.shape[1]] / np.sqrt(np.diag(cov)[:X.shape[1]])


if __name__ == "__main__":
    print(f"{'data set':14s} {'n':>5s} | rho(cap,Q) rho(cap,S) | alone: cap  span  prox | joint: cap  span  prox")
    for name, parts in SETS.items():
        o = load_set(parts)
        if o is None:
            print(f"{name:14s} missing"); continue
        q, sm, cap, F, fe = o["q"], o["sm"], o["cap"], o["F"], o["fe"]
        sp, px = F[:, I["span"]], F[:, I["prox"]]
        a = [tvals(q, x[:, None], sm, fe)[0] for x in (cap, sp, px)]
        j = tvals(q, np.c_[cap, sp, px], sm, fe)
        print(f"{name:14s} {len(q):5d} | {spearmanr(cap, q)[0]:+.2f}       {spearmanr(cap, sm)[0]:+.2f}      | {a[0]:+5.1f} {a[1]:+5.1f} {a[2]:+5.1f} | {j[0]:+5.1f} {j[1]:+5.1f} {j[2]:+5.1f}")
