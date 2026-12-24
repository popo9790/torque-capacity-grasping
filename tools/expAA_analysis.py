"""Experiment AA (scripts/run_expAA.sh, pre-registered): the stronger capacity objective (rec) vs the standard refinement
(base) and the Exp Z capacity objective (cap) on the same raw drill grasps.
  M   mean capacity of the tested grasps (rec: res_z/capD_rec_<hand>.npz; base / cap: res_z/capAA_<arm>_<hand>.npz, error 18): rec - base in base-arm SD units (>= +0.5)
  H4  rec vs base at equal S_min: regression Q ~ arm + S_min + S_min^2 (t > 2) AND 1-to-1 matching |dS| <= 1 N positive
  H5  rec vs cap, same test
  consistency: H4 vs (Exp Z base-arm slope of Q on capacity at equal S_min) x (capacity shift)
  pooled over hands with hand-specific intercept + quadratic in S_min
usage (dga env, repo root): python tools/expAA_analysis.py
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
                cap=np.load(f"{R}/res_z/" + (f"capD_rec_{h}.npz" if a == "rec" else f"capAA_{a}_{h}.npz"))["cap"], fe=np.array([T.index(t) for t in tm]), nheld=len(hs["qpos"]), N=N)


def ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; cov = e @ e / (len(y) - X.shape[1]) * np.linalg.pinv(X.T @ X)
    return b, np.sqrt(np.diag(cov))


def versus(A, B):
    """B vs A at equal S_min: regression coefficient, t, and (y, z, arm) for pooling; matching"""
    y = np.r_[A["q"], B["q"]]; s = np.r_[A["sm"], B["sm"]]; z = (s - s.mean()) / s.std(); a_ = np.r_[np.zeros(len(A["q"])), np.ones(len(B["q"]))]
    b, e = ols(y, np.c_[a_, np.ones_like(z), z, z ** 2]); m, se, ratio = matched(B["q"], B["sm"], A["q"], A["sm"])
    return b[0], b[0] / e[0], (y, z, a_), (m, se, ratio)


def pooled(P):
    Y = np.concatenate([p[0] for p in P]); cols = [np.concatenate([p[2] for p in P])]; off = 0
    for y, z, a_ in P:
        for f in (np.ones_like(z), z, z ** 2):
            c = np.zeros(len(Y)); c[off:off + len(y)] = f; cols.append(c)
        off += len(y)
    b, e = ols(Y, np.stack(cols, 1)); return b[0], b[0] / e[0]


def slope(A):
    z = (A["sm"] - A["sm"].mean()) / (A["sm"].std() + 1e-9); X = np.c_[A["cap"], z, z ** 2, np.eye(A["fe"].max() + 1)[A["fe"]]]
    return ols(A["q"], X)[0][0]


if __name__ == "__main__":
    P4, P5 = [], []
    for h in HANDS:
        A, C, B = arm("base", h), arm("cap", h), arm("rec", h)
        if A is None or B is None:
            print(f"== {h}: missing"); continue
        dsd = (B["cap"].mean() - A["cap"].mean()) / A["cap"].std()
        b4, t4, p4, (m4, s4, r4) = versus(A, B); P4.append(p4)
        print(f"== {h}: n base {len(A['q'])} rec {len(B['q'])} | held {A['nheld']}/{A['N']} -> {B['nheld']}/{B['N']} | capacity mean {A['cap'].mean():.2f} -> {B['cap'].mean():.2f} "
              f"(M {dsd:+.2f} SD {'ok' if dsd >= 0.5 else 'NOT MET'}) | Q {A['q'].mean():.2f} -> {B['q'].mean():.2f}, S_min {A['sm'].mean():.1f} -> {B['sm'].mean():.1f} N")
        print(f"      H4 rec vs base: regression {b4:+.2f} (t {t4:+.1f}), matching {m4:+.2f} +- {s4:.2f} ({r4:.2f}x) -> {'YES' if t4 > 2 and m4 > 0 else 'no'} | "
              f"predicted from slope x shift {slope(A) * (B['cap'].mean() - A['cap'].mean()):+.2f}")
        if C is not None:
            b5, t5, p5, (m5, s5, r5) = versus(C, B); P5.append(p5)
            print(f"      H5 rec vs cap:  regression {b5:+.2f} (t {t5:+.1f}), matching {m5:+.2f} +- {s5:.2f} ({r5:.2f}x) -> {'YES' if t5 > 2 and m5 > 0 else 'no'}")
    for lab, P in (("H4 rec vs base", P4), ("H5 rec vs cap", P5)):
        if len(P) > 1:
            b, t = pooled(P); print(f"== pooled over {len(P)} hands: {lab} at equal S_min {b:+.2f} (t {t:+.1f})")
