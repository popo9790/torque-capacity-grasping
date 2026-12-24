"""Squeeze poses from the capacity LP vs the uniform squeeze (scripts/run_squeeze.sh; exploratory, 2026-12-18).
Per hand (Shadow, Allegro), arm (base = standard refinement, rec = Exp AA objective) and squeeze (uni = uniform +0.05 rad,
the Exp Z / AA results in res_z; bal / pos / neg = LP squeeze poses in res_sq):
  Q (min of +-x, 0 if dropped) and per direction, share held
  capacity -> Q: slope / t at equal S_min within the arm
  rec vs base at equal S_min: regression (t) and matching (fixed, error 19); capacity-matched rec vs base Q
S_min from the Exp Z / AA pushes (robot hands push without squeeze, unchanged).
usage (dga env, repo root): python tools/squeeze_analysis.py
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage
from v2_compare import matched
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]


def ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; cov = e @ e / (len(y) - X.shape[1]) * np.linalg.pinv(X.T @ X)
    return b, np.sqrt(np.diag(cov))


def arm(v, a, h):
    S = f"{R}/res_z/{a}_{h}_C" if v == "uni" else f"{R}/res_sq/{v}_{a}_{h}_C"
    if not os.path.exists(f"{S}_unisq_torque_neg.npz"):
        return None
    r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"])
    qp, qn = load([f"{S}_unisq_torque_pos.npz"])[0], load([f"{S}_unisq_torque_neg.npz"])[0]
    sm = np.min(np.stack([load([f"{R}/res_z/{a}_{h}_C_force_{d}.npz"])[0] for d in DIRS]), 0)
    fc = f"{R}/res_sq/cap_{a}_{h}.npz"
    cap = np.load(fc if os.path.exists(fc) else (f"{R}/res_z/capD_rec_{h}.npz" if a == "rec" else f"{R}/res_z/capAA_base_{h}.npz"))["cap"]
    return dict(q=np.where(r["held"], r["both"], 0.0), held=r["held"], qp=qp, qn=qn, sm=sm, cap=cap)


def cap_slope(X):
    z = (X["sm"] - X["sm"].mean()) / (X["sm"].std() + 1e-9); b, e = ols(X["q"], np.c_[X["cap"], np.ones_like(z), z, z ** 2]); return b[0], b[0] / e[0]


def versus(A, B):
    y = np.r_[A["q"], B["q"]]; s = np.r_[A["sm"], B["sm"]]; z = (s - s.mean()) / s.std(); a_ = np.r_[np.zeros(len(A["q"])), np.ones(len(B["q"]))]
    b, e = ols(y, np.c_[a_, np.ones_like(z), z, z ** 2]); m, se, ratio = matched(B["q"], B["sm"], A["q"], A["sm"])
    return b[0], b[0] / e[0], m, se, ratio


def cap_matched(A, B):
    used = np.zeros(len(A["cap"]), bool); pr = []
    for i in np.argsort(-B["cap"]):
        if B["cap"][i] <= 0.05:
            continue
        d = np.abs(A["cap"] - B["cap"][i]) / B["cap"][i]; d[used] = np.inf; j = int(np.argmin(d))
        if d[j] <= 0.1:
            used[j] = True; pr.append((i, j))
    i, j = np.array(pr).T; dq = B["q"][i] - A["q"][j]
    return B["q"][i].mean(), A["q"][j].mean(), dq.mean() / (dq.std(ddof=1) / np.sqrt(len(dq))), len(pr)


if __name__ == "__main__":
    for h in ("shadow", "allegro"):
        print(f"== {h}")
        for v in ("uni", "bal", "pos", "neg"):
            A, B = arm(v, "base", h), arm(v, "rec", h)
            if A is None or B is None:
                print(f"   {v}: missing"); continue
            b4, t4, m4, s4, r4 = versus(A, B); qr, qb, tc, npair = cap_matched(A, B)
            sa, ta = cap_slope(A); sb, tb = cap_slope(B)
            print(f"   {v:3s} Q base {A['q'].mean():.2f} (+{A['qp'].mean():.2f} / -{A['qn'].mean():.2f}, held {A['held'].mean():.0%}) -> rec {B['q'].mean():.2f} "
                  f"(+{B['qp'].mean():.2f} / -{B['qn'].mean():.2f}, held {B['held'].mean():.0%}) | rec vs base at equal S_min: regression {b4:+.2f} (t {t4:+.1f}), "
                  f"matching {r4:.2f}x | same capacity ({npair} pairs): rec {qr:.2f} vs base {qb:.2f} (t {tc:+.1f}) | capacity->Q slope base {sa:+.2f} (t {ta:+.1f}), rec {sb:+.2f} (t {tb:+.1f})")
