"""Approach 2 of the grip-stability fix (2026-12-18, exploratory): control for "how tight" by the PRELOAD grip force =
total hand-drill contact force at the onset of the motor torque in the torque test itself (same squeeze as Q), from the
force-logged runs (res_capforce/f_<arm>_<hand>_<pos|neg>.npz, 1 copy, mean of both directions). Compares the optimised
arm with base at equal preload force (regression Q ~ arm + F0 + F0^2; matching within 1 N) next to the S_min-controlled
result. Q from the protocol-C runs (res_z).
usage (dga env, repo root): python tools/gripforce_analysis.py
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage
from v2_compare import matched
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]


def preload(f):
    z = np.load(f); F = z["contact_force"].astype(np.float32).sum(2); tau = z["force_tau"]; out = np.full(len(F), np.nan)
    for i in range(len(F)):
        if (tau[i] > 1e-3).any():
            out[i] = F[i, int(np.argmax(tau[i] > 1e-3))]
    return out


def arm(a, h):
    S = f"{R}/res_z/{a}_{h}_C"; r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"])
    sm = np.min(np.stack([load([f"{S}_force_{d}.npz"])[0] for d in DIRS]), 0)
    f0 = np.nanmean(np.stack([preload(f"{R}/res_capforce/f_{a}_{h}_{t}.npz") for t in ("pos", "neg")]), 0)
    return dict(q=np.where(r["held"], r["both"], 0.0), sm=sm, f0=f0)


def ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; cov = e @ e / (len(y) - X.shape[1]) * np.linalg.pinv(X.T @ X)
    return b, np.sqrt(np.diag(cov))


def versus(A, B, key):
    ma, mb = np.isfinite(A[key]), np.isfinite(B[key])
    y = np.r_[A["q"][ma], B["q"][mb]]; s = np.r_[A[key][ma], B[key][mb]]; z = (s - s.mean()) / s.std(); a_ = np.r_[np.zeros(ma.sum()), np.ones(mb.sum())]
    b, e = ols(y, np.c_[a_, np.ones_like(z), z, z ** 2]); m, se, ratio = matched(B["q"][mb], B[key][mb], A["q"][ma], A[key][ma])
    return b[0], b[0] / e[0], ratio


if __name__ == "__main__":
    for h, a2 in (("shadow", "cap"), ("mano", "cap"), ("allegro", "rec")):
        A, B = arm("base", h), arm(a2, h)
        rs = versus(A, B, "sm"); rf = versus(A, B, "f0")
        print(f"== {h} {a2} vs base | preload grip force median {np.nanmedian(A['f0']):.1f} -> {np.nanmedian(B['f0']):.1f} N | corr(Q, preload) base {np.corrcoef(A['q'][np.isfinite(A['f0'])], A['f0'][np.isfinite(A['f0'])])[0,1]:+.2f}"
              f" | corr(S_min, preload) {np.corrcoef(A['sm'][np.isfinite(A['f0'])], A['f0'][np.isfinite(A['f0'])])[0,1]:+.2f}")
        print(f"   at equal S_min:   regression {rs[0]:+.2f} (t {rs[1]:+.1f}), matching {rs[2]:.2f}x")
        print(f"   at equal preload: regression {rf[0]:+.2f} (t {rf[1]:+.1f}), matching {rf[2]:.2f}x")
