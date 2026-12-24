"""Experiment X (scripts/run_expX.sh): prospective test of the mechanical torque capacity on new data (seed 501).
  H1  Q ~ z(capacity) + S_min + S_min^2 + template FE: capacity t (per hand; pooled with hand FE x quadratic in S_min)
  H2  top third by capacity (blind selection, res_x/select_<hand>.npz) vs the other two thirds at equal S_min:
      regression (indicator + S_min + S_min^2 + template FE, t) AND 1-to-1 matching |dS| <= 1 N
  H3  raw Q: top third vs all tested
usage (dga env, repo root): python tools/expX_analysis.py
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage
from v2_compare import matched
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]; HANDS = ["shadow", "allegro", "leap", "dex3", "mano"]


def data(h):
    S = f"{R}/res_x/gen_{h}_C"
    if not (os.path.exists(f"{S}_unisq_torque_neg.npz") and os.path.exists(f"{S}_force_nz.npz")):
        return None
    r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"]); q = np.where(r["held"], r["both"], 0.0)
    sm = np.min(np.stack([load([f"{S}_force_{d}.npz"])[0] for d in DIRS]), 0); sel = np.load(f"{R}/res_x/select_{h}.npz")
    tm = [str(t) for t in np.load(f"{R}/grasps/x/gen_{h}_test.npz", allow_pickle=True)["tmpl"]]; T = sorted(set(tm))
    return dict(q=q, sm=sm, cap=sel["cap"], top=sel["top"], fe=np.array([T.index(t) for t in tm]))


def fit(y, x, sm, fe):
    z = (sm - sm.mean()) / (sm.std() + 1e-9); A = np.c_[x, z, z ** 2, np.eye(fe.max() + 1)[fe]]
    b = np.linalg.lstsq(A, y, rcond=None)[0]; e = y - A @ b; cov = e @ e / (len(y) - A.shape[1]) * np.linalg.pinv(A.T @ A)
    return b[0], b[0] / np.sqrt(cov[0, 0])


if __name__ == "__main__":
    P1, P2 = [], []
    for h in HANDS:
        d = data(h)
        if d is None:
            print(f"== {h}: missing"); continue
        q, sm, cap, top, fe = d["q"], d["sm"], d["cap"], d["top"], d["fe"]; zc = (cap - cap.mean()) / (cap.std() + 1e-9)
        b1, t1 = fit(q, zc, sm, fe); b2, t2 = fit(q, top.astype(float), sm, fe); m, se, ratio = matched(q[top], sm[top], q[~top], sm[~top])
        print(f"== {h}: n {len(q)} | H1 capacity per SD {b1:+.2f} N m (t {t1:+.1f}) | H2 top third vs rest at equal S_min: regression {b2:+.2f} (t {t2:+.1f}), "
              f"matching {m:+.2f} +- {se:.2f} ({ratio:.2f}x) | H3 raw Q top {q[top].mean():.2f} vs all {q.mean():.2f} ({q[top].mean() / max(q.mean(), 1e-9):.2f}x); "
              f"S_min top {sm[top].mean():.1f} vs all {sm.mean():.1f} N")
        P1.append((q, zc, sm, fe)); P2.append((q, top.astype(float), sm, fe))
    for lab, P in (("H1 capacity", P1), ("H2 top third", P2)):
        if len(P) > 1:
            Y = np.concatenate([p[0] for p in P]); X = np.concatenate([p[1] for p in P]); cols = [X]; off = 0; nfe = 0
            for y, x, sm, fe in P:
                z = (sm - sm.mean()) / (sm.std() + 1e-9)
                for f in (z, z ** 2):
                    c = np.zeros(len(Y)); c[off:off + len(y)] = f; cols.append(c)
                for k in range(fe.max() + 1):
                    c = np.zeros(len(Y)); c[off:off + len(y)] = (fe == k); cols.append(c)
                off += len(y)
            A = np.stack(cols, 1); b = np.linalg.lstsq(A, Y, rcond=None)[0]; e = Y - A @ b; cov = e @ e / (len(Y) - A.shape[1]) * np.linalg.pinv(A.T @ A)
            print(f"== pooled over {len(P)} hands: {lab} {b[0]:+.2f} (t {b[0] / np.sqrt(cov[0, 0]):+.1f})")
