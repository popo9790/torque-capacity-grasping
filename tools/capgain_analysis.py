"""Is the small Q gain of the capacity objective (Exp Y grip / Exp Z drill) what the capacity gain predicts? Per hand:
slope of Q on capacity at equal S_min in the base arm (Q ~ cap + S_min + S_min^2 + template FE), times the base -> cap change of
the MEAN capacity, vs the observed cap-vs-base effect at equal S_min (H3 regression). Also the shift in base-arm SD units and,
for comparison, the capacity gap of the blind top third (Exp X / Z selection).
usage (dga env, repo root): python tools/capgain_analysis.py
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from capdiag_analysis import qs, h3
HANDS = ["shadow", "allegro", "leap", "dex3", "mano"]


def slope(y, x, sm, fe):
    z = (sm - sm.mean()) / (sm.std() + 1e-9); A = np.c_[x, z, z ** 2, np.eye(fe.max() + 1)[fe]]
    b = np.linalg.lstsq(A, y, rcond=None)[0]; e = y - A @ b; cov = e @ e / (len(y) - A.shape[1]) * np.linalg.pinv(A.T @ A)
    return b[0], np.sqrt(cov[0, 0])


if __name__ == "__main__":
    for lab, D in (("grip  (Exp Y)", "y"), ("drill (Exp Z)", "z")):
        for h in HANDS:
            q, sm, fe = qs(D, f"base_{h}", f"{R}/grasps/{D}/base_{h}_test.npz")
            cb = np.load(f"{R}/res_{D}/capHF_base_{h}.npz")["cap"]; cc = np.load(f"{R}/res_{D}/capHF_cap_{h}.npz")["cap"]
            b, se = slope(q, cb, sm, fe); d = cc.mean() - cb.mean(); top = np.sort(cb)[-len(cb) // 3:].mean() - cb.mean()
            print(f"   {lab} {h:8s} capacity mean {cb.mean():.2f} -> {cc.mean():.2f} ({d / cb.std():+.2f} SD; median {np.median(cb):.2f} -> {np.median(cc):.2f}) | "
                  f"top third +{top / cb.std():.2f} SD | slope {b:+.2f} +- {se:.2f} per N m -> predicted {b * d:+.2f}, observed H3 {h3(D, h):+.2f}")
