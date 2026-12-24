"""Equal-grip-stability comparisons with the NEW grip stability (scripts/run_pushsq.sh / run_pushsq2.sh; exploratory,
2026-12-18): pushes under the torque test's squeeze (all hands --delta 0.05 --k_scale 0.05) with a 100 N ceiling,
res_z/<arm>_<hand>_SQ_force_<dir>.npz; S_min = min over the six directions. Next to the old S_min (robot hands no squeeze,
40 N ceiling). Per hand: distribution (share 0, share at the ceiling, quartiles), Q at equal S_min for rec (Exp AA) and cap
(Exp Z) vs base: regression Q ~ arm + S_min + S_min^2 (t) and matching (fixed, error 19); pooled over hands.
usage (dga env, repo root): python tools/pushsq_analysis.py [hands...]   (default shadow leap dex3 mano)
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


def arm(a, h, tag):
    S = f"{R}/res_z/{a}_{h}"; fs = [f"{S}_{tag}_force_{d}.npz" for d in DIRS]
    if not all(os.path.exists(f) for f in fs) or not os.path.exists(f"{S}_C_unisq_torque_neg.npz"):
        return None
    r = two_stage([f"{S}_C_unisq_torque_pos.npz"], [f"{S}_C_unisq_torque_neg.npz"])
    return dict(q=np.where(r["held"], r["both"], 0.0), sm=np.min(np.stack([load([f])[0] for f in fs]), 0))


def versus(A, B):
    y = np.r_[A["q"], B["q"]]; s = np.r_[A["sm"], B["sm"]]; z = (s - s.mean()) / s.std(); a_ = np.r_[np.zeros(len(A["q"])), np.ones(len(B["q"]))]
    b, e = ols(y, np.c_[a_, np.ones_like(z), z, z ** 2]); m, se, ratio = matched(B["q"], B["sm"], A["q"], A["sm"])
    return b[0], b[0] / e[0], m, se, ratio, (y, z, a_)


def pooled(P):
    Y = np.concatenate([p[0] for p in P]); cols = [np.concatenate([p[2] for p in P])]; off = 0
    for y, z, a_ in P:
        for f in (np.ones_like(z), z, z ** 2):
            c = np.zeros(len(Y)); c[off:off + len(y)] = f; cols.append(c)
        off += len(y)
    b, e = ols(Y, np.stack(cols, 1)); return b[0], b[0] / e[0]


if __name__ == "__main__":
    hands = sys.argv[1:] or ["shadow", "leap", "dex3", "mano"]
    for tag, lab, cap in (("C", "old grip stability (robot hands no squeeze, 40 N)", 40), ("SQ", "NEW grip stability (squeeze as the torque test, 100 N)", 100)):
        print(f"==== {lab}")
        for a2 in ("rec", "cap"):
            P = []
            for h in hands:
                A, B = arm("base", h, tag), arm(a2, h, tag)
                if A is None or B is None:
                    print(f"   {h:8s} {a2} vs base: missing"); continue
                b, t, m, se, ratio, p = versus(A, B); P.append(p)
                dist = " | ".join(f"{n} 0:{np.mean(X['sm'] == 0):.0%} cap:{np.mean(X['sm'] >= cap):.0%} median {np.median(X['sm']):.1f}" for n, X in (("base", A), (a2, B)))
                print(f"   {h:8s} {a2} vs base at equal stability: regression {b:+.2f} (t {t:+.1f}), matching {m:+.2f} +- {se:.2f} ({ratio:.2f}x) | {dist}")
            if len(P) > 1:
                b, t = pooled(P); print(f"   pooled over {len(P)} hands ({a2} vs base): {b:+.2f} (t {t:+.1f})")
