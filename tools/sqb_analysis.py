"""Protocol B (scripts/run_sqb.sh): torque test AND grip stability under each grasp's squeeze pose from the capacity LP.
Per hand (Shadow, Allegro, LEAP, Dex3-1, MANO): Q (min of +-x, 0 if dropped), grip stability S_min (six pushes, 100 N), squeeze
source shares; rec (Exp AA) and cap (Exp Z) vs base at equal S_min: regression Q ~ arm + S_min + S_min^2 (t) and matching
(fixed, error 19); pooled over hands; capacity -> Q at equal S_min within each arm.
usage (dga env, repo root): python tools/sqb_analysis.py [axis: x (default, res_sqb/) | y | z (res_sqb_<axis>/, scripts/run_sqb_axis.sh)] [tag]
       [pairs, comma list, default base:rec,base:cap; A=B instead of A:B also reports the paired difference B - A, for arms
        refined from the same source rows in the same order, e.g. rec=r16y (scripts/run_ab_axis.sh) or base=r16y (run_blender.sh)]
       env GDIR: grasp folder of the run (default grasps/z), e.g. GDIR=grasps/bl ... y _bl base=r16y
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage
from pushsq_analysis import versus, pooled, ols
AX = sys.argv[1] if len(sys.argv) > 1 else "x"; TAG = sys.argv[2] if len(sys.argv) > 2 else ""
PAIRS = [(p.replace("=", ":").split(":") + ["=" in p]) for p in (sys.argv[3] if len(sys.argv) > 3 else "base:rec,base:cap").split(",")]
RS, GS = ("res_sqb", "grasps/z/sqb") if AX == "x" else (f"res_sqb_{AX}{TAG}", f"grasps/z/sqb_{AX}{TAG}")
if os.environ.get("GDIR"): GS = f"{os.environ['GDIR']}/sqb_{AX}{TAG}"  # GDIR as given to run_sqb_axis.sh, e.g. grasps/bl (stick blender)
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]; HANDS = ["shadow", "allegro", "leap", "dex3", "mano"]


def arm(a, h):
    S = f"{R}/{RS}/{a}_{h}"
    if not (os.path.exists(f"{S}_unisq_torque_neg.npz") and os.path.exists(f"{S}_force_nz.npz")):
        return None
    r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"])
    sm = np.min(np.stack([load([f"{S}_force_{d}.npz"])[0] for d in DIRS]), 0)
    t = np.load(f"{R}/{GS}/{a}_{h}_bal.npz"); cap = np.load(f"{R}/{RS}/cap15_{a}_{h}.npz")["cap"]
    return dict(q=np.where(r["held"], r["both"], 0.0), held=r["held"], sm=sm, src=t["sq_source"], cap=cap)


if __name__ == "__main__":
    for a1, a2, paired in PAIRS:
        P = []; D = []; print(f"== {a2} vs {a1} (protocol B, torque axis {AX}{TAG})")
        for h in HANDS:
            A, B = arm(a1, h), arm(a2, h)
            if A is None or B is None:
                print(f"   {h:8s} missing"); continue
            b, t, m, se, ratio, p = versus(A, B); P.append(p)
            z = (A["sm"] - A["sm"].mean()) / A["sm"].std(); bc, ec = ols(A["q"], np.c_[A["cap"], np.ones_like(z), z, z ** 2])
            print(f"   {h:8s} Q {A['q'].mean():.2f} -> {B['q'].mean():.2f} | S_min median {np.median(A['sm']):.1f} -> {np.median(B['sm']):.1f} N (0: {np.mean(A['sm'] == 0):.0%} / {np.mean(B['sm'] == 0):.0%}, "
                  f"at 100 N: {np.mean(A['sm'] >= 100):.0%} / {np.mean(B['sm'] >= 100):.0%}) | equal S_min: regression {b:+.2f} (t {t:+.1f}), matching {m:+.2f} +- {se:.2f} ({ratio:.2f}x) | "
                  f"no squeeze {np.mean(A['src'] == 3):.0%} / {np.mean(B['src'] == 3):.0%} | capacity -> Q in {a1} t {bc[0] / ec[0]:+.1f}")
            if paired:
                assert len(A["q"]) == len(B["q"]), f"{h}: {a1}/{a2} not row-aligned"
                d = B["q"] - A["q"]; D.append(d)
                print(f"   {'':8s} paired (same source rows, n {len(d)}): dQ {d.mean():+.2f} +- {d.std(ddof=1) / np.sqrt(len(d)):.2f} (t {d.mean() / d.std(ddof=1) * np.sqrt(len(d)):+.1f}), "
                      f"{a2} better {np.mean(d > 0):.0%} / worse {np.mean(d < 0):.0%}")
        if len(P) > 1:
            b, t = pooled(P); print(f"   pooled over {len(P)} hands: {b:+.2f} (t {t:+.1f})")
        if len(D) > 1:
            m = np.array([d.mean() for d in D]); v = np.array([d.var(ddof=1) / len(d) for d in D]); w = 1 / v
            print(f"   paired, pooled over {len(D)} hands (inverse variance): dQ {np.sum(w * m) / w.sum():+.2f} (t {np.sum(w * m) / np.sqrt(w.sum()):+.1f})")
