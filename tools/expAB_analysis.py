"""Experiment AB (pre-registered, REPORT A8.49): 1600-step refinement (r16) of the Exp AA rec test set's source grasps, protocol B.
  M   capacity mean r16 vs rec (same sources)
  H6  r16 vs rec paired on the same source grasp: mean Q difference > 0 and paired t > 2 (drops = 0); also grasps held in both
  H7  r16 vs base (protocol B) at equal grip stability: regression t > 2 and matching positive; next to rec vs base
usage (dga env, repo root): python tools/expAB_analysis.py
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import load, two_stage
from pushsq_analysis import versus, pooled
DIRS = ["px", "nx", "py", "ny", "pz", "nz"]; HANDS = ["shadow", "allegro", "leap", "dex3", "mano"]


def arm(S, capf):
    if not (os.path.exists(f"{S}_unisq_torque_neg.npz") and os.path.exists(f"{S}_force_nz.npz")):
        return None
    r = two_stage([f"{S}_unisq_torque_pos.npz"], [f"{S}_unisq_torque_neg.npz"])
    sm = np.min(np.stack([load([f"{S}_force_{d}.npz"])[0] for d in DIRS]), 0)
    return dict(q=np.where(r["held"], r["both"], 0.0), held=r["held"], sm=sm, cap=np.load(capf)["cap"])


if __name__ == "__main__":
    P6, P7r, P7 = [], [], []
    for h in HANDS:
        Bs = arm(f"{R}/res_sqb/base_{h}", f"{R}/res_sqb/cap15_base_{h}.npz"); Rc = arm(f"{R}/res_sqb/rec_{h}", f"{R}/res_sqb/cap15_rec_{h}.npz")
        A16 = arm(f"{R}/res_ab/r16_{h}", f"{R}/res_ab/cap15_r16_{h}.npz")
        if Bs is None or Rc is None or A16 is None:
            print(f"== {h}: missing"); continue
        d = A16["q"] - Rc["q"]; t6 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))); both = A16["held"] & Rc["held"]; db = d[both]
        b7, t7, m7, s7, r7, p7 = versus(Bs, A16); b7r, t7r, m7r, s7r, r7r, p7r = versus(Bs, Rc); P7.append(p7); P7r.append(p7r)
        print(f"== {h}: capacity mean rec {Rc['cap'].mean():.2f} -> r16 {A16['cap'].mean():.2f} | held rec {Rc['held'].mean():.0%} r16 {A16['held'].mean():.0%} | "
              f"Q rec {Rc['q'].mean():.2f} -> r16 {A16['q'].mean():.2f}, S_min median {np.median(Rc['sm']):.1f} -> {np.median(A16['sm']):.1f} N")
        print(f"   H6 paired r16 - rec: {d.mean():+.2f} (t {t6:+.1f}) -> {'YES' if d.mean() > 0 and t6 > 2 else 'no'} | held in both ({both.sum()}): {db.mean():+.2f} (t {db.mean() / (db.std(ddof=1) / np.sqrt(len(db))):+.1f})")
        print(f"   H7 at equal grip stability vs base: r16 regression {b7:+.2f} (t {t7:+.1f}), matching {r7:.2f}x -> {'YES' if t7 > 2 and m7 > 0 else 'no'} | (rec: {b7r:+.2f}, t {t7r:+.1f}, {r7r:.2f}x)")
    if len(P7) > 1:
        b, t = pooled(P7); br, tr = pooled(P7r); print(f"== pooled over {len(P7)} hands at equal grip stability vs base: r16 {b:+.2f} (t {t:+.1f}) | rec {br:+.2f} (t {tr:+.1f})")
