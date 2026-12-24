"""Calibration of the stronger capacity objective (scripts/run_capcal2.sh), geometry only. Per hand and variant:
capacity mean / median, shift of the mean vs the standard refinement (ref) in ref-SD units (target ~ +1 SD = blind top third),
penetration > 1 mm share, hand motion, largest joint change, touching links.
usage (dga env, repo root): python tools/capcal2_analysis.py
"""
import os
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = f"{R}/res_cal2"
for h in ("shadow", "allegro", "leap", "dex3", "mano"):
    f0 = f"{O}/ref_{h}.cap.npz"
    if not os.path.exists(f0):
        continue
    c0 = np.load(f0)["cap"]
    for v in ("ref", "cap", "L", "R1", "LR1", "LR3", "X1", "X2", "X3", "X4", "S15", "S30", "S15R"):
        f = f"{O}/{v}_{h}"
        if not os.path.exists(f + ".cap.npz"):
            continue
        c = np.load(f + ".cap.npz")["cap"]; g = np.load(f + ".npz")
        print(f"{h:8s} {v:4s} capacity mean {c.mean():.2f} ({(c.mean() - c0.mean()) / c0.std():+.2f} SD) median {np.median(c):.2f} zero {np.mean(c == 0):.0%} | "
              f"pen>1mm {np.mean(g['offref_pen_after'] > 1):.0%} | moved {np.median(g['offref_dtrans_mm']):.1f} mm {np.median(g['offref_drot_deg']):.1f} deg | "
              f"max joint change {np.degrees(np.median(g['offref_dq_max'])):.0f} deg | touching {np.median(g['offref_touch_after']):.0f}"
              + (lambda T: f" | in-loop capacity jumpiness {np.mean(np.abs(np.diff(T[:, 4]))) / max(T[:, 4].mean(), 1e-9):.1%} per 10 steps" if len(T) > 2 else "")(g["offref_trace"] if "offref_trace" in g else np.zeros((0, 8))))
