"""Refinement statistics per arm (tools/refine_grasps.py outputs grasps/c/<arm>_ref.npz).
usage: python tools/refine_report.py"""
import os
import numpy as np
R = __file__.rsplit("/tools/", 1)[0]
ARMS = ["orig", "handle", "palm", "rl", "thumb", "all", "no_palm", "no_rl", "no_thumb"]
print(f"{'arm':10s} {'pen before':>11s} {'pen after':>10s} {'<=1mm':>6s} {'<=2mm':>6s} {'d trans':>8s} {'d rot':>6s} {'d joint':>8s} {'contacts':>12s}")
for a in ARMS:
    f = f"{R}/grasps/c/{a}_ref.npz"
    if not os.path.exists(f):
        continue
    d = np.load(f, allow_pickle=True); m = lambda k: np.median(d[k])
    print(f"{a:10s} {m('refine_pen_before'):9.1f}mm {m('refine_pen_after'):8.2f}mm {100 * np.mean(d['refine_pen_after'] <= 1):5.0f}% "
          f"{100 * np.mean(d['refine_pen_after'] <= 2):5.0f}% {m('refine_dtrans_mm'):6.1f}mm {m('refine_drot_deg'):5.1f}° {m('refine_dq_max'):7.3f}r "
          f"{m('refine_contacts_before'):5.0f} -> {m('refine_contacts_after'):3.0f}")
