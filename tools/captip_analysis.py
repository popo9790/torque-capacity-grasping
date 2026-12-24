"""Fingertip limit on the capacity (scripts/run_captip.sh, run_capcal4.sh; exploratory, 2026-12-18).
  step 2  validity: t of capacity in Q ~ cap + S_min + S_min^2 + template FE on the original-Dexonomy sets (Exp X grip,
          Exp Z drill), for the standard capacity (off) and the variants T5 / T3 (fingertip normal force <= 50 / 30 %),
          TM (fingertip friction 0.5); and for Exp AA (drill): rec - base capacity shift (base SD) and the fingertip share
  step 3  calibration (res_cal2): X3 (Exp AA setting) vs X3T5 / X3T3 (same + fingertip limit in the refinement): capacity
          shift vs the standard refinement, fingertip share of the LP force, motion, penetration
usage (dga env, repo root): python tools/captip_analysis.py
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from capdiag_analysis import qs, tfit
HANDS = ["shadow", "allegro", "leap", "dex3", "mano"]; VARS = ["T5", "T3", "TM"]


def off(D, a, h):   # standard capacity (Shadow at >= 1000 points)
    f = {("x", "gen"): [f"res_x/capK_gen_{h}.npz", f"res_x/capA_gen_{h}.npz"], ("z", "base"): [f"res_z/capAA_base_{h}.npz"],
         ("z", "rec"): [f"res_z/capD_rec_{h}.npz"]}[(D, a)]
    return next(np.load(f"{R}/{x}") for x in f if os.path.exists(f"{R}/{x}"))


if __name__ == "__main__":
    print("== step 2: validity t (capacity -> Q at equal S_min, template FE), original Dexonomy grasps")
    for lab, D, a, gf in (("grip  X", "x", "gen", "grasps/x/gen_{h}_test.npz"), ("drill Z", "z", "base", "grasps/z/base_{h}_test.npz")):
        for h in HANDS:
            q, sm, fe = qs(D, f"{a}_{h}", f"{R}/{gf.format(h=h)}"); c0 = off(D, a, h)
            cells = [f"off {tfit(q, c0['cap'], sm, fe):+5.1f} (tip {np.nanmean(c0['tip_share']) if 'tip_share' in c0 else np.nan:.0%})"]
            for v in VARS:
                f = f"{R}/res_{D}/cap{v}_{a}_{h}.npz"
                cells.append(f"{v} {tfit(q, np.load(f)['cap'], sm, fe):+5.1f}" if os.path.exists(f) else f"{v}   -  ")
            print(f"   {lab} {h:8s} " + "  ".join(cells))
    print("== step 2: Exp AA (drill) capacity shift rec - base [base SD] and fingertip share of the LP force (base -> rec)")
    for h in HANDS:
        cells = []
        for v in ["off"] + VARS:
            if v == "off":
                b, r = off("z", "base", h), off("z", "rec", h)
            else:
                fb, fr = f"{R}/res_z/cap{v}_base_{h}.npz", f"{R}/res_z/cap{v}_rec_{h}.npz"
                if not (os.path.exists(fb) and os.path.exists(fr)):
                    cells.append(f"{v} -"); continue
                b, r = np.load(fb), np.load(fr)
            ts = f" tip {np.nanmean(b['tip_share']):.0%}->{np.nanmean(r['tip_share']):.0%}" if "tip_share" in b and "tip_share" in r else ""
            cells.append(f"{v} {(r['cap'].mean() - b['cap'].mean()) / b['cap'].std():+.2f}{ts}")
        print(f"   {h:8s} " + " | ".join(cells))
    print("== step 3: calibration (grip, 128 per hand): shift vs the standard refinement [ref SD], standard capacity / limited capacity")
    O = f"{R}/res_cal2"
    for h in HANDS:
        ref = f"{O}/ref_{h}.cap.npz"
        if not os.path.exists(ref):
            continue
        c0 = np.load(ref)["cap"]
        for v in ("X3", "X3T5", "X3T3"):
            if not os.path.exists(f"{O}/{v}_{h}.cap.npz"):
                continue
            c = np.load(f"{O}/{v}_{h}.cap.npz"); g = np.load(f"{O}/{v}_{h}.npz")
            lim = f" | limited capacity mean {np.load(f'{O}/{v}_{h}.capT.npz')['cap'].mean():.2f}" if os.path.exists(f"{O}/{v}_{h}.capT.npz") else ""
            tip = f" | fingertip share {np.nanmean(c['tip_share']):.0%}" if "tip_share" in c else ""
            print(f"   {h:8s} {v:5s} capacity mean {c['cap'].mean():.2f} ({(c['cap'].mean() - c0.mean()) / c0.std():+.2f} SD){lim}{tip} | "
                  f"pen>1mm {np.mean(g['offref_pen_after'] > 1):.0%} | moved {np.median(g['offref_dtrans_mm']):.1f} mm | touching {np.median(g['offref_touch_after']):.0f}")
