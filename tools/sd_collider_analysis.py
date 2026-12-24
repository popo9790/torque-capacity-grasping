"""Screwdriver lock diagnosis (A8.61; scripts/run_sd_collider.sh, scripts/run_sd_frictionless.sh), all on the same first 100 A8.56
base grasps (+y, 0 -> 30 N m over 60 s, 2 copies). NB the "convex" USD (config.yaml says convexDecomposition) is in fact SDF too:
sim/convert_mesh_sdf.py rewrites the MeshConverter collider to SDF, so cvx and sdf are the same model. PhysX averages hand and object
friction, so "object friction 0" (cvx0 / sdf0) is mu ~ 0.5; f0 / f0w set hand and object friction to 0 (f0w also weightless).
Per condition: share of grasps whose median copy reaches the 30 N m cap, Q = 0, Q < 1 N m, median Q, median max rotation; joints
within 0.02 rad of a limit at torque onset (mean count per grasp, capped vs not capped), largest joint motion onset -> end.
usage: python tools/sd_collider_analysis.py [dir=res_sd_collider]
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = sys.argv[1] if len(sys.argv) > 1 else f"{R}/res_sd_collider"
COND = [("cvx", "original USD (SDF), mu 1 (as A8.56 / A8.59)"), ("sdf", "re-converted USD (also SDF), mu 1"),
        ("cvx0", "object mu 0 only (effective mu ~0.5)"), ("sdf0", "re-converted, object mu 0 only (~0.5)"),
        ("f0", "hand + object mu 0 (frictionless)"), ("f0w", "frictionless, weightless")]
for h in ("shadow", "mano"):
    print(f"== {h}")
    for tag, lab in COND:
        f = f"{D}/{tag}_{h}.npz"
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True); g = z["grasp_idx"]; G = g.max() + 1
        assert (z["max_pos"] > 0).all(), f"{f}: rows with zero displacement (frozen)"
        Q = np.array([np.median(z["tolerance"][g == i]) for i in range(G)]); rot = np.array([np.median(z["max_rot"][g == i]) for i in range(G)])
        cap = Q >= 30 - 1e-6
        line = (f"   {lab:42s} capped {cap.mean():4.0%}  Q=0 {np.mean(Q == 0):4.0%}  Q<1 {np.mean(Q < 1):4.0%}  median Q {np.median(Q):5.2f}  "
                f"median max rot {np.median(rot):5.1f} deg")
        if "q_on" in z:
            lim = z["q_lim"]; q = z["q_on"]; near = (np.abs(q - lim[None, :, 0]) < 0.02) | (np.abs(q - lim[None, :, 1]) < 0.02)
            n = np.array([near[g == i].sum(1).mean() for i in range(G)]); dq = np.abs(z["q_end"] - q).max(1)
            nc = n[cap].mean() if cap.any() else np.nan; nn = n[~cap].mean() if (~cap).any() else np.nan
            line += f" | joints at a limit: capped {nc:.1f}, not capped {nn:.1f} (of {q.shape[1]}); max joint motion onset->end median {np.degrees(np.median(dq)):.1f} deg"
        print(line)
    for tag in ("cvx", "sdf"):   # most-often-at-limit joints in the capped grasps
        f = f"{D}/{tag}_{h}.npz"
        if os.path.exists(f) and "q_on" in np.load(f):
            z = np.load(f, allow_pickle=True); lim = z["q_lim"]; q = z["q_on"]
            near = (np.abs(q - lim[None, :, 0]) < 0.02) | (np.abs(q - lim[None, :, 1]) < 0.02); fr = near.mean(0)
            top = np.argsort(-fr)[:6]; print(f"   {tag}: joints most often at a limit: " + ", ".join(f"{z['q_names'][j]} {fr[j]:.0%}" for j in top))
