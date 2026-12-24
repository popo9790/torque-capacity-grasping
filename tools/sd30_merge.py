"""A8.59: merge the 30 N m retest (res_sqb_y_sd30, grasps with a row at the 10 N m cap in A8.56) with A8.56 (res_sqb_y_sd):
retested grasps take all their new rows, the others keep their A8.56 rows; pushes and cap files are A8.56's (links).
Writes res_sqb_y_sd30m/ and links grasps/tool_phillips_screwdriver/scr/sqb_y_sd30m -> sqb_y_sd (squeeze files).
usage (dga env, repo root): python tools/sd30_merge.py"""
import os, glob
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
O, N, M = f"{R}/res_sqb_y_sd", f"{R}/res_sqb_y_sd30", f"{R}/res_sqb_y_sd30m"; os.makedirs(M, exist_ok=True)
S = f"{R}/grasps/tool_phillips_screwdriver/scr/sqb_y_sd30m"
if not os.path.exists(S): os.symlink("sqb_y_sd", S)
for f in glob.glob(f"{O}/*_force_*.npz") + glob.glob(f"{O}/cap*_*.npz"):
    d = f"{M}/{os.path.basename(f)}"
    if not os.path.exists(d): os.symlink(os.path.relpath(f, M), d)
for f in sorted(glob.glob(f"{N}/*_unisq_torque_*.npz")):
    b = os.path.basename(f); A = b.split("_unisq")[0]; old = dict(np.load(f"{O}/{b}", allow_pickle=True)); new = np.load(f, allow_pickle=True)
    idx = np.load(f"{N}/cap15_{A}.npz")["sd30_src_idx"]; c = int(round(len(new["grasp_idx"]) / len(idx)))
    assert c * len(idx) == len(new["grasp_idx"]) and len(old["grasp_idx"]) % c == 0
    assert (new["max_pos"] > 0).all(), f"{b}: rows with zero displacement (error 20)"
    rows = (idx[:, None] * c + np.arange(c)).ravel()
    for k in ("tolerance", "first_fail_row", "max_rot", "max_pos"): old[k] = old[k].copy(); old[k][rows] = new[k]
    old["sd30_retested"] = np.isin(np.arange(len(old["grasp_idx"])), rows); np.savez(f"{M}/{b}", **old)
    t = new["tolerance"]; print(f"{b}: {len(idx)} retested, at 30 N m cap {np.mean(t >= 30 - 1e-6):.0%}, median {np.median(t):.1f}")
