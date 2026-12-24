"""A8.59 screwdriver diagnosis (scripts/run_sd_diag.sh): D1 (contact forces logged) and D2 (object friction 0).
D1: at the last logged step with torque >= 9.5 N m, sum over hand links of |net contact force| x 18.5 mm (the handle's
largest radius) bounds the torque the contacts can carry about the handle axis, unless one link presses on opposite sides
(a couple inside one link is not seen in its net force). D2: share still holding 10 N m with friction 0 = geometric interlock.
usage (dga env, repo root): python tools/sd_diag_analysis.py"""
import os
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{R}/res_sd_diag"; RMAX = 0.0185
for h in ("shadow", "mano"):
    A = f"base_{h}"; f1, f2 = f"{D}/{A}_D1.npz", f"{D}/{A}_D2.npz"
    if not (os.path.exists(f1) and os.path.exists(f2)):
        print(A, "missing"); continue
    d1, d2 = np.load(f1, allow_pickle=True), np.load(f2, allow_pickle=True)
    t1, t2 = d1["tolerance"], d2["tolerance"]
    F = d1["contact_force"].astype(np.float32); ft = d1["force_tau"]            # [N, T, links], [N, T]
    bound = np.full(len(t1), np.nan)
    for i in range(len(t1)):
        k = np.flatnonzero(ft[i] >= 9.5)
        if len(k): bound[i] = F[i, k[-1]].sum() * RMAX
    ok = ~np.isnan(bound)
    print(f"== {A} (n {len(t1)}; all capped at 10 N m in A8.56)")
    print(f"   D1 (control): held to 10 N m {np.mean(t1 >= 10 - 1e-6):.0%}, median tolerance {np.median(t1):.1f}; max_rot median {np.median(d1['max_rot']):.1f} deg")
    print(f"   D1 at >= 9.5 N m (n {ok.sum()}): sum|F| median {np.median(bound[ok]) / RMAX:.0f} N, sum|F| x 18.5 mm >= 10 N m in {np.mean(bound[ok] >= 10):.0%}, median bound {np.median(bound[ok]):.1f} N m")
    print(f"   D2 (friction 0): held to 10 N m {np.mean(t2 >= 10 - 1e-6):.0%}, median tolerance {np.median(t2):.2f}, dropped before torque {np.mean(t2 == 0):.0%}")
    for name, d in (("D1", d1), ("D2", d2)):
        z = np.mean(d["max_pos"] == 0)
        if z: print(f"   WARNING {name}: {z:.0%} rows with zero displacement (error 20)")
