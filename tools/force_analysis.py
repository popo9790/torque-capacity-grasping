"""Exp M: which hand links carry the grip force during the motor-torque ramp, in grasps with / without the torque
structure (tools/torque_test.py --log_forces outputs res_*/<arm>_m_forces.npz). Per grasp (median over copies):
  F0      total contact force on the tool when the torque starts (squeeze preload, N)
  dF      increase of the total force between torque onset and 0.5 N m (how much the grasp "tightens" under load)
  share of the force on: palm, thumb non-distal / distal, finger proximal+middle / distal, ring + little fingers
Compared between grasps that satisfy the four-condition rule (official geometry) and those that do not.
usage: python tools/force_analysis.py"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools")
from two_stage import two_stage
SETS = {"grip (Exp D)": ("dtq", "d", [f"{g}_s{s}" for g in ("fc", "tqb", "fcst", "tqbst") for s in (81, 82)]),
        "drill (Exp C)": ("dtqd", "c", ["fc_s61", "fc_s62", "tqb_s61", "tqb_s62"])}


def groups(names):
    n = [str(x).replace("robot0_", "") for x in names]
    g = dict(palm=[i for i, x in enumerate(n) if x in ("palm", "lfmetacarpal")],
             th_body=[i for i, x in enumerate(n) if x.startswith("th") and "distal" not in x],
             th_tip=[i for i, x in enumerate(n) if x == "thdistal"],
             fi_body=[i for i, x in enumerate(n) if x[:2] in ("ff", "mf", "rf", "lf") and ("proximal" in x or "middle" in x)],
             fi_tip=[i for i, x in enumerate(n) if x[:2] in ("ff", "mf", "rf", "lf") and "distal" in x],
             ulnar=[i for i, x in enumerate(n) if x[:2] in ("rf", "lf") and "metacarpal" not in x])
    return g


def per_grasp(z):
    f = z["contact_force"].astype(np.float32); tau = z["force_tau"]; gi = z["grasp_idx"]; G = gi.max() + 1
    gr = groups(z["body_names"]); rows = []
    for i in range(G):
        m = gi == i; fi = np.median(f[m], 0); ti = np.median(tau[m], 0)      # [T, B], [T]
        on = np.argmax(ti > 1e-3) if (ti > 1e-3).any() else len(ti) - 1
        k5 = np.argmax(ti >= 0.5) if (ti >= 0.5).any() else len(ti) - 1
        tot0 = fi[on].sum(); tot5 = fi[k5].sum()
        sh = {k: fi[on, v].sum() / (tot0 + 1e-6) for k, v in gr.items()}
        rows.append(dict(F0=tot0, dF=tot5 - tot0, **sh))
    return rows


if __name__ == "__main__":
    for name, (D, sfx, arms) in SETS.items():
        rows, q, rule = [], [], []
        for a in arms:
            fz = f"{R}/res_{D}/{a}_m_forces.npz"
            if not os.path.exists(fz):
                continue
            z = np.load(fz, allow_pickle=True); rows += per_grasp(z)
            r = two_stage([f"{R}/res_{D}/{a}_{sfx}_unisq_torque_pos.npz"], [f"{R}/res_{D}/{a}_{sfx}_unisq_torque_neg.npz"])
            q.append(np.where(r["held"], r["both"], 0)); h = np.load(f"{R}/grasps/{D}/{a}_held.npz")
            sc = np.load(f"{R}/grasps/{D}/{a}_offscores.npz" if os.path.exists(f"{R}/grasps/{D}/{a}_offscores.npz") else f"{R}/res_{D}/{a}_c_scores.npz")
            rule.append(sc["score"][h["held_src_idx"]] >= 4 if len(sc["score"]) != len(h["held_src_idx"]) else sc["score"] >= 4)
        if not rows:
            print(name, "no force logs yet"); continue
        q, rule = np.concatenate(q), np.concatenate(rule); keys = list(rows[0])
        X = {k: np.array([r[k] for r in rows]) for k in keys}
        print(f"== {name}: {len(q)} grasps ({rule.mean():.0%} satisfy the rule)")
        for k in keys:
            x = X[k]; rho = np.corrcoef(x, q)[0, 1]
            print(f"  {k:8s} rule {np.mean(x[rule]):7.2f}  no rule {np.mean(x[~rule]):7.2f}   corr with Q {rho:+.2f}")
