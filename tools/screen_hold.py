"""Weight-holding precondition screen.

Input: a sim/drill_test.py run with the static grip and no motor (--schedule const --torques 0 x K), i.e. K identical
copies of every grasp. A grasp satisfies the precondition if the drill stays within 2 cm / 10 deg of its post-close
pose for the whole run in all K copies. Writes the passing grasps as a new grasp file (same keys, rows subset).

usage: python tools/screen_hold.py --run res_handle/screen_hold.npz --grasps grasps/official_handle_baseline.npz \
           --out grasps/official_handle_screened.npz
"""
import argparse
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--grasps", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

d = np.load(a.run, allow_pickle=True)
gi, ok = d["grasp_idx"], d["success_strict"].astype(bool)
G = gi.max() + 1
K = np.bincount(gi)[0]
n_ok = np.array([ok[gi == g].sum() for g in range(G)])
keep = n_ok == K
print(f"{G} grasps x {K} copies (static grip, no motor)")
print(f"  pass all {K}: {keep.sum()} | pass some: {np.sum((n_ok > 0) & ~keep)} | pass none: {np.sum(n_ok == 0)}")
print(f"  kept grasp ids: {np.where(keep)[0].tolist()}")
g = np.load(a.grasps, allow_pickle=True)
out = {}
for k in g.files:
    v = g[k]
    out[k] = v[keep] if (v.ndim >= 1 and len(v) == G and k != "joint_names") else v
out["screen_src_idx"] = np.where(keep)[0]
out["screen_note"] = np.array(f"static grip, no motor, {K} copies, all must hold (2 cm / 10 deg); from {a.grasps}")
np.savez(a.out, **out)
print(f"saved {keep.sum()} grasps -> {a.out}")
