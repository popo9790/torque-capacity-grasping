"""Build grasp sets from a candidate pool for the grasp-selection test (no RL needed to select).

score = rank-z(tau_cap_unit) + rank-z(sectors) + rank-z(n_links) - rank-z(rot_pre)   (fixed from the analysis of the
68 baseline grasps; tools/grasp_metrics.py), computed within the new pool from its probed contacts.
Sets (K grasps each):
  top     highest score
  random  uniform random from the pool (seed 0)
  held    uniform random among grasps that held the drill in every probe copy (the current filter)
  top_held  highest score among the held grasps

usage: python tools/select_grasps.py grasps/v3_pool_official.npz res_handle/grasp_metrics_v3.npz grasps/v3_sel --k 68
"""
import argparse
import numpy as np
from scipy.stats import rankdata

ap = argparse.ArgumentParser()
ap.add_argument("pool"); ap.add_argument("metrics"); ap.add_argument("prefix"); ap.add_argument("--k", type=int, default=68)
a = ap.parse_args()
g = dict(np.load(a.pool, allow_pickle=True)); M = np.load(a.metrics)
K = len(g["qpos"]); assert len(M["grasp"]) == K
z = lambda x: (rankdata(x) - rankdata(x).mean()) / max(rankdata(x).std(), 1e-9)
score = z(M["tau_cap_unit"]) + z(M["sectors"]) + z(M["n_links"]) - z(M["rot_pre"])
held = M["held_all_copies"]
rng = np.random.default_rng(0)
k = min(a.k, K)
sets = {"top": np.argsort(-score)[:k], "random": rng.choice(K, k, replace=False)}
hi = np.where(held)[0]
sets["held"] = rng.choice(hi, min(k, len(hi)), replace=False)
sets["top_held"] = hi[np.argsort(-score[hi])][:k]
for name, idx in sets.items():
    idx = np.sort(idx)
    out = {key: (v[idx] if np.ndim(v) and v.shape[0] == K and key != "joint_names" else v) for key, v in g.items()}
    out["pool_idx"] = idx; out["score"] = score[idx]
    np.savez(f"{a.prefix}_{name}.npz", **out)
    print(f"{name:9s} {len(idx):3d} grasps | score mean {score[idx].mean():+.2f} | held-in-probe {held[idx].mean():.0%}")
print(f"pool {K}, held in every copy {held.sum()}")
