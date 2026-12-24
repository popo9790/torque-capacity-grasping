"""Merge grasp files (official hand) into one study set with a source label per grasp, and split it into chunks.

usage: python tools/merge_grasps.py out_prefix --chunk 200 name=file.npz ...
  -> out_prefix_all.npz (with 'set' and 'set_idx'), out_prefix_c0.npz, out_prefix_c1.npz, ...
"""
import sys
import numpy as np

prefix = sys.argv[1]
chunk = int(sys.argv[sys.argv.index("--chunk") + 1]) if "--chunk" in sys.argv else 200
specs = [a for a in sys.argv[2:] if "=" in a]
parts = []
for s in specs:
    name, f = s.split("=", 1)
    d = dict(np.load(f, allow_pickle=True)); K = len(d["qpos"])
    per = {k: v for k, v in d.items() if np.ndim(v) and v.shape[0] == K and k != "joint_names"}
    per["set"] = np.array([name] * K); per["set_idx"] = np.arange(K)
    parts.append((per, d))
keys = set.intersection(*[set(p.keys()) for p, _ in parts])
base = parts[0][1]
out = {k: np.concatenate([p[k] for p, _ in parts]) for k in keys}
for k in ["joint_names", "hand"]:
    if k in base:
        out[k] = base[k]
N = len(out["qpos"]); np.savez(f"{prefix}_all.npz", **out)
for c, i0 in enumerate(range(0, N, chunk)):
    np.savez(f"{prefix}_c{c}.npz", **{k: (v[i0:i0 + chunk] if np.ndim(v) and len(v) == N and k not in ("joint_names",) else v) for k, v in out.items()})
print(f"{N} grasps -> {prefix}_all.npz, {(N + chunk - 1) // chunk} chunks; per set: " +
      ", ".join(f"{n} {np.sum(out['set'] == n)}" for n in dict.fromkeys(out["set"])))
