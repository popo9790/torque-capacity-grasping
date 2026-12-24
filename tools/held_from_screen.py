"""Held set from a chunked static screen (as in scripts/run_expQ.sh): grasp i of chunk c is held if, over its copies, the
median of "failed before the motor" is <= 0.5. Writes <offref>_held.npz -> <dst> with held_src_idx (index in the offref file).
usage: python tools/held_from_screen.py <offref.npz> <screen_prefix> <chunk_size> <dst_held.npz>
       (screen files: <screen_prefix>_c<k>.npz, one per chunk of <chunk_size> grasps, in order)
"""
import sys
import numpy as np
src, pre, cs, dst = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
g = dict(np.load(src, allow_pickle=True)); N = len(g["qpos"]); idx = []
for c in range((N + cs - 1) // cs):
    z = np.load(f"{pre}_c{c}.npz"); gi, ff, k = z["grasp_idx"], z["first_fail_row"], int(z["rows_before_motor"])
    idx += [cs * c + i for i in range(gi.max() + 1) if np.median(((ff >= 0) & (ff < k))[gi == i].astype(float)) <= 0.5]
idx = np.array(idx, int)
np.savez(dst, **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in g.items()}, held_src_idx=idx)
print(f"{src}: held {len(idx)} / {N}")
