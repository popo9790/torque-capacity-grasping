"""Split a grasp file into chunks (<= --size grasps), or merge tools/torque_test.py outputs of such chunks back into one
file (grasp_idx offset per chunk). Large single runs (>~250 grasps x 4 copies) overflow PhysX's collision stack.
usage: python tools/chunk_grasps.py split grasps.npz --size 200          -> grasps_k0.npz, grasps_k1.npz, ... (prints count)
       python tools/chunk_grasps.py merge out.npz part0.npz part1.npz ...       (torque_test outputs)
       python tools/chunk_grasps.py cat out.npz grasps_k0.npz grasps_k1.npz ...   (grasp files: concatenate)
"""
import sys
import numpy as np
mode = sys.argv[1]
if mode == "split":
    f = sys.argv[2]; size = int(sys.argv[sys.argv.index("--size") + 1]) if "--size" in sys.argv else 200
    d = dict(np.load(f, allow_pickle=True)); N = len(d["qpos"]); n = 0
    for c, i in enumerate(range(0, N, size)):
        np.savez(f.replace(".npz", f"_k{c}.npz"), **{k: (v[i:i + size] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()}); n += 1
    print(n)
elif mode == "cat":
    out, parts = sys.argv[2], sys.argv[3:]; Z = [dict(np.load(p, allow_pickle=True)) for p in parts]
    Ns = [len(z["qpos"]) for z in Z]; m = {}
    for k, v0 in Z[0].items():
        per = np.ndim(v0) and k != "joint_names" and all(np.ndim(z[k]) and len(z[k]) == n for z, n in zip(Z, Ns))
        m[k] = np.concatenate([z[k] for z in Z]) if per else v0
    np.savez(out, **m); print(f"concatenated {len(parts)} grasp files -> {out} ({sum(Ns)} grasps)")
else:
    out, parts = sys.argv[2], sys.argv[3:]; Z = [dict(np.load(p, allow_pickle=True)) for p in parts]; off = 0; m = {}
    for z in Z:
        z["grasp_idx"] = z["grasp_idx"] + off; off = int(z["grasp_idx"].max()) + 1
    for k in Z[0]:
        v0 = Z[0][k]
        m[k] = np.concatenate([z[k] for z in Z]) if np.ndim(v0) and k not in ("body_names",) else v0
    np.savez(out, **m); print(f"merged {len(parts)} parts -> {out} ({off} grasps)")
