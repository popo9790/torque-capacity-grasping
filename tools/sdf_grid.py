"""Cached signed-distance grid of an object mesh (sdf > 0 inside, trimesh convention) and a torch sampler.
The drill keeps its historical cache name assets/drill_sdf_<pitch>.npz; other meshes use assets/<name>_sdf_<pitch>.npz."""
import os
import numpy as np
import torch
import torch.nn.functional as F
import trimesh

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cache_path(mesh_path, pitch=0.002):
    name = "drill" if "035_power_drill" in str(mesh_path) else os.path.splitext(os.path.basename(str(mesh_path)))[0]
    return os.path.join(REPO, "assets", f"{name}_sdf_{int(pitch * 1e4)}.npz")


def load_sdf(mesh_path, dev="cuda", pitch=0.002):
    cp = cache_path(mesh_path, pitch)
    if not os.path.exists(cp):
        mesh = trimesh.load(str(mesh_path), force="mesh")
        lo, hi = mesh.bounds[0] - 0.03, mesh.bounds[1] + 0.03
        axes = [np.arange(lo[i], hi[i] + pitch, pitch) for i in range(3)]
        P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        pq = trimesh.proximity.ProximityQuery(mesh)
        sd = np.concatenate([pq.signed_distance(P[i:i + 20000]) for i in range(0, len(P), 20000)])
        np.savez(cp, sdf=sd.reshape([len(a) for a in axes]).astype(np.float32), lo=lo, hi=hi)
        print(f"[sdf] built {[len(a) for a in axes]} grid -> {cp}", flush=True)
    c = np.load(cp)
    S = torch.tensor(c["sdf"], device=dev)[None, None]; LO = torch.tensor(c["lo"], device=dev).float(); HI = torch.tensor(c["hi"], device=dev).float()

    def sdf(p):  # [B,P,3] -> [B,P]
        u = (p - LO) / (HI - LO) * 2 - 1
        return F.grid_sample(S, u[..., [2, 1, 0]].reshape(1, -1, 1, 1, 3), align_corners=True, padding_mode="border").reshape(p.shape[:2])
    return sdf
