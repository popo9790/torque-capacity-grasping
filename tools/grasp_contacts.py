"""Hand-drill contacts of DGA-format grasps (run in the `dga` env), for tools/balance_grasps.py.

Per grasp and hand link: the link's surface points within --tol of the drill surface (signed distance from the cached
SDF grid, as tools/refine_grasps.py) are merged into one contact (mean point; normal = drill face normal at the
nearest face, pointing into the drill). Also saves the palm pose (drill frame) for the Jacobians.

usage: python tools/grasp_contacts.py grasps/c/all_ref.npz grasps/c/all_ref_contacts.npz [--tol 0.0015]
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.spatial import cKDTree

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--tol", type=float, default=0.0015)
args = ap.parse_args(); src, dst = os.path.abspath(args.src), os.path.abspath(args.dst)
D = os.path.join(REPO, "third_party", "DexGrasp-Anything"); sys.path.insert(0, D); os.chdir(D)
from utils.handmodel import get_handmodel
from utils.rot6d import rot_to_orthod6d

dev = "cuda"
g = dict(np.load(src, allow_pickle=True)); K = len(g["qpos"])
mesh = trimesh.load(str(g["mesh"]), force="mesh"); FT = cKDTree(mesh.triangles_center)
c = np.load(os.path.join(REPO, "assets", "drill_sdf_20.npz"))
SDF = torch.tensor(c["sdf"], device=dev)[None, None]; LO, HI = torch.tensor(c["lo"], device=dev).float(), torch.tensor(c["hi"], device=dev).float()


def sdf(p):  # [B,P,3] -> [B,P], > 0 inside
    u = (p - LO) / (HI - LO) * 2 - 1
    return F.grid_sample(SDF, u[..., [2, 1, 0]].reshape(1, -1, 1, 1, 3), align_corners=True, padding_mode="border").reshape(p.shape[:2])


hm = get_handmodel(batch_size=K, device=dev)
Rg = torch.tensor(g["hand_rot"], device=dev).float(); tg = torch.tensor(g["hand_pos"], device=dev).float()
x = torch.cat([tg, rot_to_orthod6d(Rg), torch.tensor(g["qpos"], device=dev).float()], -1)
hm.update_kinematics(x)
links = list(hm.surface_points.keys())
contacts = [[] for _ in range(K)]
with torch.no_grad():
    for ln in links:
        T = hm.current_status[ln].get_matrix()                                                     # [K,4,4] hand root frame
        P = (T @ hm.surface_points[ln].transpose(1, 2)).transpose(1, 2)[..., :3]
        P = (Rg @ P.transpose(1, 2)).transpose(1, 2) + tg[:, None]                                 # drill frame
        near = sdf(P).abs() < args.tol
        Pn = P.cpu().numpy(); nm = near.cpu().numpy()
        for k in range(K):
            if nm[k].sum() >= 2:
                p = Pn[k][nm[k]].mean(0); _, tri = FT.query(Pn[k][nm[k]])
                n = -mesh.face_normals[tri].mean(0); n /= np.linalg.norm(n) + 1e-12
                contacts[k].append((ln, p, n, int(nm[k].sum())))
    Tp = hm.current_status["palm"].get_matrix()
    palm_R = (Rg @ Tp[:, :3, :3]).cpu().numpy(); palm_p = ((Rg @ Tp[:, :3, 3:]).squeeze(-1) + tg).cpu().numpy()
names = np.array([";".join(cc[0] for cc in cs) for cs in contacts])
pts = np.array([np.array([cc[1] for cc in cs]).reshape(-1, 3) for cs in contacts], dtype=object)
nrm = np.array([np.array([cc[2] for cc in cs]).reshape(-1, 3) for cs in contacts], dtype=object)
np.savez(dst, link_names=names, points=pts, normals=nrm, palm_R=palm_R, palm_p=palm_p, qpos=g["qpos"],
         joint_names=g["joint_names"], source=src, tol=args.tol)
nc = np.array([len(cs) for cs in contacts])
print(f"{K} grasps: contact links per grasp median {np.median(nc):.0f} (p10 {np.percentile(nc, 10):.0f}, p90 {np.percentile(nc, 90):.0f}); "
      f"with palm {np.mean(['palm' in n for n in names]):.0%} -> {dst}")
