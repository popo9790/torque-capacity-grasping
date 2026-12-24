"""Differentiable forward kinematics and collision-surface points of the IsaacLab official Shadow Hand, from
assets/official_hand_geom.npz (tools/extract_official_hand.py). Pure torch; no simulator needed.

  fk = OfficialFK(device); T = fk.body_poses(root_T [B,4,4], q [B,24] in fk.joint_names order) -> [B, n_bodies, 4, 4]
  P, body_idx = fk.surface_points(T) -> [B, n_points, 3] world points (and the body index of each point)
"""
import os
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _rotx(q):
    c, s = torch.cos(q), torch.sin(q); o, z = torch.ones_like(q), torch.zeros_like(q)
    R = torch.stack([o, z, z, z, z, c, -s, z, z, s, c, z, z, z, z, o], -1).reshape(*q.shape, 4, 4)
    return R


class OfficialFK:
    def __init__(self, device="cuda", path=f"{REPO}/assets/official_hand_geom.npz", max_pts_per_body=None):
        g = np.load(path, allow_pickle=True); self.dev = device
        self.body_names = [str(b) for b in g["body_names"]]; self.parent = [int(p) for p in g["parent"]]
        jn = [str(j) for j in g["joint_names"]]
        self.joint_of_body = [j if (j and not j.startswith("fixed:")) else None for j in jn]
        self.joint_names = [j for j in self.joint_of_body if j]
        f = lambda a: torch.tensor(np.asarray(a, np.float32), device=device)
        self.L0 = f(g["local0"]); self.L1inv = torch.linalg.inv(f(g["local1"]))
        self.limits = f(g["joint_limits"])
        pts, idx = [], []
        for i, p in enumerate(g["points"]):
            p = np.asarray(p, np.float32).reshape(-1, 3)
            if max_pts_per_body and len(p) > max_pts_per_body:
                p = p[np.random.default_rng(i).choice(len(p), max_pts_per_body, replace=False)]
            pts.append(p); idx += [i] * len(p)
        self.pts = f(np.concatenate(pts)); self.pt_body = torch.tensor(idx, device=device)
        self.jidx = [self.joint_names.index(j) if j else -1 for j in self.joint_of_body]
        # joint limits in joint_names order (USD limits are in degrees)
        lim = {j: g["joint_limits"][i] for i, j in enumerate(self.joint_of_body) if j}
        self.q_lo = torch.tensor([np.radians(lim[j][0]) for j in self.joint_names], device=device, dtype=torch.float32)
        self.q_hi = torch.tensor([np.radians(lim[j][1]) for j in self.joint_names], device=device, dtype=torch.float32)

    def body_poses(self, root_T, q):
        B = q.shape[0]; T = [None] * len(self.body_names)
        for i, p in enumerate(self.parent):
            if p < 0:
                T[i] = root_T; continue
            J = _rotx(q[:, self.jidx[i]]) if self.jidx[i] >= 0 else torch.eye(4, device=self.dev).expand(B, 4, 4)
            T[i] = T[p] @ self.L0[i] @ J @ self.L1inv[i]
        return torch.stack(T, 1)

    def surface_points(self, T):
        Tp = T[:, self.pt_body]                                                   # [B,P,4,4]
        return (Tp[..., :3, :3] @ self.pts[None, :, :, None]).squeeze(-1) + Tp[..., :3, 3], self.pt_body
