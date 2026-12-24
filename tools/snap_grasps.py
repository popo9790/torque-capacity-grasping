"""Snap DGA-format grasps into contact (run in the `dga` env): hand root fixed, finger joints adjusted so that every
link whose closest surface point is within --reach of the drill just touches it (signed distance -> 0 from outside),
without penetrating. Physical refinement (tools/refine_grasps.py) leaves most links 1-5 mm away; with no extra
squeeze those gaps never close in the simulation and the drill moves until it hits the fingers.

loss = sum_links_in_reach  (1000 * relu(-min_sdf - 0.0002))^2          pull to contact (0.2 mm tolerance)
     + w_pen * sum_points (1000 * relu(sdf - 0.0002))^2                  no penetration beyond 0.2 mm
     + w_reg * sum ((q - q0) / 0.1)^2                                     stay close
(sdf > 0 inside, cached grid as tools/refine_grasps.py). Wrist joints are frozen.

usage: python tools/snap_grasps.py grasps/c/all_ref.npz grasps/c/all_snap.npz [--reach 0.005]
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--reach", type=float, default=0.005); ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--w_pen", type=float, default=1.0); ap.add_argument("--w_reg", type=float, default=0.01)
args = ap.parse_args(); src, dst = os.path.abspath(args.src), os.path.abspath(args.dst)
D = os.path.join(REPO, "third_party", "DexGrasp-Anything"); sys.path.insert(0, D); os.chdir(D)
from utils.handmodel import get_handmodel
from utils.rot6d import rot_to_orthod6d

dev = "cuda"
g = dict(np.load(src, allow_pickle=True)); K = len(g["qpos"])
c = np.load(os.path.join(REPO, "assets", "drill_sdf_20.npz"))
SDF = torch.tensor(c["sdf"], device=dev)[None, None]; LO, HI = torch.tensor(c["lo"], device=dev).float(), torch.tensor(c["hi"], device=dev).float()


def sdf(p):
    u = (p - LO) / (HI - LO) * 2 - 1
    return F.grid_sample(SDF, u[..., [2, 1, 0]].reshape(1, -1, 1, 1, 3), align_corners=True, padding_mode="border").reshape(p.shape[:2])


hm = get_handmodel(batch_size=K, device=dev)
Rg = torch.tensor(g["hand_rot"], device=dev).float(); tg = torch.tensor(g["hand_pos"], device=dev).float(); r6 = rot_to_orthod6d(Rg).float()
q0 = torch.tensor(g["qpos"], device=dev).float(); lo, hi = hm.revolute_joints_q_lower.float(), hm.revolute_joints_q_upper.float()
links = [l for l in hm.surface_points.keys()]


def link_sdf(q):
    hm.update_kinematics(torch.cat([tg, r6, q], -1)); out = {}
    for ln in links:
        T = hm.current_status[ln].get_matrix()
        P = (T @ hm.surface_points[ln].transpose(1, 2)).transpose(1, 2)[..., :3]
        out[ln] = sdf((Rg @ P.transpose(1, 2)).transpose(1, 2) + tg[:, None])
    return out


with torch.no_grad():
    s0 = link_sdf(q0)
    reach = {ln: (-s.max(1).values < args.reach) for ln, s in s0.items()}          # closest point within reach (or inside)
    touch0 = sum(((-s.max(1).values) < 0.0015).float() for s in s0.values())
fw = torch.ones(q0.shape[1], device=dev); fw[:2] = 0                                # wrist frozen
q = q0.clone().requires_grad_(True); opt = torch.optim.Adam([q], lr=3e-3)
for it in range(args.steps):
    s = link_sdf(q)
    e_pull = sum((torch.relu(-s[ln].max(1).values - 0.0002) * 1000).pow(2) * reach[ln] for ln in links)
    e_pen = sum((torch.relu(s[ln] - 0.0002) * 1000).pow(2).sum(1) for ln in links)      # more than 0.2 mm inside
    e_reg = ((q - q0) / 0.1).pow(2).sum(1)
    loss = (e_pull + args.w_pen * e_pen + args.w_reg * e_reg).sum()
    opt.zero_grad(); loss.backward(); q.grad *= fw; opt.step()
    with torch.no_grad():
        q.data = torch.max(torch.min(q.data, hi), lo)
with torch.no_grad():
    s1 = link_sdf(q)
    touch1 = sum(((-v.max(1).values) < 0.0015).float() for v in s1.values())
    pen1 = torch.stack([v.max(1).values for v in s1.values()], 1).amax(1) * 1000
    nreach = sum(r.float() for r in reach.values())
out = dict(g); out.update(qpos=q.detach().cpu().numpy(), snap_q0=g["qpos"], snap_dq_max=(q - q0).abs().amax(1).detach().cpu().numpy(),
                         snap_touch_before=touch0.cpu().numpy(), snap_touch_after=touch1.cpu().numpy(), snap_pen_mm=pen1.cpu().numpy())
np.savez(dst, **out)
print(f"{K} grasps: links within {1000 * args.reach:.0f} mm median {nreach.median():.0f}; touching (< 1.5 mm) median "
      f"{touch0.median():.0f} -> {touch1.median():.0f}; max penetration median {pen1.median():.2f} mm (p90 {pen1.quantile(0.9):.2f}); "
      f"max joint change median {np.degrees(np.median(out['snap_dq_max'])):.1f} deg -> {dst}", flush=True)
