"""Physical refinement of DGA grasps (run in the `dga` env): remove hand-object penetration with the smallest change.

Same refinement for every arm; it does NOT contain any task (torque) term, so differences between arms come only
from the energy terms used while sampling.

Variables (as DGA's output, mesh frame): hand translation (3), rotation (6-D), 24 joint angles.
Objective (Adam, all grasps in one batch, DGA's own hand model):
  E_pen   sum over hand surface points of relu(sdf + margin)^2 [mm^2]  (sdf > 0 inside; trilinear 2 mm grid; margin
          0.5 mm absorbs the grid error)
  E_keep  points in contact at the start (|sdf| < 5 mm) stay within 4 mm of the surface: relu(-sdf - 4 mm)^2
  E_self  DGA's self-repulsion term (SRF) on the hand keypoints, so fingers do not pass through each other
  E_reg   squared change from the DGA sample: translation / 5 mm, rotation-6D / 0.05, joints / 0.1 rad
  joints are clamped to their limits after every step
Stops early when the grid penetration of every grasp is below --tol. The reported penetration before/after is the EXACT
signed distance of the hand surface points to the mesh (trimesh, as tools/inspect_grasps.py).

usage: python tools/refine_grasps.py grasps/c/handle_raw.npz grasps/c/handle_ref.npz [--steps 400] [--tol 1.0]
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import trimesh

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--tol", type=float, default=1.0, help="target max penetration [mm]")
ap.add_argument("--w_reg", type=float, default=1.0)
ap.add_argument("--w_keep", type=float, default=1.0)
ap.add_argument("--w_self", type=float, default=10.0)
ap.add_argument("--pitch", type=float, default=0.002, help="SDF grid spacing [m]")
ap.add_argument("--margin", type=float, default=0.001, help="push the surface points this far outside [m]")
args = ap.parse_args()
src, dst = os.path.abspath(args.src), os.path.abspath(args.dst)
D = os.path.join(REPO, "third_party", "DexGrasp-Anything"); sys.path.insert(0, D); os.chdir(D)
from utils.handmodel import get_handmodel, SRF_loss
from utils.rot6d import rot_to_orthod6d, robust_compute_rotation_matrix_from_ortho6d

dev = "cuda"
g = dict(np.load(src, allow_pickle=True)); K = len(g["qpos"])
mesh_path = str(g["mesh"])

# ---- signed-distance grid of the object (cached per mesh; drill: assets/drill_sdf_20.npz)
sys.path.insert(0, os.path.join(REPO, "tools"))
from sdf_grid import load_sdf
sdf = load_sdf(mesh_path, dev, args.pitch)
mesh = trimesh.load(mesh_path, force="mesh")


hm = get_handmodel(batch_size=K, device=dev)
R0 = torch.tensor(g["hand_rot"], device=dev).float()
t0 = torch.tensor(g["hand_pos"], device=dev).float(); r0 = rot_to_orthod6d(R0).float(); q0 = torch.tensor(g["qpos"], device=dev).float()
lo_j, hi_j = hm.revolute_joints_q_lower.float(), hm.revolute_joints_q_upper.float()
t, r, q = t0.clone().requires_grad_(True), r0.clone().requires_grad_(True), q0.clone().requires_grad_(True)
opt = torch.optim.Adam([{"params": [t], "lr": 5e-4}, {"params": [r], "lr": 5e-3}, {"params": [q], "lr": 5e-3}])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=0)
best = dict(t=t0.clone(), r=r0.clone(), q=q0.clone(), pen=torch.full((K,), 1e9, device=dev))  # lowest grid penetration per grasp


def pts(t, r, q):
    x = torch.cat([t, r, q], -1)
    return hm.get_surface_points(q=x).float(), x


with torch.no_grad():
    p_init, _ = pts(t0, r0, q0); s_init = sdf(p_init)
    contact0 = s_init.abs() < 0.005
    pen0 = torch.clamp(s_init, min=0).amax(1) * 1000
for it in range(args.steps):
    p, x = pts(t, r, q); s = sdf(p)
    e_pen = (torch.clamp(s + args.margin, min=0) * 1000).pow(2).sum(1)
    e_keep = (torch.clamp(-s - 0.004, min=0) * 1000).pow(2).mul(contact0).sum(1) / (contact0.sum(1) + 1)
    e_self = SRF_loss(hm.get_keypoints(q=x)) * K / K  # mean over the batch (SRF_loss divides by B); same gradient per grasp
    e_reg = ((t - t0) / 0.005).pow(2).sum(1) + ((r - r0) / 0.05).pow(2).sum(1) + ((q - q0) / 0.1).pow(2).sum(1)
    loss = (e_pen + args.w_keep * e_keep + args.w_reg * e_reg).sum() + args.w_self * e_self * K
    with torch.no_grad():  # s was computed at the current (t, r, q): keep it if it is the best so far for that grasp
        pen = torch.clamp(s, min=0).amax(1) * 1000
        better = pen < best["pen"] - 1e-3
        for k_, v_ in (("t", t), ("r", r), ("q", q)):
            best[k_][better] = v_.detach()[better]
        best["pen"] = torch.where(better, pen, best["pen"])
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        q.data = torch.max(torch.min(q.data, hi_j), lo_j)
    if it % 50 == 0 or it == args.steps - 1:
        print(f"[refine] it {it:4d} | max pen median {pen.median():.2f} mm, share > {args.tol} mm {100 * (pen > args.tol).float().mean():.0f}% "
              f"| reg {e_reg.mean():.2f}", flush=True)
    if (pen <= args.tol).all():
        break
pq = trimesh.proximity.ProximityQuery(mesh)
def exact_pen(t_, r_, q_):
    with torch.no_grad():
        p_ = pts(t_, r_, q_)[0].cpu().numpy()
    sd = np.stack([pq.signed_distance(p_[k]) for k in range(K)])
    return np.clip(sd, 0, None).max(1) * 1000, (np.abs(sd) < 0.005).sum(1)
pen0_np, c0_np = exact_pen(t0, r0, q0)
t, r, q = best["t"], best["r"], best["q"]
with torch.no_grad():
    pen_np, c_np = exact_pen(t, r, q)
    R = robust_compute_rotation_matrix_from_ortho6d(r)
    drot = torch.rad2deg(torch.arccos(((torch.einsum("bij,bij->b", R, R0) - 1) / 2).clamp(-1, 1)))
out = dict(g)
out.update(hand_pos=t.detach().cpu().numpy(), hand_rot=R.cpu().numpy(), qpos=q.detach().cpu().numpy(),
           refine_pen_before=pen0_np, refine_pen_after=pen_np,
           refine_dtrans_mm=((t - t0).norm(dim=1) * 1000).detach().cpu().numpy(), refine_drot_deg=drot.cpu().numpy(),
           refine_dq_max=(q - q0).abs().amax(1).detach().cpu().numpy(),
           refine_contacts_before=c0_np, refine_contacts_after=c_np)
np.savez(dst, **out)
f = lambda k: np.median(out[k])
print(f"[refine] {K} grasps -> {dst}\n  max penetration median {f('refine_pen_before'):.1f} -> {f('refine_pen_after'):.2f} mm, "
      f"share <= {args.tol} mm {100 * np.mean(out['refine_pen_after'] <= args.tol):.0f}%\n  change: translation median {f('refine_dtrans_mm'):.1f} mm, "
      f"rotation {f('refine_drot_deg'):.1f} deg, max joint {f('refine_dq_max'):.3f} rad | contact points {f('refine_contacts_before'):.0f} -> "
      f"{f('refine_contacts_after'):.0f}", flush=True)
