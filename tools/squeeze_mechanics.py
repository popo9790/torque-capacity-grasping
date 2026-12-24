"""Mechanics of the uniform squeeze (run in the `dga` env): how much balanced grip force, and how much frictional
torque about the handle axis, can each official-hand grasp produce when every flexion joint pushes with its squeeze
torque? A quasi-static model of the torque test's squeeze (target = q + 0.05 rad on the flexion joints, stiffness 20).

Contacts: per hand body, the collision points within --tol of the object -> one contact at their mean, normal = object
surface normal (SDF gradient). Contact Jacobians from the official FK (rl/official_fk.py) by autograd.
Model: contact normal forces f >= 0 (hand pushes the object along the inward normal) with
   (a) joint equilibrium on every flexion DoF: J_j^T sum_i n_i f_i = tau_j, tau_j = sign_j * min(K delta, effort_j);
       the distal pair J1/J0 of FF/MF/RF/LF is one tendon DoF (q0 = 1.142 q1, actuator on J1)
   (b) object force balance: sum_i n_i f_i = 0 (palm contacts are passive and supply any reaction)
solved as weighted non-negative least squares. Outputs per grasp:
   N       total balanced normal force (N)
   T       frictional torque capacity about the handle axis: mu * sum_i f_i * r_i (r_i = distance of contact i from the
           axis), mu = 1 (N m)
   N_fing  finger (non-palm) normal force; resid = relative residual of (a)+(b)
Why proximal contacts matter here: a force at distance d from a joint costs tau = f d of that joint's torque, and a
fingertip force loads every joint of the chain in series, so the same squeeze torque yields more normal force on the
proximal / middle phalanx than at the tip; without an opposing digit (or palm) the forces cannot balance.
usage: python tools/squeeze_mechanics.py grasps.npz [--axis ..] [--center ..] --out mech.npz
"""
import argparse, os, sys
import numpy as np, torch
from scipy.optimize import nnls
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(REPO, "rl")); sys.path.insert(0, os.path.join(REPO, "tools"))
from official_fk import OfficialFK
from sdf_grid import load_sdf
from common import OFFICIAL_FLEX
EFFORT = {"J2": 0.9, "J1": 0.7245, "THJ3": 1.45, "THJ1": 0.99, "THJ0": 0.81, "LFJ2": 0.9}
RATIO = 0.00805 / 0.00705


def mechanics(path, axis=(0, 1, 0), center=(0, 0, 0), tol=0.0015, K=20.0, delta=0.05, w_bal=3.0, dev="cuda", fk=None):
    g = dict(np.load(path, allow_pickle=True)); N = len(g["qpos"]); names = [str(n) for n in g["joint_names"]]
    fk = fk or OfficialFK(dev, max_pts_per_body=300); sdf = load_sdf(str(g["mesh"]), dev)
    jn = fk.joint_names; bn = [b.replace("robot0_", "") for b in fk.body_names]
    a = np.asarray(axis, float); a /= np.linalg.norm(a); c = np.asarray(center, float)
    # generalized squeeze DoFs: list of (coefficient vector over fk joints, torque)
    dofs = []
    for f in ["FF", "MF", "RF", "LF"]:
        v = np.zeros(len(jn)); v[jn.index(f"robot0_{f}J2")] = 1; dofs.append((v, OFFICIAL_FLEX[f"robot0_{f}J2"] * min(K * delta, 0.9)))
        v = np.zeros(len(jn)); v[jn.index(f"robot0_{f}J1")] = 1; v[jn.index(f"robot0_{f}J0")] = RATIO; dofs.append((v, OFFICIAL_FLEX[f"robot0_{f}J1"] * min(K * delta, 0.7245)))
    for j, e in [("THJ3", 1.45), ("THJ1", 0.99), ("THJ0", 0.81)]:
        v = np.zeros(len(jn)); v[jn.index(f"robot0_{j}")] = 1; dofs.append((v, OFFICIAL_FLEX[f"robot0_{j}"] * min(K * delta, e)))
    Dm = np.stack([d[0] for d in dofs]); tau = np.array([d[1] for d in dofs])
    q_all = torch.tensor(g["qpos"][:, [names.index(j) for j in jn]], device=dev).float()
    out = np.full((N, 4), np.nan)
    ipalm = bn.index("palm")
    for k in range(N):
        Tr = torch.eye(4, device=dev); Tr[:3, :3] = torch.tensor(g["hand_rot"][k], device=dev).float(); Tr[:3, 3] = torch.tensor(g["hand_pos"][k], device=dev).float()
        q0 = q_all[k:k + 1]
        with torch.no_grad():
            P, pb = fk.surface_points(fk.body_poses(Tr[None], q0)); s = sdf(P)[0]
        P, pb, s = P[0], pb, s
        m = (s > -tol)
        if not m.any():
            continue
        bodies = sorted(set(pb[m].tolist()))
        # contact per body: mean point (body-local, to differentiate), normal from the SDF gradient
        Tb0 = fk.body_poses(Tr[None], q0)[0]
        locs, cpts = [], []
        for b in bodies:
            mb = m & (pb == b); pw = P[mb].mean(0); cpts.append(pw)
            Tbi = Tb0[b]; locs.append((torch.linalg.inv(Tbi) @ torch.cat([pw, torch.ones(1, device=dev)]))[:3])
        cp = torch.stack(cpts); eps = 1e-3
        grad = torch.stack([(sdf((cp + eps * torch.eye(3, device=dev)[i])[None])[0] - sdf((cp - eps * torch.eye(3, device=dev)[i])[None])[0]) / (2 * eps) for i in range(3)], -1)
        n_in = torch.nn.functional.normalize(grad, dim=-1).cpu().numpy()          # into the object (SDF grows inside)

        def contact_pts(q):
            Tb = fk.body_poses(Tr[None], q[None])[0]
            return torch.stack([(Tb[b] @ torch.cat([l, torch.ones(1, device=dev)]))[:3] for b, l in zip(bodies, locs)])
        J = torch.autograd.functional.jacobian(contact_pts, q0[0]).cpu().numpy()   # [nc, 3, nj]
        nc = len(bodies)
        A_tau = np.stack([Dm @ (J[i].T @ n_in[i]) for i in range(nc)], 1)           # [n_dof, nc]
        A_bal = n_in.T                                                              # [3, nc]
        keep = np.abs(A_tau).max(1) > 1e-6        # DoFs with no contact beyond them just rotate (to a limit): no equation
        A = np.r_[A_tau[keep], w_bal * A_bal]; bvec = np.r_[tau[keep], np.zeros(3)]
        f, res = nnls(A, bvec, maxiter=2000)
        pts = cp.cpu().numpy(); v = pts - c; r = np.linalg.norm(v - np.outer(v @ a, a), axis=1)
        palm_mask = np.array([b == ipalm for b in bodies])
        out[k] = [f.sum(), (f * r).sum(), f[~palm_mask].sum(), res / (np.linalg.norm(bvec) + 1e-9)]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("grasps"); ap.add_argument("--out", required=True)
    ap.add_argument("--axis", type=float, nargs=3, default=(0, 1, 0)); ap.add_argument("--center", type=float, nargs=3, default=(0, 0, 0))
    ar = ap.parse_args(); M = mechanics(ar.grasps, ar.axis, ar.center); np.savez(ar.out, M=M, names=np.array(["N", "T", "N_fing", "resid"]))
    print(ar.out, np.round(np.nanmedian(M, 0), 3))
