"""Rotational stiffness of an official-hand grasp about the motor-torque axis (run in the `dga` env).

The torque test applies a pure moment about the chuck axis (mesh x), perpendicular to the handle: the tool TILTS in the
hand, and with compliant fingers (joint stiffness K = 400 x 0.05 = 20 N m / rad) a grasp fails when the tool has
rotated 10 deg, so torque capacity ~ rotational stiffness about that axis (Cutkosky & Kao 1989, grasp compliance).
Model (quasi-static, small rotation, contacts stick):
  per finger chain c with contacts i (one per touching body: mean collision point within --tol, SDF normal):
     compliance of the contact displacements  C_c = J_c K^-1 J_c^T + I / k_contact   (J_c: contact Jacobian w.r.t. the
     chain's DoFs, distal pair J1/J0 as one tendon DoF; K = joint stiffness; k_contact = contact / skin stiffness)
     "normal" variant: only the normal displacement components (contacts that only push)
  palm contacts: wrist held stiff -> normal stiffness k_palm
  object stiffness  K_obj (6x6) = sum_c G_c C_c^-1 G_c^T  (+ palm), G maps object twist -> contact displacement
  stiffness against a pure moment about e:  S = e^T (K_rr - K_rt K_tt^-1 K_tr) e   (the object picks its own centre)
Physical reading: a contact at distance d from the joints that move it has stiffness ~ K / d^2 (proximal >> fingertip)
and resists the tilt with lever arm |e x r|: contacts on opposite sides of the handle and far apart along it (thumb vs
ring / little finger) give large S.
usage: python tools/grasp_stiffness.py grasps.npz [--axis 1 0 0] --out stiff.npz
"""
import argparse, os, sys
import numpy as np, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(REPO, "rl")); sys.path.insert(0, os.path.join(REPO, "tools"))
from official_fk import OfficialFK
from sdf_grid import load_sdf
RATIO = 0.00805 / 0.00705


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def stiffness(path, axis=(1, 0, 0), tol=0.0015, Kj=20.0, k_contact=3000.0, k_palm=3000.0, dev="cuda", fk=None):
    g = dict(np.load(path, allow_pickle=True)); N = len(g["qpos"]); names = [str(n) for n in g["joint_names"]]
    fk = fk or OfficialFK(dev, max_pts_per_body=300); sdf = load_sdf(str(g["mesh"]), dev)
    jn = fk.joint_names; bn = [b.replace("robot0_", "") for b in fk.body_names]; nb = len(bn)
    palm = bn.index("palm"); kids = {i: [j for j, p in enumerate(fk.parent) if p == i] for i in range(nb)}
    chain = np.full(nb, -1); roots = []
    for r in kids[palm]:
        st = [r]; c = len(roots); roots.append(r)
        while st:
            b = st.pop(); chain[b] = c; st += kids[b]
    # generalized DoFs per chain: columns over fk joints (finger distal J1/J0 merged into one tendon DoF)
    dof_cols = {}
    for c, r in enumerate(roots):
        js = sorted({fk.jidx[b] for b in range(nb) if chain[b] == c and fk.jidx[b] >= 0})
        cols = []
        for j in js:
            n = jn[j]
            if n.endswith("J0") and not n.startswith("robot0_TH"):
                continue
            v = np.zeros(len(jn)); v[j] = 1.0
            if n.endswith("J1") and not n.startswith("robot0_TH"):
                v[jn.index(n[:-1] + "0")] = RATIO
            cols.append(v)
        dof_cols[c] = np.stack(cols, 1)              # [nj, ndof_c]
    e = np.asarray(axis, float); e /= np.linalg.norm(e)
    q_all = torch.tensor(g["qpos"][:, [names.index(j) for j in jn]], device=dev).float()
    out = np.full((N, 3), np.nan)
    for k in range(N):
        Tr = torch.eye(4, device=dev); Tr[:3, :3] = torch.tensor(g["hand_rot"][k], device=dev).float(); Tr[:3, 3] = torch.tensor(g["hand_pos"][k], device=dev).float()
        q0 = q_all[k]
        with torch.no_grad():
            Tb0 = fk.body_poses(Tr[None], q0[None]); P, pb = fk.surface_points(Tb0); s = sdf(P)[0]
        P, Tb0 = P[0], Tb0[0]; m = s > -tol
        if not m.any():
            continue
        bodies = sorted(set(pb[m].tolist())); cps, locs = [], []
        for b in bodies:
            pw = P[m & (pb == b)].mean(0); cps.append(pw)
            locs.append((torch.linalg.inv(Tb0[b]) @ torch.cat([pw, torch.ones(1, device=dev)]))[:3])
        cp = torch.stack(cps); eps = 1e-3
        grad = torch.stack([(sdf((cp + eps * torch.eye(3, device=dev)[i])[None])[0] - sdf((cp - eps * torch.eye(3, device=dev)[i])[None])[0]) / (2 * eps) for i in range(3)], -1)
        n_in = torch.nn.functional.normalize(grad, dim=-1).cpu().numpy()

        def pts(q):
            Tb = fk.body_poses(Tr[None], q[None])[0]
            return torch.stack([(Tb[b] @ torch.cat([l, torch.ones(1, device=dev)]))[:3] for b, l in zip(bodies, locs)])
        J = torch.autograd.functional.jacobian(pts, q0).cpu().numpy()        # [nc, 3, nj]
        pc = cp.cpu().numpy(); ctr = pc.mean(0)
        Kn, Kf = np.zeros((6, 6)), np.zeros((6, 6))
        for c in set(chain[b] for b in bodies):
            idx = [i for i, b in enumerate(bodies) if chain[b] == c]       # c = -1: palm / wrist (held stiff by the wrist)
            # G^T: object twist (w, v) about ctr -> contact displacement  d_i = v + w x r_i = v - [r_i]x w
            Gt = np.concatenate([np.c_[-skew(pc[i] - ctr), np.eye(3)] for i in idx])            # [3m, 6]
            Nm = np.zeros((len(idx), 3 * len(idx)))
            for a, i in enumerate(idx):
                Nm[a, 3 * a:3 * a + 3] = n_in[i]
            if c >= 0:
                Jc = np.concatenate([J[i] @ dof_cols[c] for i in idx])                        # [3m, ndof]
                Cf = Jc @ Jc.T / Kj + np.eye(3 * len(idx)) / k_contact
                Cn = Nm @ Cf @ Nm.T
            else:
                Cf = np.eye(3 * len(idx)) / k_palm; Cn = Nm @ Cf @ Nm.T
            Kf += Gt.T @ np.linalg.inv(Cf) @ Gt
            Gn = Nm @ Gt; Kn += Gn.T @ np.linalg.inv(Cn) @ Gn
        res = []
        for Ko in (Kn, Kf):
            Krr, Krt, Ktt = Ko[:3, :3], Ko[:3, 3:], Ko[3:, 3:]
            Ks = Krr - Krt @ np.linalg.pinv(Ktt) @ Krt.T; res.append(float(e @ Ks @ e))
        out[k] = [res[0], res[1], len(bodies)]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("grasps"); ap.add_argument("--out", required=True)
    ap.add_argument("--axis", type=float, nargs=3, default=(1, 0, 0)); a = ap.parse_args()
    S = stiffness(a.grasps, a.axis); np.savez(a.out, S=S, names=np.array(["S_normal", "S_full", "n_contacts"]))
    print(a.out, np.round(np.nanmedian(S, 0), 3))
