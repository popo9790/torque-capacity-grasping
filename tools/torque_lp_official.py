"""Actuation-aware torque capacity and torque-resisting squeeze targets on the IsaacLab official hand (run in the `dga` env), for official-geometry grasps
(tools/refine_official.py output). As Dexonomy's squeeze pose, but with the simulated hand's own geometry and joints.

Contacts: every hand body whose collision surface is within --tol of the drill (or inside) -> one contact at the mean of
those points, normal = drill face normal (into the drill), friction cone mu = 1 (8 edges). Jacobians from the official FK
(rl/official_fk.py) by autograd.
LP  min total normal force  s.t.  contacts support the weight (mesh +y; --weightless: 0) with zero net moment about the
    centre of mass; every finger contact >= f_min (tried --f_min, half, then 0 with >= 2 N in total); actuator torques
    within 0.8 x limits. The passive distal J0 gets its torque through the tendon: actuator J1 supplies
    tau_J1 + (0.00805 / 0.00705) tau_J0.
Target: q + tau_act / K for the actuated joints (K = finger stiffness 400 x --k_scale), J0 = 1.142 J1 (tendon).

Adds (tools/torque_lp_official.py):
  capacity: max motor torque about +/- the torque axis that the contacts can resist while supporting the weight, with
            actuator torques within 0.8 x limits (J0 load through the tendon) and palm normal force <= finger normal force.
  targets:  squeeze targets whose contact forces support the weight AND resist a design torque s * T about the axis
            (T = min(--design_torque, 0.8 x capacity_s)), min total normal force; q_target = q + tau_act / K.
usage: python tools/torque_lp_official.py grasps/tq/orig_held.npz --out_prefix grasps/tq/orig_held --k_scale 0.05 --design_torque 1.0
"""
import argparse, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.optimize import linprog
from scipy.spatial import cKDTree

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(REPO, "rl"))
from official_fk import OfficialFK
from common import STIFFNESS, DRILL_MASS
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("--out_prefix", required=True)
ap.add_argument("--design_torque", type=float, default=1.0); ap.add_argument("--axis", type=float, nargs=3, default=(1.0, 0.0, 0.0))
ap.add_argument("--k_scale", type=float, default=0.05); ap.add_argument("--f_min", type=float, default=1.0)
ap.add_argument("--tol", type=float, default=0.0015); ap.add_argument("--weightless", action="store_true")
args = ap.parse_args()
dev = "cuda"; MU, G = 1.0, 9.81; K = STIFFNESS * args.k_scale; GEAR = 0.00805 / 0.00705
g = dict(np.load(args.src, allow_pickle=True)); N = len(g["qpos"])
mesh = trimesh.load(str(g["mesh"]), force="mesh"); com = mesh.center_mass; FT = cKDTree(mesh.triangles_center)
c = np.load(os.path.join(REPO, "assets", "drill_sdf_20.npz"))
SDF = torch.tensor(c["sdf"], device=dev)[None, None]; LO, HI = torch.tensor(c["lo"], device=dev).float(), torch.tensor(c["hi"], device=dev).float()


def sdf(p):
    u = (p - LO) / (HI - LO) * 2 - 1
    return F.grid_sample(SDF, u[..., [2, 1, 0]].reshape(1, -1, 1, 1, 3), align_corners=True, padding_mode="border").reshape(p.shape[:2])


fk = OfficialFK(dev, max_pts_per_body=400)
names = [str(n) for n in g["joint_names"]]; perm = [names.index(j) for j in fk.joint_names]; inv = [fk.joint_names.index(n) for n in names]
q = torch.tensor(g["qpos"][:, perm], device=dev).float()
Tr = torch.eye(4, device=dev).repeat(N, 1, 1); Tr[:, :3, :3] = torch.tensor(g["hand_rot"], device=dev).float(); Tr[:, :3, 3] = torch.tensor(g["hand_pos"], device=dev).float()
nb = len(fk.body_names); fixed = {"robot0_hand_mount", "robot0_forearm"}
EFF = {"robot0_WRJ1": 4.785, "robot0_WRJ0": 2.175, "J1$": 0.7245, "FFJ(3|2)": 0.9, "MFJ(3|2)": 0.9, "RFJ(3|2)": 0.9, "LFJ(4|3|2)": 0.9,
       "THJ4": 2.3722, "THJ3": 1.45, "THJ(2|1)": 0.99, "THJ0": 0.81}
lim = np.array([next((v for k, v in EFF.items() if re.search(k, j)), 0.0) for j in fk.joint_names])
for f in ["FF", "MF", "RF", "LF"]:
    lim[fk.joint_names.index(f"robot0_{f}J0")] = 0.0                     # passive (tendon)
act_lim = 0.8 * lim
TEN = [(fk.joint_names.index(f"robot0_{f}J1"), fk.joint_names.index(f"robot0_{f}J0")) for f in ["FF", "MF", "RF", "LF"]]
fing_joint = np.array(["WR" not in j for j in fk.joint_names])

# contact point per body (mean of the near collision points) and its Jacobian (autograd through the FK)
with torch.no_grad():
    P, pb = fk.surface_points(fk.body_poses(Tr, q)); s = sdf(P)
near = (s > -args.tol) & torch.tensor([fk.body_names[b] not in fixed for b in pb.tolist()], device=dev)[None]
onehot = F.one_hot(pb, nb).float()                                        # [P, nb]
cnt = near.float() @ onehot                                               # [N, nb]
qv = q.clone().requires_grad_(True)
Pq, _ = fk.surface_points(fk.body_poses(Tr, qv))
cp = torch.einsum("np,npk,pb->nbk", near.float(), Pq, onehot) / cnt.clamp(min=1)[..., None]   # [N, nb, 3]
J = torch.zeros(N, nb, 3, q.shape[1], device=dev)
for b in range(nb):
    if cnt[:, b].max() == 0:
        continue
    for k in range(3):
        gr, = torch.autograd.grad(cp[:, b, k].sum(), qv, retain_graph=True)
        J[:, b, k] = gr
cp = cp.detach().cpu().numpy(); J = J.cpu().numpy(); cnt = cnt.cpu().numpy()



def edges(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
    return np.array([n + MU * (np.cos(t) * t1 + np.sin(t) * t2) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)])


AX = np.asarray(args.axis, float); AX /= np.linalg.norm(AX)


def setup(k):
    bodies = [b for b in range(nb) if cnt[k, b] >= 2]
    if len(bodies) < 2:
        return None
    n_c = len(bodies); W = np.zeros((6, 8 * n_c)); T = np.zeros((len(fk.joint_names), 8 * n_c)); fing = np.zeros(n_c, bool)
    for i, b in enumerate(bodies):
        p = cp[k, b]; _, tri = FT.query(p); n = -mesh.face_normals[tri]
        E = edges(n); W[:3, 8 * i:8 * i + 8] = E.T; W[3:, 8 * i:8 * i + 8] = np.cross(p - com, E).T
        T[:, 8 * i:8 * i + 8] = J[k, b].T @ E.T; fing[i] = np.abs(J[k, b][:, fing_joint]).sum() > 1e-6
    A = T.copy()
    for i1, i0 in TEN:
        A[i1] += GEAR * A[i0]; A[i0] = 0
    S = np.kron(np.eye(n_c), np.ones(8))
    palm_row = (S[~fing].sum(0) - S[fing].sum(0))[None] if (~fing).any() else None   # palm normal <= finger normal
    return W, A, S, fing, palm_row


def lp(k, sign, tau_fix=None):
    """tau_fix None: maximise the resisted torque; else min total normal force resisting tau_fix (with weight)."""
    st = setup(k)
    if st is None:
        return None
    W, A, S, fing, palm_row = st; nv = W.shape[1]
    b6 = np.zeros(6); b6[1] = DRILL_MASS * G                       # contacts support the weight (mesh +y)
    Aub = [np.hstack([A, np.zeros((len(A), 1))]), np.hstack([-A, np.zeros((len(A), 1))])]; bub = [act_lim, act_lim]
    if palm_row is not None:
        Aub.append(np.hstack([palm_row, [[0.0]]])); bub.append([0.0])
    Aeq = np.hstack([W, np.zeros((6, 1))]); Aeq[3:, -1] = sign * AX   # contacts' moment + motor torque = 0
    if tau_fix is None:
        c = np.zeros(nv + 1); c[-1] = -1.0; bounds = [(0, None)] * nv + [(0, 20.0)]
    else:
        c = np.r_[np.ones(nv), 0.0]; bounds = [(0, None)] * nv + [(tau_fix, tau_fix)]
    r = linprog(c, A_ub=np.vstack(Aub), b_ub=np.concatenate(bub), A_eq=Aeq, b_eq=b6, bounds=bounds, method="highs")
    if r.status != 0:
        return None
    return r.x[-1], A @ r.x[:-1]


qn = q.cpu().numpy(); cap = np.zeros((N, 2)); tg = {1: qn.copy(), -1: qn.copy()}; ok = {1: np.zeros(N, bool), -1: np.zeros(N, bool)}
for k in range(N):
    for j, s_ in enumerate([1, -1]):
        r = lp(k, s_)
        cap[k, j] = r[0] if r is not None else 0.0
        if r is not None and cap[k, j] > 1e-4:
            r2 = lp(k, s_, tau_fix=min(args.design_torque, 0.8 * cap[k, j]))
            if r2 is not None:
                tg[s_][k] += np.where(lim > 0, r2[1] / K, 0.0); ok[s_][k] = True
        for i1, i0 in TEN:
            tg[s_][k, i0] = GEAR * tg[s_][k, i1]
np.savez(f"{args.out_prefix}_actcap.npz", cap_pos=cap[:, 0], cap_neg=cap[:, 1])
for s_, nm in [(1, "pos"), (-1, "neg")]:
    out = dict(g); out.update(qpos=tg[s_][:, inv], tq_target_ok=ok[s_], tq_sign=s_, tq_design=args.design_torque, tq_k=K)
    np.savez(f"{args.out_prefix}_tqtarget_{nm}.npz", **out)
print(f"{N} grasps: capacity +x median {np.median(cap[:, 0]):.2f} N m (zero {np.mean(cap[:, 0] == 0):.0%}), -x median {np.median(cap[:, 1]):.2f} "
      f"(zero {np.mean(cap[:, 1] == 0):.0%}); targets ok +x {ok[1].mean():.0%}, -x {ok[-1].mean():.0%}; "
      f"|dq| max median +x {np.degrees(np.median(np.abs(tg[1] - qn).max(1))):.1f} deg -> {args.out_prefix}_*", flush=True)
