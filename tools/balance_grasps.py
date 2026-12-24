"""Balanced squeeze targets for DGA-format grasps (run in the `dexonomy` env), as Dexonomy's squeeze pose.

For each grasp (contacts from tools/grasp_contacts.py, one per hand link, friction cone mu = 1 with 8 edges):
  LP  min  total normal force
      s.t. contact forces balance the drill: total force = +m g (mesh +y, supports the weight; --weightless: 0) and
           total moment about the centre of mass = 0;
           every finger contact pushes with at least f_min (tried 1.0, 0.5, 0.2 N, then 0 with >= 2 N in total);
           joint torques tau = sum J_i^T f_i within 0.8 x the Shadow Hand limits (palm/wrist contacts need none).
  joint target = grasp pose + tau / K  (K = finger stiffness of the IsaacLab controller x --k_scale), so that the PD
  pushes with these forces once the fingers rest on the drill.
J_i: MuJoCo menagerie Shadow Hand (identical kinematics to the DGA hand, checked), palm pose from the DGA model.
Approximation: the tendon-coupled distal joints J1/J2 are bounded separately.

usage: python tools/balance_grasps.py grasps/c/all_snap.npz grasps/c/all_snap_contacts.npz grasps/c/all_bal_target.npz
"""
import argparse, re, sys
import numpy as np
import mujoco
from scipy.optimize import linprog
import trimesh

R = __file__.rsplit("/tools/", 1)[0]; sys.path.insert(0, f"{R}/rl")
from common import SHADOW_EFFORT, STIFFNESS, DRILL_MASS
ap = argparse.ArgumentParser(); ap.add_argument("grasps"); ap.add_argument("contacts"); ap.add_argument("dst")
ap.add_argument("--weightless", action="store_true"); ap.add_argument("--k_scale", type=float, default=1.0)
args = ap.parse_args()
g = dict(np.load(args.grasps, allow_pickle=True)); C = np.load(args.contacts, allow_pickle=True)
mesh = trimesh.load(str(g["mesh"]), force="mesh"); com = mesh.center_mass
m = mujoco.MjModel.from_xml_path(f"{R}/third_party/Dexonomy/assets/hand/shadow/right.xml"); dat = mujoco.MjData(m)
mj = [m.joint(i).name.replace("rh_", "") for i in range(m.njnt)]
names = [str(n) for n in g["joint_names"]]
lim = np.array([next(v for k, v in SHADOW_EFFORT.items() if re.fullmatch(k, n)) for n in mj]) * 0.8
PALM_IN_MJ_ROOT = np.array([0.0, 0.0, 0.034]); MU, G = 1.0, 9.81
K = STIFFNESS * args.k_scale


def edges(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
    return np.array([n + MU * (np.cos(t) * t1 + np.sin(t) * t2) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)])


def solve(k):
    links = [l for l in str(C["link_names"][k]).split(";") if l]
    P, N = np.asarray(C["points"][k], float), np.asarray(C["normals"][k], float)
    if len(links) < 2:
        return None, "too few contacts"
    Rp, pp = C["palm_R"][k], C["palm_p"][k]
    Rh, ph = Rp, pp - Rp @ PALM_IN_MJ_ROOT
    q = g["qpos"][k]; dat.qpos[:] = [q[names.index(n)] for n in mj]; mujoco.mj_kinematics(m, dat); mujoco.mj_comPos(m, dat)
    n_c = len(links); W = np.zeros((6, 8 * n_c)); T = np.zeros((m.nv, 8 * n_c)); fing = np.zeros(n_c, bool)
    for i, ln in enumerate(links):
        E = edges(N[i]); W[:3, 8 * i:8 * i + 8] = E.T; W[3:, 8 * i:8 * i + 8] = np.cross(P[i] - com, E).T
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "rh_" + ln)
        if bid > 0 and m.body_dofnum[bid] + sum(m.body_dofnum[a] for a in ancestors(bid)) > 0:
            jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, dat, jp, None, Rh.T @ (P[i] - ph), bid)
            T[:, 8 * i:8 * i + 8] = jp.T @ (Rh.T @ E.T); fing[i] = True
    b = np.zeros(6); b[1] = 0.0 if args.weightless else DRILL_MASS * G
    nv = 8 * n_c; S = np.kron(np.eye(n_c), np.ones(8))          # S @ lam = normal force per contact
    for fmin in [1.0, 0.5, 0.2, 0.0]:
        Aub = [T, -T]; bub = [lim, lim]
        if fmin > 0:
            Aub.append(-S[fing]); bub.append(-fmin * np.ones(fing.sum()))
        else:
            Aub.append(-S[fing].sum(0, keepdims=True)); bub.append([-2.0])
        r = linprog(np.ones(nv), A_ub=np.vstack(Aub), b_ub=np.concatenate(bub), A_eq=W, b_eq=b, bounds=[(0, None)] * nv, method="highs")
        if r.status == 0:
            return T @ r.x, f"f_min {fmin}"
    return None, "infeasible"


def ancestors(b):
    out = []
    while m.body_parentid[b] > 0:
        b = m.body_parentid[b]; out.append(b)
    return out


tgt = g["qpos"].copy(); status = []
dq = np.zeros_like(tgt)
for k in range(len(tgt)):
    tau, st = solve(k); status.append(st)
    if tau is not None:
        for j, n in enumerate(mj):
            dq[k, names.index(n)] = tau[j] / K
tgt = tgt + dq
out = dict(g); out.update(qpos=tgt, bal_dq=dq, bal_status=np.array(status), bal_k=K, bal_weightless=args.weightless)
np.savez(args.dst, **out)
st = np.array(status); ok = np.array([s.startswith("f_min") for s in st])
print(f"{len(st)} grasps: balanced {ok.mean():.0%} (" + ", ".join(f"{s} {np.mean(st == s):.0%}" for s in sorted(set(st))) +
      f"); |dq| max median {np.degrees(np.median(np.abs(dq).max(1))):.2f} deg (K = {K:.0f}) -> {args.dst}")
