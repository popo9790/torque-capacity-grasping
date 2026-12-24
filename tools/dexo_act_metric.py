"""Actuation-aware grasp metrics for the Dexonomy grasps (run in the `dexonomy` env), saved to res_dexo/metrics_act.npz
and picked up by tools/dexo_metrics.py.

Same contacts and friction cones as tools/dexo_metrics.py (mu = 1, 8 edges), plus the hand: the joint torque needed
for contact forces f_i is tau = sum_i J_i^T f_i (J_i: menagerie Shadow Hand point Jacobian at the grasp joint angles,
hand frame, palm fixed), bounded by the real Shadow Hand torque limits used in IsaacLab (rl/common.py SHADOW_EFFORT;
tendon-coupled J1/J2 each bounded by the J1/J2 limit - an approximation). Contacts are merged to one per
hand body (mean point and normal). Contacts on the palm need no joint torque, but the total palm
normal force is bounded by the total finger normal force (the palm can only press back as hard as the fingers press).
  act_weight     largest multiple of the drill weight the hand can support within its torque limits      [x weight]
  act_tau_pos/neg/both  largest motor torque about +x / -x (min of the two) while supporting the weight      [N·m]
  act_tau_unit_both     act_tau_both computed without the weight (torque only)                             [N·m]

usage: python tools/dexo_act_metric.py
"""
import json, re, sys
import numpy as np
import mujoco, trimesh
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from transforms3d.quaternions import quat2mat

R = __file__.rsplit("/tools/", 1)[0]; sys.path.insert(0, f"{R}/rl")
from common import SHADOW_EFFORT
D = f"{R}/third_party/Dexonomy"
mesh = trimesh.load(f"{R}/assets/ycb/035_power_drill/google_16k/textured.obj", force="mesh")
com = mesh.center_mass; FT = cKDTree(mesh.triangles_center)
MASS, G, MU, AX = 0.895, 9.81, 1.0, np.array([1.0, 0, 0])
c = np.array(json.load(open(f"{D}/assets/object/DGN_drill/processed_data/drill/info/normalisation.json"))["center"])
m = mujoco.MjModel.from_xml_path(f"{D}/assets/hand/shadow/right.xml"); dat = mujoco.MjData(m)
jn = [m.joint(i).name.replace("rh_", "") for i in range(m.njnt)]
lim = np.array([next(v for k, v in SHADOW_EFFORT.items() if re.fullmatch(k, n)) for n in jn])


def edges(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
    return np.array([n + MU * (np.cos(t) * t1 + np.sin(t) * t2) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)])


def grasp_lp(path):
    g = np.load(path, allow_pickle=True).item(); h = g["ho_c"]; x = np.asarray(g["grasp_qpos"]).reshape(-1)
    Rh = quat2mat(x[3:7]); dat.qpos[:] = x[7:]; mujoco.mj_kinematics(m, dat); mujoco.mj_comPos(m, dat)
    Pw0 = h["pos"].astype(float)                      # Dexonomy world (= drill frame - c)
    _, tri = FT.query(Pw0 + c); N0 = -mesh.face_normals[tri]
    # one contact per hand body (mean point, mean normal): several contacts on one rigid body could otherwise squeeze
    # the drill against each other with internal forces that cost no joint torque
    bodies = sorted(set(h["bn1"])); sel = [np.array([b == bb for b in h["bn1"]]) for bb in bodies]
    Pw = np.array([Pw0[q].mean(0) for q in sel]); Nin = np.array([N0[q].mean(0) for q in sel])
    Nin /= np.linalg.norm(Nin, axis=1, keepdims=True) + 1e-12; P = Pw + c; names = bodies
    k = len(P); W = np.zeros((6, 8 * k)); T = np.zeros((m.nv, 8 * k)); palm = np.zeros(8 * k)
    for i in range(k):
        E = edges(Nin[i])                              # forces on the drill, drill frame (= world rotation-wise)
        W[:3, 8 * i:8 * i + 8] = E.T; W[3:, 8 * i:8 * i + 8] = np.cross(P[i] - com, E).T
        b = m.body(names[i]).id; palm[8 * i:8 * i + 8] = 1.0 if jp_free(b) else -1.0
        jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, dat, jp, None, Rh.T @ (Pw[i] - x[:3]), b)
        T[:, 8 * i:8 * i + 8] = jp.T @ (Rh.T @ E.T)    # joint torque to push with these forces (hand frame)
    return W, T, palm


def jp_free(b):  # contact on a body that no joint moves (palm): needs no joint torque
    return m.body_dofnum[b] == 0 and m.body_parentid[b] == 0


def solve(W, T, palm, sign, weight):
    """variables [lam (8k), s]; maximise s.  weight=None: s = weight multiple (no motor torque);
    otherwise s = motor torque about sign*x with the weight supported."""
    n = W.shape[1]; A = np.zeros((6, n + 1)); A[:, :n] = W; b = np.zeros(6)
    if weight is None:
        A[1, -1] = -MASS * G                                         # contacts carry s * weight (+y on the drill)
    else:
        A[3:, -1] = sign * AX; b[1] = MASS * G if weight else 0.0
    # joint torques within limits; total palm normal force <= total finger normal force (each edge has unit normal part)
    Aub = np.vstack([np.hstack([T, np.zeros((len(T), 1))]), np.hstack([-T, np.zeros((len(T), 1))]), np.append(palm, 0.0)[None]])
    r = linprog(-np.eye(n + 1)[-1], A_ub=Aub, b_ub=np.concatenate([lim, lim, [0.0]]), A_eq=A, b_eq=b,
                bounds=[(0, None)] * n + [(0, 100.0)], method="highs")
    return float(r.x[-1]) if r.status == 0 else 0.0


out = {k: [] for k in ["act_weight", "act_tau_pos", "act_tau_neg", "act_tau_both", "act_tau_unit_both"]}
for s in ["dexoh", "dexof"]:
    for p in np.load(f"{R}/grasps/c/{s}_grasp_off.npz", allow_pickle=True)["path"]:
        W, T, pm = grasp_lp(str(p))
        tp, tn = solve(W, T, pm, 1, True), solve(W, T, pm, -1, True)
        out["act_weight"].append(solve(W, T, pm, 1, None)); out["act_tau_pos"].append(tp); out["act_tau_neg"].append(tn)
        out["act_tau_both"].append(min(tp, tn)); out["act_tau_unit_both"].append(min(solve(W, T, pm, 1, False), solve(W, T, pm, -1, False)))
out = {k: np.array(v) for k, v in out.items()}
np.savez(f"{R}/res_dexo/metrics_act.npz", **out)
for k, v in out.items():
    print(f"{k:18s} median {np.median(v):.3f}  p10 {np.percentile(v, 10):.3f}  p90 {np.percentile(v, 90):.3f}  zero {np.mean(v == 0):.0%}")
