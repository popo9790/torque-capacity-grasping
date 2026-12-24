"""Mechanical torque capacity of a grasp (direction 1; hand-agnostic, uses each hand's own kinematics and motor limits).

Contacts: one representative contact per hand link (as tools/torque_capacity.py, the earlier DGA version: several points
on one link let opposing pads create free internal forces and an unbounded LP): the link's surface points within --tol of
the object (signed distance s > -tol, s > 0 inside), the deepest one, with the patch-averaged inward normal (SDF gradient).
Force at contact i: inside a friction pyramid (--edges, coefficient --mu) around that normal.
  sum_i f_i = -m g                           the contacts hold the tool's weight (0.895 kg; gravity along the object frame)
  sum_i (p_i - c) x f_i = -tau t             and cancel the applied torque tau about the torque axis t (object x, the chuck axis)
  |sum_i J_i[:, j] . f_i| <= tau_max_j       joint torques within each joint's limit (the hand base is fixed: no limit)
maximise tau for +t and -t (linear programs); capacity = min of the two (0 if the weight cannot be held).
Writes res_<dir>/cap_<arm>.npz (cap, cap_pos, cap_neg, n_contacts) for a grasp file.
usage (dga env): python tools/torque_capacity_hf.py <grasps.npz> <out.npz> [--mu 1.0] [--tol 0.0015]
"""
import argparse, os, re, sys
import numpy as np, torch
from scipy.optimize import linprog
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/rl"); sys.path.insert(0, f"{R}/tools")
from official_fk import OfficialFK
from sdf_grid import load_sdf
from handfree_features import GEOMS, chains
import common
ap = argparse.ArgumentParser(); ap.add_argument("grasps"); ap.add_argument("out")
ap.add_argument("--tip_cap", type=float, default=1.0, help="fingertip limit: the normal force on the last link of every finger (kinematic leaf) is at most this share of the total normal force (1 = off)")
ap.add_argument("--tip_mu", type=float, default=None, help="friction coefficient at fingertip contacts (default --mu)")
ap.add_argument("--squeeze_out", default="", help="write squeeze targets <prefix>_{pos,neg,bal}.npz: grasp pose + tau / K, tau = joint torques of the LP contact forces for +tau / -tau / their moment-free mix (as Dexonomy's squeeze pose)")
ap.add_argument("--sq_k_scale", type=float, default=0.05, help="K = finger stiffness x this (the torque test's --k_scale)")
ap.add_argument("--mu", type=float, default=1.0); ap.add_argument("--tol", type=float, default=0.0015); ap.add_argument("--per_body", type=int, default=4)
ap.add_argument("--multi", type=int, default=1, help="contact points per link (>1: farthest-point spread, only points whose normal "
                "is within --multi_angle of the link's mean contact normal, so pads on one link cannot oppose each other)")
ap.add_argument("--multi_angle", type=float, default=45.0)
ap.add_argument("--max_pts", type=int, default=0, help="surface points per link (0 = 1000 Shadow / 3000 others; earlier results: Shadow 300)"); ap.add_argument("--edges", type=int, default=8); ap.add_argument("--mass", type=float, default=common.DRILL_MASS)
ap.add_argument("--axis", type=float, nargs=3, default=(1.0, 0.0, 0.0)); ap.add_argument("--axis_key", default="", help="per-grasp torque axis: key of an [N, 3] array in the grasp file (overrides --axis; mixed-axis test, A8.57)"); ap.add_argument("--center", type=float, nargs=3, default=(0.0, 0.0, 0.0))
args = ap.parse_args(); dev = "cuda"
g = dict(np.load(args.grasps, allow_pickle=True)); N = len(g["qpos"]); names = [str(n) for n in g["joint_names"]]
hand = str(g["hand"]) if "hand" in g and str(g["hand"]) in GEOMS else "shadow"
fk = OfficialFK(dev, path=GEOMS[hand], max_pts_per_body=args.max_pts or (1000 if hand == "shadow" else 3000)); sdf = load_sdf(str(g["mesh"]), dev)   # Shadow 300 was under-sampled (error 17)
EFF = {"shadow": common.SHADOW_EFFORT, "allegro": {".*": common.ALLEGRO_EFFORT}, "leap": {".*": common.LEAP_EFFORT},
       "dex3": {".*": common.DEX3_EFFORT}, "mano": common.MANO_EFFORT}[hand]
_cid, _roots, _palm = chains(fk); _npts = np.bincount(fk.pt_body.cpu().numpy(), minlength=len(_cid))
_kids = {i: [j for j, p in enumerate(fk.parent) if p == i] for i in range(len(_cid))}; _desc = lambda i: sum(_npts[j] + _desc(j) for j in _kids[i])
LEAF = np.array([_cid[i] >= 0 and _npts[i] > 0 and _desc(i) == 0 for i in range(len(_cid))])   # last link of every finger
tmax = np.array([next((v for k, v in EFF.items() if re.search(k, j)), 1.0) for j in fk.joint_names])
# gravity in the object frame: the tool is placed with R_WD (world <- object); gravity is world -z
gdir = np.array(common.R_WD).T @ np.array([0.0, 0.0, -1.0]); W = args.mass * 9.81 * gdir
t_ax = np.asarray(args.axis, float); t_ax /= np.linalg.norm(t_ax); c0 = np.asarray(args.center, float)
q_all = torch.tensor(g["qpos"][:, [names.index(j) for j in fk.joint_names]], device=dev).float()
Tr = torch.eye(4, device=dev).repeat(N, 1, 1); Tr[:, :3, :3] = torch.tensor(g["hand_rot"], device=dev).float(); Tr[:, :3, 3] = torch.tensor(g["hand_pos"], device=dev).float()
ang = np.linspace(0, 2 * np.pi, args.edges, endpoint=False)


def fps(P, k):
    idx = [0]; d = np.linalg.norm(P - P[0], axis=1)
    for _ in range(min(k, len(P)) - 1):
        i = int(d.argmax()); idx.append(i); d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))
    return idx


def solve(Pc, Nc, Jc, sign, tipc=None):
    k = len(Pc); E = args.edges; D = []; tipc = np.zeros(k, bool) if tipc is None else tipc
    for n, tp in zip(Nc, tipc):
        t1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
        mu_ = args.tip_mu if (tp and args.tip_mu is not None) else args.mu
        D.append(np.stack([n + mu_ * (np.cos(a) * t1 + np.sin(a) * t2) for a in ang]))
    D = np.array(D)                                              # [k, E, 3]
    nv = k * E + 1                                               # lambdas, tau
    A_eq = np.zeros((6, nv)); b_eq = np.zeros(6)
    for i in range(k):
        for e in range(E):
            col = i * E + e; f = D[i, e]
            A_eq[:3, col] = f; A_eq[3:, col] = np.cross(Pc[i] - c0, f)
    b_eq[:3] = -W; A_eq[3:, -1] = sign * t_ax                       # moments of contacts + tau * t = 0
    A_ub = np.zeros((2 * Jc.shape[2], nv))
    for i in range(k):
        for e in range(E):
            jt = Jc[i].T @ D[i, e]                                   # joint torques per unit lambda [J]
            A_ub[:Jc.shape[2], i * E + e] = jt; A_ub[Jc.shape[2]:, i * E + e] = -jt
    b_ub = np.r_[tmax, tmax]
    if args.tip_cap < 1.0 and tipc.any():                          # sum_tip N <= tip_cap * sum_all N (N_i = sum_e lambda_ie)
        row = np.zeros(nv); row[:-1] = np.repeat(tipc.astype(float) - args.tip_cap, E); A_ub = np.r_[A_ub, row[None]]; b_ub = np.r_[b_ub, 0.0]
    cobj = np.zeros(nv); cobj[-1] = -1.0
    r = linprog(cobj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * (nv - 1) + [(0, 50)], method="highs")
    if r.status != 0:
        solve.last_F = None
        return 0.0, None
    F = np.einsum("ke,kec->kc", r.x[:-1].reshape(k, E), D)        # contact forces of the optimum [k, 3]
    solve.last_F = F
    return float(r.x[-1]), np.linalg.norm(F, axis=1)


cap_p, cap_n, nct = np.zeros(N), np.zeros(N), np.zeros(N, int)
gap_w, far_share, n_act = np.full(N, np.nan), np.full(N, np.nan), np.zeros(N, int)   # diagnostics of the limiting direction
tip_share = np.full(N, np.nan)
SQ = {k: np.zeros((N, len(fk.joint_names))) for k in ('pos', 'neg')}; SQ_ok = {k: np.zeros(N, bool) for k in ('pos', 'neg')}
lp_pos, lp_neg = np.zeros((N, len(fk.body_names))), np.zeros((N, len(fk.body_names)))
AX = np.asarray(g[args.axis_key], float) if args.axis_key else None
for i0 in range(N):
    q = q_all[i0:i0 + 1]; T0 = Tr[i0:i0 + 1]
    if AX is not None:
        t_ax = AX[i0] / np.linalg.norm(AX[i0])
    with torch.no_grad():
        Tb = fk.body_poses(T0, q); P, pb = fk.surface_points(Tb); s = sdf(P)
    m = (s[0] > -args.tol).cpu().numpy()
    if m.sum() < 2:
        continue
    Pn = P[0].cpu().numpy(); pbn = pb.cpu().numpy(); sn = s[0].cpu().numpy(); im = np.where(m)[0]
    pm = P[0, torch.tensor(im, device=dev)].detach().clone().requires_grad_(True)          # inward SDF gradient
    gs, = torch.autograd.grad(sdf(pm[None]).sum(), pm); nm = torch.nn.functional.normalize(gs, dim=-1).cpu().numpy()
    sel, Nc = [], []
    for b in np.unique(pbn[m]):
        kb = pbn[im] == b; ib = im[kb]; nb = nm[kb].mean(0); nb = nb / (np.linalg.norm(nb) + 1e-9)
        if args.multi <= 1:
            sel.append(ib[np.argmax(sn[ib])]); Nc.append(nb)                        # deepest point, patch-averaged normal
        else:                                                                      # one-sided spread of points, own normals
            ok_ = (nm[kb] @ nb) >= np.cos(np.radians(args.multi_angle)); ib2 = ib[ok_]; n2 = nm[kb][ok_]
            if len(ib2) == 0:
                continue
            j0 = int(np.argmax(sn[ib2])); pick = [j0]; dd = np.linalg.norm(Pn[ib2] - Pn[ib2[j0]], axis=1)
            for _ in range(min(args.multi, len(ib2)) - 1):
                j = int(dd.argmax()); pick.append(j); dd = np.minimum(dd, np.linalg.norm(Pn[ib2] - Pn[ib2[j]], axis=1))
            for j in pick:
                sel.append(ib2[j]); Nc.append(n2[j])
    if len(sel) < 2:
        continue
    sel = np.array(sel); Nc = np.array(Nc)
    loc = fk.pts[sel]; bsel = fk.pt_body[sel]

    def pos(qq):
        Tq = fk.body_poses(T0, qq[None])[0][bsel]; return (Tq[:, :3, :3] @ loc[..., None]).squeeze(-1) + Tq[:, :3, 3]
    Jc = torch.autograd.functional.jacobian(pos, q[0]).cpu().numpy()   # [k, 3, J]
    Pc = Pn[sel]; nct[i0] = len(sel)
    tipc = LEAF[bsel.cpu().numpy()]
    cap_p[i0], Fp = solve(Pc, Nc, Jc, 1.0, tipc); Fpv = solve.last_F
    cap_n[i0], Fn = solve(Pc, Nc, Jc, -1.0, tipc); Fnv = solve.last_F
    if args.squeeze_out:   # joint torques that push with the LP contact forces: tau = sum_i J_i^T F_i  (fk joint order)
        for nm_, Fv in (("pos", Fpv), ("neg", Fnv)):
            if Fv is not None:
                SQ[nm_][i0] = np.einsum("kcj,kc->j", Jc, Fv); SQ_ok[nm_][i0] = True
    Fm = Fp if cap_p[i0] <= cap_n[i0] else Fn
    bs = bsel.cpu().numpy()
    for arr, F_ in ((lp_pos, Fp), (lp_neg, Fn)):
        if F_ is not None:
            np.add.at(arr[i0], bs, F_)                                             # LP contact force per hand link [N]
    if Fm is not None and Fm.sum() > 0:
        gap = np.maximum(0.0, -sn[sel]); w = Fm / Fm.sum()
        tip_share[i0] = float(w[tipc].sum()); gap_w[i0] = float((w * gap).sum()); far_share[i0] = float(w[gap > 0.0005].sum()); n_act[i0] = int((w > 0.05).sum())
cap = np.minimum(cap_p, cap_n)
np.savez(args.out, cap=cap, cap_pos=cap_p, cap_neg=cap_n, n_contacts=nct, mu=args.mu, tol=args.tol, multi=args.multi,
         gap_w=gap_w, far_share=far_share, n_active=n_act, tip_share=tip_share, tip_cap=args.tip_cap, tip_mu=-1.0 if args.tip_mu is None else args.tip_mu, lp_link_pos=lp_pos, lp_link_neg=lp_neg, body_names=np.array(fk.body_names))
if args.squeeze_out:
    K = common.STIFFNESS * args.sq_k_scale; jn = list(fk.joint_names)
    tp_, tn_ = cap_p[:, None], cap_n[:, None]; wsum = np.maximum(tp_ + tn_, 1e-9)
    both = SQ_ok["pos"] & SQ_ok["neg"]
    # moment-free mix: (tau- F+ + tau+ F-) / (tau+ + tau-) -> the +tau and -tau moments cancel; supports the weight
    bal = np.where(both[:, None], (tn_ * SQ["pos"] + tp_ * SQ["neg"]) / wsum, np.where(SQ_ok["pos"][:, None], SQ["pos"], SQ["neg"]))
    if hand == "shadow":   # passive distal J0 is driven through the tendon by the J1 actuator: fold its torque into J1
        for k_ in ("pos", "neg"):
            SQ[k_] = SQ[k_].copy()
        for f_ in ("FF", "MF", "RF", "LF"):
            j1, j0 = jn.index(f"robot0_{f_}J1"), jn.index(f"robot0_{f_}J0")
            for A_ in (SQ["pos"], SQ["neg"], bal):
                A_[:, j1] += A_[:, j0]; A_[:, j0] = 0.0
    for k_, T_, ok_ in (("pos", SQ["pos"], SQ_ok["pos"]), ("neg", SQ["neg"], SQ_ok["neg"]), ("bal", bal, SQ_ok["pos"] | SQ_ok["neg"])):
        tq = g["qpos"].copy()
        for j, nme in enumerate(jn):
            tq[:, names.index(nme)] += np.where(ok_, T_[:, j] / K, 0.0)   # no LP solution: target = grasp pose (no squeeze)
        np.savez(f"{args.squeeze_out}_{k_}.npz", **{**g, "qpos": tq, "sq_ok": ok_, "sq_tau": T_, "sq_K": K})
    print(f"squeeze targets -> {args.squeeze_out}_{{pos,neg,bal}}.npz (LP solution for {np.mean(SQ_ok['pos'] | SQ_ok['neg']):.0%} of the grasps)")
print(f"{args.grasps}: {N} grasps, contacts median {np.median(nct):.0f}, capacity median {np.median(cap):.2f} N m (zero {np.mean(cap == 0):.0%})")
