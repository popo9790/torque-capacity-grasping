"""Quasi-static upper bound on the drill reaction torque a grasp can resist (dga env).

For each grasp (contacts kept fixed, i.e. any controller that holds this posture):
    maximize tau
    s.t.  sum_i f_i                         = -m g            (force balance; gravity at the drill COM)
          sum_i (p_i - com) x f_i           = -tau * e_chuck   (moment balance; reaction torque about the chuck axis)
          f_i in a friction pyramid (mu, 8 edges) around the inward surface normal
          |sum_i J_i^T f_i|_j <= effort_j  for every hand joint j (Shadow Hand limits, as drill_test.py --effort_profile shadow)
Contacts: one representative contact per hand link (DGA surface points within --contact_mm outside / --pen_mm inside
the drill; the point nearest the surface, with the patch-averaged inward normal). Using every nearby point instead lets
penetrating finger pads produce opposing contacts on one link, i.e. free internal forces and an unbounded LP.
J_i from DGA's hand kinematics (autograd).
Frames: everything in the YCB mesh frame. drill_test.py places the drill upright (mesh +y = world up), so gravity is
-y in the mesh frame, and applies +tau about body +x (the chuck axis).

Usage: python tools/torque_capacity.py grasps/dga_handle_baseline.npz [--sim res_handle/base_close03.npz]
"""
import argparse, os, re, sys
import numpy as np, torch, trimesh
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("grasps")
ap.add_argument("--sim", default=None, help="drill_test.py result npz to compare with (max torque held per grasp)")
ap.add_argument("--mu", type=float, default=1.0)
ap.add_argument("--mass", type=float, default=0.895)
ap.add_argument("--contact_mm", type=float, default=5.0, help="max gap for a link to count as touching")
ap.add_argument("--pen_mm", type=float, default=5.0, help="ignore points deeper than this inside the drill")
ap.add_argument("--effort_scale", type=float, default=1.0)
ap.add_argument("--out", default=None)
args = ap.parse_args()
gpath = os.path.abspath(args.grasps); spath = os.path.abspath(args.sim) if args.sim else None

DGA_ROOT = os.path.join(HERE, "third_party", "DexGrasp-Anything")
sys.path.insert(0, DGA_ROOT); os.chdir(DGA_ROOT)
from utils.handmodel import get_handmodel
from utils.rot6d import rot_to_orthod6d

SHADOW_EFFORT = {"WRJ2": 4.785, "WRJ1": 2.175, "(FF|MF|RF|LF)J(2|1)": 0.7245, "(FF|MF|RF)J(4|3)": 0.9,
                 "LFJ(5|4|3)": 0.9, "THJ5": 2.3722, "THJ4": 1.45, "THJ(3|2)": 0.99, "THJ1": 0.81}

g = np.load(gpath, allow_pickle=True)
names = [str(n) for n in g["joint_names"]]
effort = np.array([next(v for k, v in SHADOW_EFFORT.items() if re.fullmatch(k, n)) for n in names]) * args.effort_scale

mesh = trimesh.load(os.path.join(HERE, "assets/ycb/035_power_drill/google_16k/textured.obj"), force="mesh")
com = mesh.center_mass if mesh.is_watertight else mesh.centroid
pq = trimesh.proximity.ProximityQuery(mesh)
w_grav = np.array([0.0, -9.81 * args.mass, 0.0])
e_chuck = np.array([1.0, 0.0, 0.0])

# friction pyramid edges around a unit normal n
def edges(n, k=8):
    t1 = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
    return np.stack([n + args.mu * (np.cos(a) * t1 + np.sin(a) * t2) for a in np.linspace(0, 2 * np.pi, k, endpoint=False)], 1)

K = len(g["qpos"]); dev = "cuda"
hm = get_handmodel(batch_size=1, device=dev)
LINK_SLICES, _o = [], 0  # get_surface_points concatenates links in this order, skipping the forearm
for _ln, _pts in hm.surface_points.items():
    if _ln == "forearm":
        continue
    LINK_SLICES.append((_ln, slice(_o, _o + _pts.shape[1]))); _o += _pts.shape[1]
res = []
for k in range(K):
    base = torch.cat([torch.tensor(g["hand_pos"][k], device=dev).float(),
                      rot_to_orthod6d(torch.tensor(g["hand_rot"][k:k + 1], device=dev).float())[0]])
    qj = torch.tensor(g["qpos"][k], device=dev).float()
    pts = hm.get_surface_points(q=torch.cat([base, qj]).unsqueeze(0))[0].detach().cpu().numpy()
    cp, dist, tri = pq.on_surface(pts)
    sd = pq.signed_distance(pts)  # >0 inside
    near = (sd > -args.contact_mm / 1000) & (sd < args.pen_mm / 1000)
    idx, n_in, P, used = [], [], [], []
    for li, (lname, sl) in enumerate(LINK_SLICES):
        m = np.where(near[sl])[0] + sl.start
        if len(m) == 0:
            continue
        best = m[np.argmin(np.abs(sd[m]))]
        nrm = -mesh.face_normals[tri[m]].mean(0)
        if np.linalg.norm(nrm) < 0.3:  # link touches faces pointing every way (e.g. wraps an edge): use nearest face
            nrm = -mesh.face_normals[tri[best]]
        idx.append(best); n_in.append(nrm / np.linalg.norm(nrm)); P.append(cp[best]); used.append(lname)
    if len(idx) == 0:
        res.append((k, 0, np.nan, np.nan, np.nan)); continue
    idx = np.array(idx); n_in = np.array(n_in); P = np.array(P)
    f_sel = lambda q: hm.get_surface_points(q=torch.cat([base, q]).unsqueeze(0))[0][idx]
    J = torch.autograd.functional.jacobian(f_sel, qj).cpu().numpy()  # [n,3,24]
    E = [edges(n) for n in n_in]  # each [3,8]
    nv = 8 * len(idx)
    # variables: [lambda (nv), tau]
    Aeq = np.zeros((6, nv + 1)); beq = np.zeros(6)
    Ajt = np.zeros((24, nv))
    for i, (p, Ei) in enumerate(zip(P, E)):
        sl = slice(8 * i, 8 * i + 8)
        Aeq[:3, sl] = Ei
        Aeq[3:, sl] = np.cross(p - com, Ei.T).T
        Ajt[:, sl] = J[i].T @ Ei
    beq[:3] = -w_grav
    Aeq[3:, -1] = e_chuck            # moment balance: sum r x f + tau e = 0 (gravity at COM has no moment)
    Aub = np.vstack([np.hstack([Ajt, np.zeros((24, 1))]), np.hstack([-Ajt, np.zeros((24, 1))])])
    bub = np.concatenate([effort, effort])
    c = np.zeros(nv + 1); c[-1] = -1  # maximize tau
    bounds = [(0, None)] * nv + [(None, None)]
    lp = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    tau_max = lp.x[-1] if lp.status == 0 else np.nan
    # same for the opposite torque direction
    c2 = c.copy(); c2[-1] = 1
    lp2 = linprog(c2, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    tau_min = lp2.x[-1] if lp2.status == 0 else np.nan
    # gravity only (tau = 0): smallest worst-joint load fraction
    nv1 = nv + 1
    c3 = np.zeros(nv1 + 1); c3[-1] = 1  # minimize s, with |Ajt l| <= s * effort
    Aeq3 = np.hstack([Aeq[:, :nv], np.zeros((6, 2))]);
    Aub3 = np.vstack([np.hstack([Ajt, np.zeros((24, 1)), -effort[:, None]]), np.hstack([-Ajt, np.zeros((24, 1)), -effort[:, None]])])
    lp3 = linprog(c3, A_ub=Aub3, b_ub=np.zeros(48), A_eq=Aeq3, b_eq=beq, bounds=[(0, None)] * nv + [(0, 0), (0, None)], method="highs")
    load0 = lp3.x[-1] if lp3.status == 0 else np.nan
    res.append((k, len(idx), tau_max, tau_min, load0))
    print(f"grasp {k:3d}: {len(idx):2d} links touching | max +tau {tau_max:6.3f} Nm | max -tau {-tau_min if tau_min==tau_min else np.nan:6.3f} Nm "
          f"| gravity-only worst joint load {100*load0 if load0==load0 else np.nan:5.1f}% | {','.join(u.replace('distal','D').replace('middle','M').replace('proximal','P') for u in used)}", flush=True)

r = np.array([(a, b, c_, d, e) for a, b, c_, d, e in res], dtype=float)
tp = r[:, 2]
print(f"\n+tau capacity: median {np.nanmedian(tp):.3f} Nm, min {np.nanmin(tp):.3f}, max {np.nanmax(tp):.3f}, "
      f"cannot even hold the weight: {int(np.isnan(tp).sum())}/{K}")
if spath:
    s = np.load(spath); taus = np.unique(s["torque"]); T = len(taus)
    ok = s["success_motor"].reshape(-1, T)
    held = np.array([max([taus[j] for j in range(T) if ok[i, j]], default=-1) for i in range(len(ok))])
    print("\n grasp | capacity (LP) | max tau held in sim")
    for i in range(len(held)):
        print(f"  {i:3d}  |   {tp[i]:6.3f}      |   {held[i]:g}" if held[i] >= 0 else f"  {i:3d}  |   {tp[i]:6.3f}      |   (not held at 0)")
    m = (held >= 0) & ~np.isnan(tp)
    if m.sum() > 2:
        from scipy.stats import spearmanr
        print("Spearman(capacity, sim max held):", np.round(spearmanr(tp[m], held[m]).correlation, 2))
if args.out:
    np.save(os.path.abspath(os.path.join(HERE, args.out)), r)
