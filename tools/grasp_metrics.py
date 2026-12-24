"""Grasp metrics from the probed contacts (tools/probe_contacts.py) and their correlation with measured outcomes.

Drill mesh frame: chuck axis parallel to x through (y, z) = (0.078, 0.024); upright, so gravity is -y; the
handle runs along y. Motor reaction torque acts on the drill about +x (torque_sign +1 in the experiments).

Per-env metrics (median over the copies of a grasp):
  n_links        hand bodies carrying > 1 N normal force
  palm_frac      share of the total normal force on the palm
  thumb_opp      angle around the handle axis between the thumb contacts and the other fingers' contacts (180 = opposed)
  sectors        how many 45-degree sectors around the handle the contacts cover (wrap)
  span_y         spread of the contacts along the handle [m]
  lever          normal-force-weighted distance of the contacts from the chuck axis [m]
  tau_cap        max motor torque [N·m] the contacts can resist with their CURRENT normal forces as upper bounds
                 (friction cone mu = 1, 8-sided), while also supporting the weight (LP, full 6-D balance)
  tau_cap_unit   same with only the total normal force bounded to 1 N (grasp geometry alone) [N·m per N]
  effort_use     summed finger PD torque / summed finger torque limits while holding (1 = saturated)
  limit_margin   mean room left to close the flexion joints [rad]
  rot_pre        drill rotation already accumulated when probed [deg]
  tau_cap_unit_neg  tau_cap_unit for the reversed motor torque (-x)
  has_ff/mf/rf/lf/th/palm, n_fingers   which fingers carry > 1 N
  th_share       share of the normal force on the thumb
  height_y       force-weighted contact height along the handle (mesh y) [m]
  imb_f, imb_m   squeeze imbalance with EQUAL normal forces at the contacts (> 1 N): |sum n| / k and
                 |sum (p - com) x n| / k [m]  (0 = balanced)
  imb_meas       |sum F_i n_i| / sum F_i with the measured normal forces
  flex_mean      mean closing flexion of the hand joints at the probe [rad]

usage: python tools/grasp_metrics.py res_handle/contacts.npz [out.npz] [--no_outcomes]
"""
import sys
import numpy as np
import trimesh
from scipy.optimize import linprog
from scipy.stats import spearmanr
from scipy.spatial import cKDTree

R = __file__.rsplit("/tools/", 1)[0]
d = np.load(sys.argv[1], allow_pickle=True)
mesh = trimesh.load(f"{R}/assets/ycb/035_power_drill/google_16k/textured.obj", force="mesh")
com = mesh.center_mass
FTREE = cKDTree(mesh.triangles_center)  # nearest face (the 16k mesh is dense; no rtree needed)
MASS, G, MU = 0.895, 9.81, 1.0
AX_P = np.array([0.0, 0.078, 0.024]); AX = np.array([1.0, 0.0, 0.0])
v = mesh.vertices; hsel = (v[:, 1] > -0.04) & (v[:, 1] < 0.04) & (v[:, 0] > -0.04) & (v[:, 0] < 0.03)
HC = v[hsel][:, [0, 2]].mean(0)  # handle centre in the x-z plane
names = [str(n).replace("robot0_", "") for n in d["body_names"]]
thumb = np.array([n.startswith("th") for n in names]); palm = np.array([n == "palm" for n in names])
N = len(d["n_contacts"]); gi = d["grasp_idx"]


def tangent_basis(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1); return t1, np.cross(n, t1)


def capacity(P, Nin, fmax_each=None, unit=False, sign=1.0):
    """LP: maximise tau s.t. contact forces in friction cones balance gravity and a motor torque tau*x."""
    k = len(P)
    if k == 0:
        return 0.0
    E = []
    for n in Nin:
        t1, t2 = tangent_basis(n)
        E.append([n + MU * (np.cos(a) * t1 + np.sin(a) * t2) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)])
    E = np.array(E)  # [k, 8, 3] edge forces with unit normal component
    nv = k * 8 + 1  # lambdas + tau
    A = np.zeros((6, nv)); b = np.zeros(6)
    for i in range(k):
        for j in range(8):
            f = E[i, j]; A[:3, i * 8 + j] = f; A[3:, i * 8 + j] = np.cross(P[i] - com, f)
    b[:3] = [0, MASS * G, 0]       # contacts support the weight (gravity -y)
    A[3:, -1] = sign * AX          # + motor torque about (sign) x  ->  sum moments = 0
    if unit:
        Aub = np.zeros((1, nv)); Aub[0, :-1] = 1.0; bub = [1.0]; b[:3] = 0  # geometry only: pure torque per unit grip
    else:
        Aub = np.zeros((k, nv)); bub = fmax_each
        for i in range(k):
            Aub[i, i * 8:(i + 1) * 8] = 1.0
    res = linprog(-np.eye(nv)[-1], A_ub=Aub, b_ub=bub, A_eq=A, b_eq=b, bounds=[(0, None)] * (nv - 1) + [(0, None)],
                  method="highs")
    return float(res.x[-1]) if res.status == 0 else 0.0


rows = []
for e in range(N):
    m = d["force"][e] > 0
    P, F, Bd = d["points"][e][m].astype(float), d["force"][e][m].astype(float), d["body"][e][m]
    if len(P):
        _, tri = FTREE.query(P)
        Nin = -mesh.face_normals[tri]  # force on the drill points into it
    else:
        Nin = np.zeros((0, 3))
    tot = F.sum() + 1e-9
    bf = np.array([F[Bd == b].sum() for b in range(len(names))])
    th, fi = Bd >= 0, Bd >= 0
    th = np.array([thumb[b] for b in Bd], bool) if len(Bd) else np.zeros(0, bool)
    fi = ~th & ~np.array([palm[b] for b in Bd], bool) if len(Bd) else np.zeros(0, bool)
    if th.any() and fi.any():
        a1 = np.average(P[th][:, [0, 2]], 0, F[th]) - HC; a2 = np.average(P[fi][:, [0, 2]], 0, F[fi]) - HC
        opp = np.degrees(np.arccos(np.clip(a1 @ a2 / np.linalg.norm(a1) / np.linalg.norm(a2), -1, 1)))
    else:
        opp = 0.0
    ang = np.degrees(np.arctan2(P[:, 2] - HC[1], P[:, 0] - HC[0])) if len(P) else np.zeros(0)
    sectors = len(set(((ang[F > 1.0] + 180) // 45).astype(int))) if len(P) else 0
    lever = np.average(np.linalg.norm(np.cross(P - AX_P, AX), axis=1), weights=F) if len(P) else 0
    fing = d["fing"]; eff = np.abs(d["tau"][e][fing]).sum() / d["effort"][fing].sum()
    fl = d["flex"]; q = d["joint_pos"][e]; fm = fl != 0
    room = np.where(fl[fm] > 0, d["q_hi"][fm] - q[fm], q[fm] - d["q_lo"][fm])
    fg = {f: np.array([n.startswith(f) for n in names]) for f in ["ff", "mf", "rf", "lf", "th"]}
    has = {f"has_{f}": float(bf[m].sum() > 1.0) for f, m in fg.items()}; has["has_palm"] = float(bf[palm].sum() > 1.0)
    big = F > 1.0
    if big.sum() > 0:
        imb_f = float(np.linalg.norm(Nin[big].sum(0)) / big.sum())
        imb_m = float(np.linalg.norm(np.cross(P[big] - com, Nin[big]).sum(0)) / big.sum())
        imb_meas = float(np.linalg.norm((F[:, None] * Nin).sum(0)) / tot)
        height = float(np.average(P[:, 1], weights=F))
    else:
        imb_f = imb_m = imb_meas = np.nan; height = np.nan
    flex_mean = float((d["flex"][d["flex"] != 0] * d["joint_pos"][e][d["flex"] != 0]).mean())
    rows.append(dict(**has, n_fingers=sum(has[f"has_{f}"] for f in fg), th_share=bf[thumb].sum() / tot, height_y=height,
                     imb_f=imb_f, imb_m=imb_m, imb_meas=imb_meas, flex_mean=flex_mean,
                     tau_cap_unit_neg=capacity(P, Nin, unit=True, sign=-1.0),
                     n_links=int((bf > 1.0).sum()), palm_frac=bf[palm].sum() / tot, thumb_opp=opp, sectors=sectors,
                     span_y=float(np.ptp(P[F > 1.0][:, 1])) if (F > 1.0).sum() > 1 else 0.0, lever=lever,
                     tau_cap=capacity(P, Nin, F), tau_cap_unit=capacity(P, Nin, unit=True),
                     effort_use=eff, limit_margin=float(room.mean()), rot_pre=float(d["rot_err_deg"][e])))
keys = list(rows[0])
Gs = sorted(set(gi.tolist()))
Mg = {k: np.array([np.nanmedian([rows[e][k] for e in range(N) if gi[e] == g]) for g in Gs]) for k in keys}
held = np.array([np.all([(d["pos_err"][e] < 0.02) & (d["rot_err_deg"][e] < 10) for e in range(N) if gi[e] == g]) for g in Gs])
out_path = [a for a in sys.argv[2:] if not a.startswith("--")]
np.savez(out_path[0] if out_path else f"{R}/res_handle/grasp_metrics.npz", grasp=np.array(Gs), held_all_copies=held, **Mg)
if "--no_outcomes" in sys.argv:
    print(f"{len(Gs)} grasps, held in every copy: {held.sum()}; metric medians: " + ", ".join(f"{k} {np.nanmedian(Mg[k]):.3g}" for k in keys))
    sys.exit(0)


# ---------------- outcomes per grasp
def per_grasp(f, fn):
    o = np.load(f"{R}/res_rl/{f}.npz", allow_pickle=True); g = o["grasp_idx"]; ok = o["valid"]; val = fn(o)
    return np.array([np.nanmean(val[ok & (g == x)]) if (ok & (g == x)).any() else np.nan for x in Gs])


def first_fail(o):
    tp, tr = o["ts_pos_err"], o["ts_rot_err"]; bad = (tp >= 0.02) | (tr >= 10)
    return np.where(bad.any(1), bad.argmax(1), 10 ** 6)


def ramp_cap(o):
    ff = first_fail(o); c = np.full(len(ff), 3.0); c[ff < 60] = np.nan
    mid = (ff >= 60) & (ff < 10 ** 6); c[mid] = o["ts_tau"][mid, np.minimum(ff[mid] - 60, o["ts_tau"].shape[1] - 1)]
    return c


Y = {"static capacity (ramp)": per_grasp("ramp_zero", ramp_cap),
     "MLP capacity (ramp)": per_grasp("ramp_mlp", ramp_cap),
     "B2 success": per_grasp("sw1_zero", lambda o: o["success_strict"].astype(float)),
     "MLP success": per_grasp("sw1_mlp", lambda o: o["success_strict"].astype(float)),
     "Oracle success": per_grasp("sw1_oracle", lambda o: o["success_strict"].astype(float)),
     "MLP drop before motor": per_grasp("sw1_mlp", lambda o: (first_fail(o) < 60).astype(float))}
Y["MLP - B2"] = Y["MLP success"] - Y["B2 success"]
print(f"{len(Gs)} grasps; metric medians: " + ", ".join(f"{k} {np.nanmedian(Mg[k]):.3g}" for k in keys))
print("\nSpearman correlation (grasp level); * p < 0.05, ** p < 0.01")
print(f"{'metric':14s}" + "".join(f"{y[:14]:>16s}" for y in Y))
for k in keys:
    s = f"{k:14s}"
    for y, yy in Y.items():
        m = ~np.isnan(yy) & ~np.isnan(Mg[k])
        r, p = spearmanr(Mg[k][m], yy[m])
        s += f"{r:+13.2f}{'**' if p < 0.01 else '* ' if p < 0.05 else '  '} "
    print(s)
