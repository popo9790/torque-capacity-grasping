"""Can a grasp metric computed BEFORE simulation pick the Dexonomy grasps that hold the drill and resist the torque?

Metrics from each grasp's own hand-object contacts (Dexonomy ho_c at the grasp pose; normals from the drill mesh),
friction cone mu = 1 (8 edges), as tools/grasp_metrics.py:
  tau_unit_pos/neg/both  max motor torque about +x / -x (min of the two) per 1 N of total normal force, pure torque
                         (grasp geometry only)                                                     [N·m per N]
  tau_w20_both     max torque (min of +x, -x) while also supporting the drill weight, total normal force <= 20 N [N·m]
  weight_f         min total normal force needed to support the weight alone (lower = easier)        [N]
  ferrari_canny    Q1 / epsilon: radius of the largest origin-centred ball in the convex hull of the contact wrenches
                   (unit normal forces, torque / 0.1 m) - the generic force-closure quality
  n_contacts, n_bodies, has_palm   simple counts
  dexo_succ        Dexonomy's own MuJoCo evaluation (0.1 kg, squeeze, 6 directions)

Outcomes (IsaacLab clean test, res_dexo, per grasp median over copies): stage 1 = held the weight (both runs),
stage 2 = min(+x, -x) torque tolerance among stage-1 grasps, overall = min(+x, -x) tolerance with 0 for drops.

usage: python tools/dexo_metrics.py [--cond d0.0|sq]
"""
import json, os, sys
import numpy as np
import trimesh
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, cKDTree
from scipy.stats import spearmanr, mannwhitneyu

R = __file__.rsplit("/tools/", 1)[0]
mesh = trimesh.load(f"{R}/assets/ycb/035_power_drill/google_16k/textured.obj", force="mesh")
com = mesh.center_mass; FT = cKDTree(mesh.triangles_center)
MASS, G, MU, AX, LCHAR = 0.895, 9.81, 1.0, np.array([1.0, 0, 0]), 0.1
c = np.array(json.load(open(f"{R}/third_party/Dexonomy/assets/object/DGN_drill/processed_data/drill/info/normalisation.json"))["center"])
rng = np.random.default_rng(0)


def edges(Nin):
    E = []
    for n in Nin:
        a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
        t1 = np.cross(n, a); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
        E.append([n + MU * (np.cos(t) * t1 + np.sin(t) * t2) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)])
    return np.array(E)


def wrench_matrix(P, Nin):
    E = edges(Nin); k = len(P); W = np.zeros((6, k * 8))
    for i in range(k):
        for j in range(8):
            W[:3, i * 8 + j] = E[i, j]; W[3:, i * 8 + j] = np.cross(P[i] - com, E[i, j])
    return W


def lp_tau(W, sign, weight, fmax):
    """max tau s.t. W lam + [0, m g, 0 | sign tau x]... balance; sum lam (= total normal force) <= fmax."""
    nv = W.shape[1] + 1; A = np.zeros((6, nv)); A[:, :-1] = W; A[3:, -1] = sign * AX
    b = np.zeros(6); b[1] = MASS * G if weight else 0.0
    Aub = np.zeros((1, nv)); Aub[0, :-1] = 1.0
    r = linprog(-np.eye(nv)[-1], A_ub=Aub, b_ub=[fmax], A_eq=A, b_eq=b, bounds=[(0, None)] * nv, method="highs")
    return float(r.x[-1]) if r.status == 0 else 0.0


def weight_force(W):
    nv = W.shape[1]; b = np.zeros(6); b[1] = MASS * G
    r = linprog(np.ones(nv), A_eq=W, b_eq=b, bounds=[(0, None)] * nv, method="highs")
    return float(r.fun) if r.status == 0 else np.inf


def ferrari_canny(W):
    Ws = W.copy(); Ws[3:] /= LCHAR
    try:
        h = ConvexHull(Ws.T)
    except Exception:
        return 0.0
    d = -h.equations[:, -1]           # offsets: n . x + off <= 0 inside  ->  distance of origin to facet = -off
    return float(max(0.0, d.min()))


def metrics(path):
    g = np.load(path, allow_pickle=True).item(); h = g["ho_c"]
    P = h["pos"].astype(float) + c
    _, tri = FT.query(P); Nin = -mesh.face_normals[tri]
    W = wrench_matrix(P, Nin)
    tp, tn = lp_tau(W, 1, False, 1.0), lp_tau(W, -1, False, 1.0)
    wp, wn = lp_tau(W, 1, True, 20.0), lp_tau(W, -1, True, 20.0)
    return dict(tau_unit_pos=tp, tau_unit_neg=tn, tau_unit_both=min(tp, tn), tau_w20_both=min(wp, wn),
                weight_f=weight_force(W), ferrari_canny=ferrari_canny(W), n_contacts=len(P),
                n_bodies=len(set(h["bn1"])), has_palm=float(any("palm" in b for b in h["bn1"])))


def outcome(s, cond):
    tag = (s + "sq", "d0.0") if cond == "sq" else (s, cond)
    f = lambda sg: (lambda z: np.array([np.median(z["tolerance"][z["grasp_idx"] == i]) for i in range(z["grasp_idx"].max() + 1)]))(
        np.load(f"{R}/res_dexo/{tag[0]}_g_{sg}_{tag[1]}.npz"))
    p, n = f("pos"), f("neg")
    return (p > 0) & (n > 0), np.minimum(p, n)


cond = sys.argv[sys.argv.index("--cond") + 1] if "--cond" in sys.argv else "sq"
cache = f"{R}/res_dexo/metrics.npz"
M, held, tol, grp = {}, [], [], []
for s in ["dexoh", "dexof"]:
    gfile = np.load(f"{R}/grasps/c/{s}_grasp_off.npz", allow_pickle=True)
    if not os.path.exists(cache):
        rows = [metrics(p) for p in gfile["path"]]
        for k in rows[0]:
            M.setdefault(k, []).extend([r[k] for r in rows])
        M.setdefault("dexo_succ", []).extend(gfile["dexo_succ"].astype(float))
    h, t = outcome(s, cond); held += list(h); tol += list(t); grp += [s] * len(h)
if os.path.exists(cache):
    M = {k: v for k, v in np.load(cache).items()}
else:
    M = {k: np.array(v, float) for k, v in M.items()}; np.savez(cache, **M)
held, tol, grp = np.array(held), np.array(tol), np.array(grp)
if os.path.exists(f"{R}/res_dexo/metrics_act.npz"):  # actuation-aware metrics (tools/dexo_act_metric.py)
    M.update({k: v for k, v in np.load(f"{R}/res_dexo/metrics_act.npz").items()})
print(f"condition: {cond}; {len(held)} grasps (handle {np.sum(grp == 'dexoh')}, full {np.sum(grp == 'dexof')}); "
      f"stage 1 held {held.mean():.0%}")


def auc(x, y):  # P(metric of a held grasp > metric of a dropped grasp)
    a, b = x[y], x[~y]
    return mannwhitneyu(a, b).statistic / (len(a) * len(b)) if len(a) and len(b) else np.nan


for subset, msk in [("ALL (handle + full)", np.ones(len(held), bool)), ("handle only", grp == "dexoh")]:
    print(f"\n=== {subset}: metric vs outcome  (stage 1: AUC; stage 2 / overall: Spearman rho, * p<0.05 ** p<0.01)")
    print(f"{'metric':15s} {'stage1 AUC':>10s} {'stage2 rho':>11s} {'overall rho':>12s}   top-20% vs all: held / mean overall Nm")
    for k, v in M.items():
        x = v[msk]; hh = held[msk]; tt = tol[msk]; sign = -1 if k == "weight_f" else 1
        a = auc(sign * x, hh)
        r2, p2 = spearmanr(sign * x[hh], tt[hh]); r3, p3 = spearmanr(sign * x, tt)
        st = lambda p: "**" if p < 0.01 else "* " if p < 0.05 else "  "
        top = np.argsort(-sign * x + 1e-9 * rng.random(len(x)))[: max(1, len(x) // 5)]
        print(f"{k:15s} {a:10.2f} {r2:+9.2f}{st(p2)} {r3:+10.2f}{st(p3)}   {hh[top].mean():4.0%} / {tt[top].mean():.2f}  (all {hh.mean():.0%} / {tt.mean():.2f})")
    x = M["tau_unit_both"][msk]; tt = tol[msk]; k5 = max(1, len(x) // 5)
    top = np.argsort(-x)[:k5]
    bs = [tt[top][rng.integers(0, k5, k5)].mean() - tt[rng.choice(len(tt), k5, replace=False)].mean() for _ in range(5000)]
    print(f"  tau_unit_both top 20% - random 20%: {np.mean(bs):+.2f} Nm [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]")
