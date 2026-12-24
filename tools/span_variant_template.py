"""Spread variants of an existing (feasible) Dexonomy wrap template (Exp W templates; run in `dexonomy`).
Starts from the source annotation's joint angles and keeps its contact points (keypoint-indexed or explicit); re-optimises the
joint angles q and a cylinder (axis a, point c, radius --radius) with
  e = sum_i (r_i - R)^2 / R^2 + 0.5 sum_i (1 + n_i . u_i)        contacts on the cylinder, normals at the axis (as the source)
    + 2 relu(|mean radial unit vector| - 0.3)                      contacts surround the handle
    + 10 sum_chains relu(own axial extent / L - wrap_tol)^2        each finger curls around the handle
    + 1e5 sum hand self-penetration^2 + 100 joint-limit violation
    [--span w: - w * min(axial extent of the finger-chain contacts, span_cap) / L]   contacts spread along the handle
W0 (--span 0) and W (--span > 0) go through the same procedure from the same start, so they differ only by the spread term.
usage: python tools/span_variant_template.py --hand mano --src 1_Large_Diameter --name 36_LD_W0 [--span 1.0]
"""
import argparse, os
import numpy as np, mujoco, yaml
from scipy.optimize import minimize
R_ = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{R_}/third_party/Dexonomy/assets/hand"
XML = {"unitree_g1": "dex_3_1_r.xml"}
ap = argparse.ArgumentParser(); ap.add_argument("--hand", required=True); ap.add_argument("--src", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--radius", type=float, default=0.02); ap.add_argument("--span", type=float, default=0.0); ap.add_argument("--span_cap", type=float, default=0.11)
ap.add_argument("--wrap_tol", type=float, default=0.25); ap.add_argument("--restarts", type=int, default=4); args = ap.parse_args()
m = mujoco.MjModel.from_xml_path(f"{D}/{args.hand}/{XML.get(args.hand, 'right.xml')}"); d = mujoco.MjData(m)
src = yaml.safe_load(open(f"{D}/{args.hand}/raw_anno/{args.src}.yaml")); q_src = np.array(src["qpos"], float)
kp = yaml.safe_load(open(f"{D}/{args.hand}/keypoint.yaml")) if os.path.exists(f"{D}/{args.hand}/keypoint.yaml") else {}
names = [m.body(i).name for i in range(m.nbody)]
palm = [i for i, n in enumerate(names) if "palm" in n][0]
kids = {i: [j for j in range(m.nbody) if m.body_parentid[j] == i and j != i] for i in range(m.nbody)}
chain = {}
for k, r in enumerate(kids[palm]):
    st = [r]
    while st:
        b = st.pop(); chain[b] = k; st += kids[b]
qadr = m.jnt_qposadr; lo, hi = m.jnt_range[:, 0].copy(), m.jnt_range[:, 1].copy()


def fk(q):
    d.qpos[:] = 0; d.qpos[qadr] = q; mujoco.mj_kinematics(m, d)


def resolve(b, v):
    while isinstance(kp.get(b), str):
        b = kp[b]
    return np.array(kp[b][v], float)


# contacts in body frames
fk(q_src[qadr] if len(q_src) == m.nq else q_src)
C = []
for b, v in src["contact"].items():
    vs = v if isinstance(v, list) and len(v) and isinstance(v[0], list) else [v]
    for vv in vs:
        bi = m.body(b).id; Rm = d.xmat[bi].reshape(3, 3)
        if isinstance(vv, list):          # explicit hand-frame point + normal -> body frame
            p = Rm.T @ (np.array(vv[:3]) - d.xpos[bi]); n = Rm.T @ np.array(vv[3:]); C.append((b, bi, np.r_[p, n], vv))
        else:
            C.append((b, bi, resolve(b, vv), vv))
CH = np.array([chain.get(bi, -1) for _, bi, _, _ in C])
LCH = 0.08


def pts(q):
    fk(q); P, N = [], []
    for _, bi, k, _ in C:
        Rm = d.xmat[bi].reshape(3, 3); P.append(Rm @ k[:3] + d.xpos[bi]); N.append(Rm @ k[3:])
    return np.array(P), np.array(N)


def selfpen(q):
    d.qpos[:] = 0; d.qpos[qadr] = q; mujoco.mj_fwdPosition(m, d)
    dist = np.array([d.contact[i].dist for i in range(d.ncon)])
    return (float(np.sum(np.minimum(dist, 0) ** 2)) if len(dist) else 0.0), (float(dist.min()) if len(dist) else 1.0)


def terms(x):
    q, a, c = x[:m.njnt], x[m.njnt:m.njnt + 3], x[m.njnt + 3:]; a = a / (np.linalg.norm(a) + 1e-9); qc = np.clip(q, lo, hi)
    P, N = pts(qc); v = P - c; rad = v - np.outer(v @ a, a); r = np.linalg.norm(rad, axis=1) + 1e-9; u = rad / r[:, None]
    e = np.sum((r - args.radius) ** 2) / args.radius ** 2 + 0.5 * np.sum(1 + np.sum(N * u, 1)) + 2 * max(0.0, np.linalg.norm(u.mean(0)) - 0.3)
    ax = v @ a
    for k in set(CH[CH >= 0]):
        mk = CH == k
        if mk.sum() > 1:
            e += 10 * max(0.0, np.ptp(ax[mk]) / LCH - args.wrap_tol) ** 2
    e += 1e5 * selfpen(qc)[0] + 100 * np.sum(np.maximum(0, lo - q) ** 2 + np.maximum(0, q - hi) ** 2)
    span = np.ptp(ax[CH >= 0]) if (CH >= 0).sum() > 1 else 0.0
    e += 10 * max(0.0, span - args.span_cap) ** 2 / LCH ** 2        # the contacts must fit on the handle
    return e - args.span * min(span, args.span_cap) / LCH, e, span, r, a, c


# initial cylinder: fit to the source contacts with q fixed
q0 = q_src[qadr] if len(q_src) == m.nq else q_src
P0, N0 = pts(q0); c0 = P0.mean(0) - args.radius * (-N0).mean(0); a0 = np.linalg.svd(P0 - P0.mean(0))[2][0]
best = None; rng = np.random.default_rng(0)
for k in range(args.restarts):
    x0 = np.r_[q0 + (0 if k == 0 else rng.normal(0, 0.05, m.njnt)), a0, c0]
    res = minimize(lambda x: terms(x)[0], x0, method="Powell", options=dict(maxiter=40000, xtol=1e-5, ftol=1e-8))
    if best is None or res.fun < best.fun:
        best = res
_, e, span, r, a, c = terms(best.x); q = np.clip(best.x[:m.njnt], lo, hi)
_, e0, span0, r0, _, _ = terms(np.r_[q0, a0, c0])
print(f"source {args.src}: spread {span0 * 1000:.0f} mm | {args.name}: spread {span * 1000:.0f} mm, fit loss {e:.3f}, contact radius error max "
      f"{1000 * np.abs(r - args.radius).max():.1f} mm, self-collision min {1000 * selfpen(q)[1]:.1f} mm, max joint change {np.degrees(np.abs(q - q0).max()):.0f} deg")
qpos = q_src.copy()
if len(q_src) == m.nq:
    qpos[qadr] = q
else:
    qpos = q
Pn, Nn = pts(q); contact = {}; i = 0       # explicit hand-frame contacts move with the new joint angles; keypoint indices stay
for bname, v in src["contact"].items():
    vs = v if isinstance(v, list) and len(v) and isinstance(v[0], list) else [v]; new = []
    for vv in vs:
        new.append([round(float(x), 6) for x in np.r_[Pn[i], Nn[i]]] if isinstance(vv, list) else vv); i += 1
    contact[bname] = new if (isinstance(v, list) and len(v) and isinstance(v[0], list)) else new[0]
anno = {"qpos": [round(float(x), 4) for x in qpos], "contact": contact}
out = f"{D}/{args.hand}/raw_anno/{args.name}.yaml"; yaml.safe_dump(anno, open(out, "w"), default_flow_style=None, sort_keys=False); print("wrote", out)
