"""Hand-agnostic power-wrap template synthesis for Dexonomy, with an optional axial-spread objective (Exp W templates; run in
`dexonomy`). No keypoint file is needed: each link's contact point is taken from its own collision geometry.

Bodies: the palm (name contains 'palm') and every finger-chain link with geometry (chains = subtrees of the palm's children).
Variables: joint angles q, a cylinder (axis direction a, point c) of radius --radius.
For body b, r_b = smallest radial distance of its surface points to the axis; its contact point = that point, normal = -radial.
  e = sum_b min((r_b - R)^2 / R^2, 1)                          bodies touch the cylinder surface (capped per body)
    + 100 * sum_points relu(R - r)^2 / R^2                     nothing penetrates the cylinder
    + 2 * relu(|mean radial unit vector of the contacts| - 0.3)  contacts surround the handle (no hand-specific opposition)
    + 100 * joint-limit violation + 1e5 * sum(hand self-penetration depth^2)
    [--span: - w_span * axial extent of the finger-chain contacts / mean chain length]  contacts spread along the handle
After optimisation, bodies within --touch of the surface are the template's contacts (written as hand-frame points + normals).
Two templates with identical settings except --span isolate the spread (W0 vs W).
usage: python tools/synth_span_template.py --hand mano --name 34_Wrap_W0 [--span 1.0] [--radius 0.02] [--restarts 24]
"""
import argparse, os
import numpy as np, mujoco, yaml
from scipy.optimize import minimize
R_ = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{R_}/third_party/Dexonomy/assets/hand"
XML = {"unitree_g1": "dex_3_1_r.xml"}
ap = argparse.ArgumentParser(); ap.add_argument("--hand", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--radius", type=float, default=0.02); ap.add_argument("--span", type=float, default=0.0)
ap.add_argument("--span_cap", type=float, default=0.11, help="axial spread rewarded up to this [m] (handle length 120 mm - 10 mm)")
ap.add_argument("--wrap_tol", type=float, default=0.25, help="max axial extent of one chain's own contacts / chain length (fingers curl AROUND the handle)")
ap.add_argument("--touch", type=float, default=0.002); ap.add_argument("--restarts", type=int, default=24); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
m = mujoco.MjModel.from_xml_path(f"{D}/{args.hand}/{XML.get(args.hand, 'right.xml')}"); d = mujoco.MjData(m)
names = [m.body(i).name for i in range(m.nbody)]
palm = [i for i, n in enumerate(names) if "palm" in n][0]
kids = {i: [j for j in range(m.nbody) if m.body_parentid[j] == i and j != i] for i in range(m.nbody)}
chain = {}
for k, r in enumerate(kids[palm]):
    st = [r]
    while st:
        b = st.pop(); chain[b] = k; st += kids[b]
rng = np.random.default_rng(args.seed)


def geom_points(g):
    """surface points of collision geom g in its own frame"""
    t, s = m.geom_type[g], m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        k = m.geom_dataid[g]; return m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
    u = rng.normal(size=(300, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return u * s[0]
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        z = rng.uniform(-s[1], s[1], (300, 1)); return u * s[0] + np.c_[np.zeros((300, 2)), z] * 1.0
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        ang = rng.uniform(0, 2 * np.pi, 300); z = rng.uniform(-s[1], s[1], 300); return np.c_[s[0] * np.cos(ang), s[0] * np.sin(ang), z]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        p = rng.uniform(-1, 1, (300, 3)); a = rng.integers(0, 3, 300); p[np.arange(300), a] = np.sign(p[np.arange(300), a]); return p * s
    return None


# collision geoms per body (contype / conaffinity != 0)
BODY_PTS = {}
for g in range(m.ngeom):
    b = m.geom_bodyid[g]
    if (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0) or (b != palm and b not in chain):
        continue
    P = geom_points(g)
    if P is None:
        continue
    BODY_PTS.setdefault(b, []).append((g, P))
BODIES = sorted(BODY_PTS)
lo, hi = m.jnt_range[:, 0].copy(), m.jnt_range[:, 1].copy(); lim = m.jnt_limited.astype(bool); lo[~lim], hi[~lim] = -np.pi, np.pi
qadr = m.jnt_qposadr


def self_pen(q):
    """hand self-penetration: sum of squared negative distances of the hand-hand contacts MuJoCo reports (its own
    exclusions, e.g. parent-child, apply), and the minimum distance [m]"""
    d.qpos[:] = 0; d.qpos[qadr] = q; mujoco.mj_fwdPosition(m, d)
    dist = np.array([d.contact[i].dist for i in range(d.ncon)])
    return (float(np.sum(np.minimum(dist, 0.0) ** 2)) if len(dist) else 0.0), (float(dist.min()) if len(dist) else 1.0)


def world_points(q):
    d.qpos[:] = 0; d.qpos[qadr] = q; mujoco.mj_kinematics(m, d)
    out = {}
    for b in BODIES:
        out[b] = np.concatenate([d.geom_xpos[g] + P @ d.geom_xmat[g].reshape(3, 3).T for g, P in BODY_PTS[b]])
    return out


# mean chain length (zero pose): chain root origin -> farthest point of the chain
W0 = world_points(np.clip(np.zeros(m.njnt), lo, hi)); roots = kids[palm]
LCH = np.mean([max(np.linalg.norm(W0[b] - d.xpos[r], axis=1).max() for b in BODIES if chain.get(b) == k) for k, r in enumerate(roots)
               if any(chain.get(b) == k for b in BODIES)])


def evaluate(x):
    q, a, c = x[:m.njnt], x[m.njnt:m.njnt + 3], x[m.njnt + 3:]
    a = a / (np.linalg.norm(a) + 1e-9); W = world_points(np.clip(q, lo, hi)); Rr = args.radius
    e, cps, us, chs = 0.0, [], [], []
    for b in BODIES:
        v = W[b] - c; rad = v - np.outer(v @ a, a); r = np.linalg.norm(rad, axis=1) + 1e-9; i = r.argmin()
        e += min((r[i] - Rr) ** 2 / Rr ** 2, 1.0) + 100 * np.sum(np.maximum(0, Rr - r) ** 2) / Rr ** 2   # touch (capped: a far link costs 1)
        cps.append(W[b][i]); us.append(rad[i] / r[i]); chs.append(b in chain)
    us, cps, chs = np.array(us), np.array(cps), np.array(chs); bch = np.array([chain.get(b, -1) for b in BODIES])
    e += 2.0 * max(0.0, np.linalg.norm(us.mean(0)) - 0.3)
    e += 100 * np.sum(np.maximum(0, lo - q) ** 2 + np.maximum(0, q - hi) ** 2)
    e += 1e5 * self_pen(np.clip(q, lo, hi))[0]           # no hand self-penetration (Dexonomy rejects any)
    axall = (cps - c) @ a; ax = axall[chs]; span_m = (ax.max() - ax.min()) if chs.sum() > 1 else 0.0
    for k in set(bch[chs]):            # wrap: each chain's own contacts stay at about one axial position
        mk = bch == k
        if mk.sum() > 1:
            e += 10 * max(0.0, np.ptp(axall[mk]) / LCH - args.wrap_tol) ** 2
    span = min(span_m, args.span_cap) / LCH
    return e - args.span * span, span_m / LCH, a, cps, us


best = None
for k in range(args.restarts):
    q0 = rng.uniform(lo + 0.2 * (hi - lo), lo + 0.7 * (hi - lo)); Wq = world_points(np.clip(q0, lo, hi))
    allp = np.concatenate(list(Wq.values())); x0 = np.r_[q0, rng.normal(size=3), allp.mean(0)]
    r = minimize(lambda x: evaluate(x)[0], x0, method="Powell", options=dict(maxiter=30000, xtol=1e-4, ftol=1e-7))
    if best is None or r.fun < best.fun:
        best = r
q = np.clip(best.x[:m.njnt], lo, hi); e, span, a, cps, us = evaluate(np.r_[q, best.x[m.njnt:]])
c = best.x[m.njnt + 3:]; W = world_points(q); contact = {}
for b, p, u in zip(BODIES, cps, us):
    v = p - c; r = np.linalg.norm(v - (v @ a) * a)
    if abs(r - args.radius) <= args.touch:
        contact[names[b]] = [[round(float(x), 6) for x in np.r_[p, -u]]]
axc = {names[b]: float((p - c) @ a) for b, p in zip(BODIES, cps) if names[b] in contact}
within = {}
for b in BODIES:
    if names[b] in contact and b in chain:
        within.setdefault(chain[b], []).append(axc[names[b]])
wt = {k: round(1000 * float(np.ptp(v))) for k, v in within.items() if len(v) > 1}
tc = [axc[n] for n in contact if names.index(n) in chain]
print(f"loss {best.fun:.3f}; axial spread of touching chain contacts {1000 * np.ptp(tc):.0f} mm ({np.ptp(tc) / LCH:.2f} x chain length {LCH * 1000:.0f} mm); "
      f"within-chain spreads (mm) {wt}; self-collision min distance {1000 * self_pen(q)[1]:.1f} mm; contacts {len(contact)} of {len(BODIES)} bodies: {sorted(contact)}")
qpos = np.zeros(m.nq); qpos[qadr] = q
anno = {"qpos": [round(float(x), 4) for x in qpos], "contact": contact}
out = f"{D}/{args.hand}/raw_anno/{args.name}.yaml"; yaml.safe_dump(anno, open(out, "w"), default_flow_style=None, sort_keys=False); print("wrote", out)
