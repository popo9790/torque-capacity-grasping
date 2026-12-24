"""Synthesise a power-wrap annotation (Dexonomy raw_anno yaml) for any Dexonomy hand by optimisation (run in `dexonomy`).

The structure is specified, the joint angles are solved: given contact bodies (keypoint 0 of each, from the hand's
keypoint.yaml, contact normal pointing out of the hand), find joint angles q and a cylinder (axis direction a, point c)
such that every contact point lies on the cylinder surface (radius --radius) with its normal pointing at the axis, the
thumb contacts lie on the opposite side of the axis from the finger contacts, and q stays inside the joint limits.
  loss = sum_i (|r_i| - R)^2 / R^2 + w_n * (1 + n_i . u_i) + w_lim * limits     (u_i = unit radial direction p_i -> axis... outward)
usage: python tools/synth_wrap_template.py --hand leap --name 1_Large_Diameter --contacts if_md if_ds mf_md mf_ds rf_md rf_ds th_ds palm
       [--radius 0.02] [--q0 ...]
"""
import argparse, os
import numpy as np, mujoco, yaml
from scipy.optimize import minimize
R_ = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{R_}/third_party/Dexonomy/assets/hand"
ap = argparse.ArgumentParser(); ap.add_argument("--hand", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--contacts", nargs="+", required=True); ap.add_argument("--radius", type=float, default=0.02)
ap.add_argument("--q0", type=float, nargs="*", default=None); ap.add_argument("--restarts", type=int, default=20); args = ap.parse_args()
m = mujoco.MjModel.from_xml_path(f"{D}/{args.hand}/right.xml"); d = mujoco.MjData(m)
kp = yaml.safe_load(open(f"{D}/{args.hand}/keypoint.yaml"))
def resolve(b):
    v = kp[b]
    while isinstance(v, str):
        v = kp[v]
    return np.array(v[0], float)
C = [(b, resolve(b)) for b in args.contacts]
lo, hi = m.jnt_range[:, 0], m.jnt_range[:, 1]
thumb = np.array([b.startswith("th") for b, _ in C])


def contacts(q):
    d.qpos[:] = q; mujoco.mj_kinematics(m, d); P, Nn = [], []
    for b, k in C:
        i = m.body(b).id; Rm = d.xmat[i].reshape(3, 3); P.append(Rm @ k[:3] + d.xpos[i]); Nn.append(Rm @ k[3:])
    return np.array(P), np.array(Nn)


def loss(x):
    q, a, c = x[:m.njnt], x[m.njnt:m.njnt + 3], x[m.njnt + 3:]
    a = a / (np.linalg.norm(a) + 1e-9); P, Nn = contacts(np.clip(q, lo, hi))
    v = P - c; rad = v - np.outer(v @ a, a); r = np.linalg.norm(rad, axis=1) + 1e-9; u = rad / r[:, None]
    e = np.sum((r - args.radius) ** 2) / args.radius ** 2 + 0.5 * np.sum(1 + np.sum(Nn * u, 1))   # normal points at the axis: n = -u
    if thumb.any() and (~thumb).any():
        ut, uf = u[thumb].mean(0), u[~thumb].mean(0); e += 2.0 * max(0.0, ut @ uf / (np.linalg.norm(ut) * np.linalg.norm(uf) + 1e-9) + 0.5)   # thumb >= 120 deg from fingers
    e += 100 * np.sum(np.maximum(0, lo - q) ** 2 + np.maximum(0, q - hi) ** 2)
    return e


rng = np.random.default_rng(0); best = None
for k in range(args.restarts):
    q0 = np.array(args.q0) if (args.q0 and k == 0) else rng.uniform(lo + 0.2 * (hi - lo), lo + 0.7 * (hi - lo))
    P, _ = contacts(q0); c0 = P.mean(0); x0 = np.r_[q0, rng.normal(size=3), c0]
    r = minimize(loss, x0, method="Powell", options=dict(maxiter=20000, xtol=1e-4, ftol=1e-7))
    if best is None or r.fun < best.fun:
        best = r
q = np.clip(best.x[:m.njnt], lo, hi); P, Nn = contacts(q); a = best.x[m.njnt:m.njnt + 3]; a /= np.linalg.norm(a); c = best.x[m.njnt + 3:]
v = P - c; rad = v - np.outer(v @ a, a); r = np.linalg.norm(rad, axis=1)
print(f"loss {best.fun:.3f}; contact radii (mm) {np.round(r * 1000, 1)}; normal.inward {np.round(-np.sum(Nn * rad / r[:, None], 1), 2)}")
anno = {"qpos": [round(float(x), 3) for x in q], "contact": {b: 0 for b, _ in C}}
out = f"{D}/{args.hand}/raw_anno/{args.name}.yaml"; yaml.safe_dump(anno, open(out, "w"), default_flow_style=None, sort_keys=False); print("wrote", out)
