"""Fit the mapping Dexonomy hand (MuJoCo) -> IsaacLab hand (USD, assets/official_hand_geom_<hand>.npz) by forward
kinematics (run in `dexonomy`): joint correspondence by name map, per-joint sign by link orientations, and the rigid
transform X (p_isaac = R p_mujoco + t, hand frames) from link origins. Checks link positions / orientations over random
configurations. Writes assets/<hand>_dexonomy_to_isaac.npz (as tools/convert_dexonomy_hand.py expects).
usage: python tools/fit_hand_mapping.py --hand leap
"""
import argparse, os, sys
import numpy as np, mujoco, torch
R_ = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R_}/rl")
from official_fk import OfficialFK
HANDS = {  # dexonomy body -> isaac body (link origins used for the fit), dexonomy joint -> isaac joint
    "allegro": dict(bodies={f"{a}_{x}": f"{b}_link_{i}" for a, b in [("ff", "index"), ("mf", "middle"), ("rf", "ring")] for i, x in [(1, "proximal"), (2, "medial"), (3, "distal")]}
                    | {"th_medial": "thumb_link_2", "th_distal": "thumb_link_3"},
                    joint=lambda n: {"ff": "index", "mf": "middle", "rf": "ring", "th": "thumb"}[n[:2]] + "_joint_" + n[-1]),
    "dex3": dict(bodies={f"right_hand_{b}_link": f"right_hand_{b}_link" for b in ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"]},
                 joint=lambda n: n, xml="dex_3_1_r.xml"),
    "mano": dict(bodies={f"{f}{s}": f"{f}{s}" for f in ("index", "middle", "ring", "pinky") for s in ("1x", "2", "3")}
                 | {"thumb1z": "thumb1z", "thumb2": "thumb2", "thumb3": "thumb3"}, joint=lambda n: n),
    "leap": dict(bodies={b: b for b in ["if_px", "if_md", "if_ds", "mf_px", "mf_md", "mf_ds", "rf_px", "rf_md", "rf_ds", "th_bs", "th_px", "th_ds", "if_bs", "mf_bs", "rf_bs"]},
                 joint=lambda n: n)}
ap = argparse.ArgumentParser(); ap.add_argument("--hand", required=True); a = ap.parse_args(); H = HANDS[a.hand]
m = mujoco.MjModel.from_xml_path(f"{R_}/third_party/Dexonomy/assets/hand/{'unitree_g1' if a.hand == 'dex3' else a.hand}/{H.get('xml', 'right.xml')}"); d = mujoco.MjData(m)
fk = OfficialFK("cpu", path=f"{R_}/assets/official_hand_geom_{a.hand}.npz"); bn, jn = fk.body_names, fk.joint_names
mj_j = [m.joint(i).name for i in range(m.njnt)]; is_j = [H["joint"](n) for n in mj_j]; pairs = list(H["bodies"].items())


def poses(q, sg):
    d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    qi = np.zeros(len(jn)); qi[[jn.index(j) for j in is_j]] = q * sg
    Tb = fk.body_poses(torch.eye(4)[None], torch.tensor(qi, dtype=torch.float32)[None])[0].numpy()
    A = np.array([d.xpos[m.body(p).id] for p, _ in pairs]); B = np.array([Tb[bn.index(q_), :3, 3] for _, q_ in pairs])
    RA = np.array([d.xmat[m.body(p).id].reshape(3, 3) for p, _ in pairs]); RB = np.array([Tb[bn.index(q_), :3, :3] for _, q_ in pairs])
    return A, B, RA, RB


def fit(A, B):
    ca, cb = A.mean(0), B.mean(0); U, S, Vt = np.linalg.svd((A - ca).T @ (B - cb)); Dg = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ Dg @ U.T; return R, cb - R @ ca


q0 = np.clip(np.zeros(m.njnt), m.jnt_range[:, 0], m.jnt_range[:, 1]); A, B, RA, RB = poses(q0, np.ones(m.njnt)); R, t = fit(A, B)
print("zero-pose link residual (mm):", np.round(np.linalg.norm(A @ R.T + t - B, axis=1) * 1000, 1))
rel0 = [rb.T @ R @ ra for ra, rb in zip(RA, RB)]; signs = np.ones(m.njnt)
ang = lambda Rm: np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1)))
for j in range(m.njnt):
    errs = []
    for s in (1, -1):
        sg = np.ones(m.njnt); sg[j] = s; dq = q0.copy(); dq[j] += 0.3
        A, B, RA, RB = poses(dq, sg); errs.append(max(ang(r0.T @ (rb.T @ R @ ra)) for r0, ra, rb in zip(rel0, RA, RB)) + 1000 * np.abs(A @ R.T + t - B).max())
    signs[j] = 1 if errs[0] <= errs[1] else -1
rng = np.random.default_rng(0); E = []
for k in range(20):
    q = rng.uniform(m.jnt_range[:, 0], m.jnt_range[:, 1]); A, B, RA, RB = poses(q, signs)
    E.append((np.linalg.norm(A @ R.T + t - B, axis=1).max() * 1000, max(ang(r0.T @ (rb.T @ R @ ra)) for r0, ra, rb in zip(rel0, RA, RB))))
E = np.array(E); print(f"signs {signs.astype(int).tolist()}; random configs: max link position error median {np.median(E[:, 0]):.1f} mm (max {E[:, 0].max():.1f}), orientation {np.median(E[:, 1]):.2f} deg (max {E[:, 1].max():.2f})")
np.savez(f"{R_}/assets/{a.hand}_dexonomy_to_isaac.npz", R=R, t=t, signs=signs, mj_joints=np.array(mj_j), isaac_joints=np.array(is_j))
