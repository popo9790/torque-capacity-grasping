"""Dexonomy hand `shadow_off`: the MuJoCo menagerie Shadow Hand (same kinematic tree, joint / body names, actuators, so
Dexonomy's templates apply unchanged) with the IsaacLab official hand's COLLISION geometry (capsule fingers, flat palm
boxes, larger thumb; assets/official_hand_shapes.npz from tools/extract_official_shapes.py) and its J0/J1 coupling
(official J0 settles at 1.142 x J1 -> menagerie rh_xFJ1 = 1.142 rh_xFJ2 as an equality constraint). No hand self-collision
(contype 2 / conaffinity 1), as in this project's IsaacLab evaluation (enabled_self_collisions=False).

Shape placement: per body X_b = inv(T_menagerie_b) @ T_official_b, from the same grasp converted through
tools/convert_dexonomy.py + tools/convert_grasps_official.py (checked constant over random joint configurations).
--check compares the collision surfaces of the two models (signed distance of official surface points to the new MuJoCo geoms).

usage (dexonomy env): python tools/make_dexonomy_official_hand.py [--check]
"""
import os, sys, re, shutil, argparse
import numpy as np, torch, mujoco
import xml.etree.ElementTree as ET
from transforms3d.quaternions import mat2quat
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/rl")
from official_fk import OfficialFK
from common import X_OUR2OFF, dga_to_official_name, DGA_TO_OFFICIAL_SIGN

D = f"{R}/third_party/Dexonomy"; SRC = f"{D}/assets/hand/shadow"; DST = f"{D}/assets/hand/shadow_off"
RATIO = 0.00805 / 0.00705
PALM_IN_ROOT = np.array([0.0, -0.01, 0.247]); PALM_IN_MJ_ROOT = np.array([0.0, 0.0, 0.034])
DGA_NAMES = ['WRJ2', 'WRJ1', 'FFJ4', 'FFJ3', 'FFJ2', 'FFJ1', 'MFJ4', 'MFJ3', 'MFJ2', 'MFJ1', 'RFJ4', 'RFJ3', 'RFJ2', 'RFJ1',
             'LFJ5', 'LFJ4', 'LFJ3', 'LFJ2', 'LFJ1', 'THJ5', 'THJ4', 'THJ3', 'THJ2', 'THJ1']


def both_fk(m, q22, fk):
    """menagerie body poses (hand world = identity) and official body poses for the same converted grasp."""
    d = mujoco.MjData(m); d.qpos[:] = q22; mujoco.mj_kinematics(m, d)
    Tm = {m.body(i).name: np.r_[np.c_[d.xmat[i].reshape(3, 3), d.xpos[i]], [[0, 0, 0, 1]]] for i in range(1, m.nbody)}
    fing = [m.joint(i).name for i in range(m.njnt)]; qd = dict(zip(fing, q22))
    Troot = np.eye(4); Troot[:3, 3] = PALM_IN_MJ_ROOT - PALM_IN_ROOT; Toff = Troot @ np.linalg.inv(X_OUR2OFF)
    qo = {dga_to_official_name(n): (0.0 if n.startswith("WR") else qd["rh_" + n] * DGA_TO_OFFICIAL_SIGN.get(n, 1.0)) for n in DGA_NAMES}
    q = torch.tensor([[qo[j.replace("robot0_", "robot0_")] if j in qo else 0.0 for j in fk.joint_names]], dtype=torch.float32)
    T = fk.body_poses(torch.tensor(Toff[None], dtype=torch.float32), q)[0].numpy()
    return Tm, {b.replace("robot0_", "rh_"): T[i] for i, b in enumerate(fk.body_names)}


def sdf_geom(m, d, g, p):
    x = d.geom_xmat[g].reshape(3, 3).T @ (p - d.geom_xpos[g]); s = m.geom_size[g]; t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return np.linalg.norm(x - [0, 0, np.clip(x[2], -s[1], s[1])]) - s[0]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        q = np.abs(x) - s; return np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0)
    return np.linalg.norm(x) - s[0]


def fmt(a):
    return " ".join(f"{x:.6g}" for x in a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); args = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(f"{SRC}/right.xml"); fk = OfficialFK("cpu")
    lo, hi = m.jnt_range[:, 0], m.jnt_range[:, 1]; rng = np.random.default_rng(0)
    X = {}
    for k in range(6):
        q22 = np.zeros(22) if k == 0 else rng.uniform(lo, hi)
        Tm, To = both_fk(m, q22, fk)
        for b in To:
            if b in Tm:
                x = np.linalg.inv(Tm[b]) @ To[b]; X.setdefault(b, []).append(x)
    print("X_b spread over 6 random configurations (max translation mm / rotation deg):")
    for b, xs in X.items():
        xs = np.stack(xs); dt = np.abs(xs[:, :3, 3] - xs[0, :3, 3]).max() * 1000
        dr = max(np.degrees(np.arccos(np.clip((np.trace(xs[0, :3, :3].T @ x[:3, :3]) - 1) / 2, -1, 1))) for x in xs)
        print(f"  {b:16s} t {np.round(xs[0, :3, 3] * 1000, 1)} mm, spread {dt:.2f} mm / {dr:.2f} deg")
    X = {b: xs[0] for b, xs in X.items()}

    sh = np.load(f"{R}/assets/official_hand_shapes.npz", allow_pickle=True)
    os.makedirs(DST, exist_ok=True)
    for f in os.listdir(SRC):                         # templates, keypoints, body groups etc. shared with the menagerie hand
        if f != "right.xml" and not os.path.exists(f"{DST}/{f}"):
            os.symlink(f"{SRC}/{f}", f"{DST}/{f}")
    tree = ET.parse(f"{SRC}/right.xml"); root = tree.getroot()
    root.find("compiler").set("meshdir", "../../../third_party/mujoco_menagerie/shadow_hand/assets")
    root.set("model", "right_shadow_hand_official_collision")
    nrep = 0
    for body in root.iter("body"):
        for g in list(body.findall("geom")):
            if g.get("class") == "plastic_collision":
                body.remove(g)
        b = body.get("name")
        for i in np.where([str(x).replace("robot0_", "rh_") == b for x in sh["body"]])[0]:
            t = str(sh["type"][i]); p = sh["params"][i]
            if t == "Cube" and p.max() < 0.002:      # 1 mm placeholder boxes (thbase / thhub) do not collide in practice
                continue
            if t == "Mesh":                          # forearm: not part of the free-floating Dexonomy hand
                continue
            T = X[b] @ sh["T"][i]
            attr = dict(type={"Capsule": "capsule", "Cube": "box", "Sphere": "sphere"}[t], pos=fmt(T[:3, 3]), quat=fmt(mat2quat(T[:3, :3])),
                        size=fmt(p[:2] if t == "Capsule" else p[:3] if t == "Cube" else p[:1]))
            attr["class"] = "plastic_collision"; attr["contype"] = "2"; attr["conaffinity"] = "1"   # touches the object, not the hand
            ET.SubElement(body, "geom", attr); nrep += 1
    eq = root.find("equality") or ET.SubElement(root, "equality")
    for f in ["FF", "MF", "RF", "LF"]:
        ET.SubElement(eq, "joint", {"joint1": f"rh_{f}J1", "joint2": f"rh_{f}J2", "polycoef": f"0 {RATIO:.6f} 0 0 0", "solref": "0.005 1"})
    tree.write(f"{DST}/right.xml")
    yaml = open(f"{D}/dexonomy/config/hand/shadow.yaml").read().replace("hand/shadow/right.xml", "hand/shadow_off/right.xml")
    open(f"{D}/dexonomy/config/hand/shadow_off.yaml", "w").write(yaml)
    m2 = mujoco.MjModel.from_xml_path(f"{DST}/right.xml")
    print(f"wrote {DST}/right.xml: {nrep} official collision geoms, {m2.neq} coupling constraints; config hand=shadow_off")

    if args.check:   # official surface points vs the new geoms: |signed distance| to the nearest collision geom of the same body
        d2 = mujoco.MjData(m2); errs = []; col = [i for i in range(m2.ngeom) if m2.geom_group[i] == 3]
        for k in range(4):
            q22 = np.zeros(22) if k == 0 else rng.uniform(lo, hi)
            for jn in ["FF", "MF", "RF", "LF"]:
                q22[m2.jnt_qposadr[m2.joint(f"rh_{jn}J1").id]] = RATIO * q22[m2.jnt_qposadr[m2.joint(f"rh_{jn}J2").id]]
            Tm, To = both_fk(m2, q22, fk)
            d2.qpos[:] = q22; mujoco.mj_kinematics(m2, d2)
            Tb = np.stack([To[b.replace("robot0_", "rh_")] for b in fk.body_names])
            P, pb = fk.surface_points(torch.tensor(Tb[None], dtype=torch.float32)); P = P[0].numpy(); pb = pb.numpy()
            for j in rng.choice(len(P), 3000, replace=False):
                bn = fk.body_names[pb[j]].replace("robot0_", "rh_")
                gs = [g for g in col if m2.body(m2.geom_bodyid[g]).name == bn]
                if not gs or bn in ("rh_thbase", "rh_thhub"):
                    continue
                errs.append(min(abs(sdf_geom(m2, d2, g, P[j])) for g in gs))
        errs = np.array(errs) * 1000
        print(f"surface check ({len(errs)} official surface points): |signed distance| to the new geoms median {np.median(errs):.3f} mm, "
              f"95% {np.percentile(errs, 95):.3f} mm, max {errs.max():.3f} mm")
