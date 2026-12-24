"""Convert Dexonomy Shadow Hand grasps (MuJoCo menagerie hand, free palm) to this project's DGA grasp format, which
tools/convert_grasps_official.py then maps to the IsaacLab official hand (run in the `dexonomy` env).

Frames: Dexonomy world = original drill mesh frame - center (tools/make_dexonomy_drill.py, normalisation.json).
Dexonomy's free joint (first 7 qpos) is the hand's world frame, rh_palm sits 0.034 m above it. The menagerie palm frame equals the DGA palm frame (same axes, same link offsets); with the DGA wrist at zero, the DGA
root (forearm) is at palm - R @ (0, -0.01, 0.247). Joint names are identical (rh_ prefix dropped); signs are checked
with forward kinematics by --check (dga env).

usage: python tools/convert_dexonomy.py <exp_dir> [<exp_dir> ...] --out grasps/c/dexo_raw.npz [--use squeeze]
"""
import argparse, glob, json, os
import numpy as np
import mujoco
from transforms3d.quaternions import quat2mat

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{R}/third_party/Dexonomy"
ap = argparse.ArgumentParser()
ap.add_argument("exps", nargs="+"); ap.add_argument("--out", required=True)
ap.add_argument("--asset", default="drill", help="Dexonomy object asset name (assets/object/DGN_<asset>)")
ap.add_argument("--mesh", default="assets/ycb/035_power_drill/google_16k/textured.obj", help="object mesh (original frame)")
ap.add_argument("--use", default="grasp", choices=["grasp", "squeeze"], help="which Dexonomy pose to convert")
args = ap.parse_args()
c = np.array(json.load(open(f"{D}/assets/object/DGN_{args.asset}/processed_data/{args.asset}/info/normalisation.json"))["center"])
PALM_IN_ROOT = np.array([0.0, -0.01, 0.247])   # DGA palm in the DGA root (forearm) frame
PALM_IN_MJ_ROOT = np.array([0.0, 0.0, 0.034])  # menagerie rh_palm in the attached hand world frame
DGA_NAMES = ['WRJ2', 'WRJ1', 'FFJ4', 'FFJ3', 'FFJ2', 'FFJ1', 'MFJ4', 'MFJ3', 'MFJ2', 'MFJ1', 'RFJ4', 'RFJ3', 'RFJ2', 'RFJ1',
             'LFJ5', 'LFJ4', 'LFJ3', 'LFJ2', 'LFJ1', 'THJ5', 'THJ4', 'THJ3', 'THJ2', 'THJ1']
m = mujoco.MjModel.from_xml_path(f"{D}/assets/hand/shadow/right.xml"); dat = mujoco.MjData(m)
mj_names = [m.joint(i).name for i in range(m.njnt)]
assert len(mj_names) == 22  # no free joint in the xml; Dexonomy adds it on the hand's world frame
fing = [n for n in mj_names if n.startswith("rh_")]
bodies = [m.body(i).name for i in range(1, m.nbody)]

rows = dict(hand_pos=[], hand_rot=[], qpos=[], body_pos=[], tmpl=[], path=[], dexo_succ=[], exp=[])
for e in args.exps:
    e = os.path.abspath(e)
    for p in sorted(glob.glob(f"{e}/grasp_data/**/*.npy", recursive=True)):
        g = np.load(p, allow_pickle=True).item()
        x = np.asarray(g[f"{args.use}_qpos"]).reshape(-1)          # [7 free (pos, quat wxyz) + 22 joints]
        Rp = quat2mat(x[3:7]); pos = x[:3] + c + Rp @ PALM_IN_MJ_ROOT   # free joint sits on the hand's world frame
        q = dict(zip(fing, x[7:]))
        rows["hand_rot"].append(Rp); rows["hand_pos"].append(pos - Rp @ PALM_IN_ROOT)
        rows["qpos"].append([0.0, 0.0] + [q["rh_" + n] for n in DGA_NAMES[2:]])
        # menagerie forward kinematics (body origins, original drill frame) for the --check in the dga env
        dat.qpos[:] = x[7:]; mujoco.mj_kinematics(m, dat)
        rows["body_pos"].append((dat.xpos[1:] @ Rp.T) + x[:3] + c)
        rows["tmpl"].append(g["tmpl_name"]); rows["path"].append(p); rows["exp"].append(os.path.basename(e))
        rows["dexo_succ"].append(os.path.lexists(p.replace("/grasp_data/", "/succ_grasp/")))
out = {k: np.array(v) for k, v in rows.items()}
out.update(joint_names=np.array(DGA_NAMES), body_names=np.array(bodies), center=c, scale=1.0, hand="dga",
           mesh=os.path.join(R, args.mesh), source=f"dexonomy:{args.use}")
np.savez(args.out, **out)
print(f"{len(out['qpos'])} grasps ({args.use} pose) from {args.exps} -> {args.out}; Dexonomy-eval success {out['dexo_succ'].mean():.0%}")
