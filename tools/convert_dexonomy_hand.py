"""Convert Dexonomy grasps of a non-Shadow hand (Allegro, LEAP) to the IsaacLab version of that hand (run in `dexonomy`).

Mapping (assets/allegro_dexonomy_to_isaac.npz, fitted by forward kinematics: link positions within 1-2 mm and link
orientations within 1 deg over random configurations): joints ffjK/mfjK/rfjK/thjK -> index/middle/ring/thumb_joint_K with
the same values (all signs +1); points p_isaac = R p_mujoco + t in the hand frame, so the IsaacLab root pose in the object
frame is T_root = T_hand_dexonomy @ inv([R t]). Object frame: original mesh frame (Dexonomy world + normalisation centre).
usage: python tools/convert_dexonomy_hand.py [--hand allegro|leap] <exp_dir> [...] --asset grip --mesh assets/cylinder/grip_r20_h120.obj --out g.npz
"""
import argparse, glob, json, os
import numpy as np
from transforms3d.quaternions import quat2mat
R_ = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{R_}/third_party/Dexonomy"
ap = argparse.ArgumentParser(); ap.add_argument("exps", nargs="+"); ap.add_argument("--out", required=True)
ap.add_argument("--asset", default="grip"); ap.add_argument("--mesh", default="assets/cylinder/grip_r20_h120.obj")
ap.add_argument("--use", default="grasp", choices=["grasp", "squeeze"]); ap.add_argument("--hand", default="allegro"); args = ap.parse_args()
c = np.array(json.load(open(f"{D}/assets/object/DGN_{args.asset}/processed_data/{args.asset}/info/normalisation.json"))["center"])
mp = np.load(f"{R_}/assets/{args.hand}_dexonomy_to_isaac.npz"); X = np.eye(4); X[:3, :3] = mp["R"]; X[:3, 3] = mp["t"]; Xi = np.linalg.inv(X)
names = [str(n) for n in mp["isaac_joints"]]; signs = mp["signs"]
rows = dict(hand_pos=[], hand_rot=[], qpos=[], tmpl=[], path=[])
for e in args.exps:
    for p in sorted(glob.glob(f"{os.path.abspath(e)}/grasp_data/**/*.npy", recursive=True)):
        g = np.load(p, allow_pickle=True).item(); x = np.asarray(g[f"{args.use}_qpos"]).reshape(-1)     # 7 free + 16 joints
        Th = np.eye(4); Th[:3, :3] = quat2mat(x[3:7]); Th[:3, 3] = x[:3] + c; Tr = Th @ Xi
        rows["hand_pos"].append(Tr[:3, 3]); rows["hand_rot"].append(Tr[:3, :3]); rows["qpos"].append(x[7:] * signs)
        rows["tmpl"].append(g["tmpl_name"]); rows["path"].append(p)
out = {k: np.array(v) for k, v in rows.items()}
out.update(joint_names=np.array(names), hand=args.hand, mesh=os.path.join(R_, args.mesh), source=f"dexonomy-{args.hand}:{args.use}", center=c)
np.savez(args.out, **out); print(f"{len(out['qpos'])} {args.hand} grasps from {len(args.exps)} exps -> {args.out}")
