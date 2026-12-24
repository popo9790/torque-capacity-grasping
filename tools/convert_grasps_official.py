"""Convert DGA-hand grasps (sr_grasp_description) to the official IsaacLab Shadow Hand.
Root pose: T_off = T_dga @ inv(X_OUR2OFF) (rl/common.py); joints: DGA Jk -> official J(k-1) with the sign flips in DGA_TO_OFFICIAL_SIGN.
Usage: python tools/convert_grasps_official.py grasps/v2_pool.npz grasps/v2_pool_official.npz"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rl"))
from common import X_OUR2OFF, dga_to_official_name, DGA_TO_OFFICIAL_SIGN

src, dst = sys.argv[1], sys.argv[2]
g = dict(np.load(src, allow_pickle=True))
K = len(g["qpos"]); Xi = np.linalg.inv(X_OUR2OFF)
T = np.tile(np.eye(4), (K, 1, 1)); T[:, :3, :3] = g["hand_rot"]; T[:, :3, 3] = g["hand_pos"]
To = T @ Xi
names = [str(n) for n in g["joint_names"]]
off_names = [dga_to_official_name(n) for n in names]
q = g["qpos"].copy()
for i, n in enumerate(names):  # joints whose positive direction differs between the two models
    q[:, i] *= DGA_TO_OFFICIAL_SIGN.get(n, 1.0)
g.update(hand_pos=To[:, :3, 3], hand_rot=To[:, :3, :3], qpos=q, joint_names=np.array(off_names),
         hand="official", source_grasps=src)
np.savez(dst, **g)
print(f"converted {K} grasps -> {dst}; joints: {off_names[:6]} ...")
