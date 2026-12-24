"""Squeeze targets with a fallback (protocol B, 2026-12-18): per grasp the first target whose capacity LP had a solution:
  1. contacts within 1.5 mm (torque_capacity_hf.py --squeeze_out, the capacity's own contacts; an LP without torque
     capacity but able to hold the weight also counts: the LP then returns the weight-holding forces at tau = 0)
  2. links within 10 mm as contacts (--tol 0.01): the squeeze then also closes the fingers that are near the object
  3. none: the grasp pose (no squeeze)
usage: python tools/merge_squeeze.py <prefix tol 1.5 mm> <prefix tol 10 mm> <out prefix>   (uses the *_bal.npz files)
"""
import sys
import numpy as np

a, b, out = sys.argv[1:4]
A, B = dict(np.load(f"{a}_bal.npz", allow_pickle=True)), dict(np.load(f"{b}_bal.npz", allow_pickle=True))
okA, okB = A["sq_ok"], B["sq_ok"]
src = np.where(okA, 1, np.where(okB, 2, 3))
q = np.where(okA[:, None], A["qpos"], np.where(okB[:, None], B["qpos"], A["qpos"]))
np.savez(f"{out}_bal.npz", **{**A, "qpos": q, "sq_ok": okA | okB, "sq_source": src})
print(f"{out}_bal.npz: {len(q)} grasps | squeeze from 1.5 mm contacts {np.mean(src == 1):.0%}, from 10 mm contacts {np.mean(src == 2):.0%}, none {np.mean(src == 3):.0%}")
