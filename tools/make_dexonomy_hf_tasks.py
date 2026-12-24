"""Scene-config variants of the grip for the hand-agnostic generator-level structure filter (Exp V; Dexonomy
gen_grasp.py _structure_hf_filter; run in `dexonomy`, after tools/make_dexonomy_tasks.py).
  hfcal              span_min -1: log span / leaf share of every generated grasp, no filtering (calibration)
  hfV_<hand>         span_min / leaf_max from the calibration (median of that hand's generated grasps; geometry only)
  hW                 Exp W: handle axis / centre and torque axis (mesh x, the chuck axis) for the init-stage structure terms,
                     plus span_min -1 (stage-B contact metrics logged, no filtering)
usage: python tools/make_dexonomy_hf_tasks.py cal | W
       python tools/make_dexonomy_hf_tasks.py hand <name> <span_min_m> <leaf_max>
"""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
g = f"{R}/third_party/Dexonomy/assets/object/DGN_grip"; base = f"{g}/scene_cfg/grip/floating/full.npy"


def variant(name, hf):
    c = dict(np.load(base, allow_pickle=True).item()); c["task"] = dict(c["task"])
    c["task"].update(structure_hf=hf, handle_axis=np.array([0.0, 1.0, 0.0]), handle_center=np.zeros(3)); c["scene_id"] = f"grip/floating/{name}"
    dst = f"{g}/scene_cfg_{name}/grip/floating/full.npy"; os.makedirs(os.path.dirname(dst), exist_ok=True); np.save(dst, c, allow_pickle=True)
    print(dst, hf)


if sys.argv[1] == "cal":
    variant("hfcal", dict(span_min=-1.0, leaf_max=1.0))
elif sys.argv[1] == "W":
    c = dict(np.load(base, allow_pickle=True).item()); c["task"] = dict(c["task"])
    c["task"].update(structure_hf=dict(span_min=-1.0, leaf_max=1.0), handle_axis=np.array([0.0, 1.0, 0.0]), handle_center=np.zeros(3),
                     torque_axis=np.array([1.0, 0.0, 0.0])); c["scene_id"] = "grip/floating/hW"
    dst = f"{g}/scene_cfg_hW/grip/floating/full.npy"; os.makedirs(os.path.dirname(dst), exist_ok=True); np.save(dst, c, allow_pickle=True); print(dst)
else:
    variant(f"hfV_{sys.argv[2]}", dict(span_min=float(sys.argv[3]), leaf_max=float(sys.argv[4])))
