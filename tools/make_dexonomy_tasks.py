"""Task variants (scene configs) for torque-aware Dexonomy (run in the `dexonomy` env, after tools/make_dexonomy_drill.py
and with patches/dexonomy_task_wrench_opposition.patch applied to third_party/Dexonomy).

Units of the task wrench: Dexonomy's contact QP uses forces of up to 1 per contact and its squeeze pose multiplies the
solved wrench by 10, so 1 unit ~ 10 N (or 10 N m). Weight of the 0.895 kg tool = 0.878 units along mesh -y (upright);
0.5 N m motor torque = 0.05 units about mesh x (the chuck axis / the grip's torque axis).
  wt      weight only (primary load)                       tqp / tqn  weight + torque about +x / -x
  tqb     weight (primary, sets the squeeze pose) + torque in both directions as extra QP loads (ext_wrench_alt)
  fcopp / tqbopp   fc / tqb + digit-opposition filter >= 180 - 2 atan(0.6) = 118 deg around the handle axis
  fcst / tqbst     fc / tqb + the four-condition structure rule on Dexonomy's own contacts (tools/select_torque_grasps.py)
  drill: scene_cfg_handle_tqb (tqb on the drill handle), scene_cfg_handle_fcst (structure rule on the drill handle)

usage: python tools/make_dexonomy_tasks.py
"""
import os
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBJ = f"{R}/third_party/Dexonomy/assets/object"
W, TAU = 0.895 * 9.81 / 10.0, 0.5 / 10.0
OPP = 180.0 - 2.0 * np.degrees(np.arctan(0.6))


def variant(src, dst, sub, name, **task):
    c = np.load(src, allow_pickle=True).item(); c = dict(c); c["task"] = dict(c["task"]); c["task"].update(task)
    c["scene_id"] = f"{sub}/floating/{name}"
    os.makedirs(os.path.dirname(dst), exist_ok=True); np.save(dst, c, allow_pickle=True); print(dst, {k: v for k, v in c["task"].items() if k != "obj_name"})


g = f"{OBJ}/DGN_grip"; base = f"{g}/scene_cfg/grip/floating/full.npy"
w0 = np.array([0, -W, 0, 0, 0, 0]); wp = np.array([0, -W, 0, TAU, 0, 0]); wn = np.array([0, -W, 0, -TAU, 0, 0])
variant(base, f"{g}/scene_cfg_wt/grip/floating/full.npy", "grip", "wt", ext_wrench=w0)
variant(base, f"{g}/scene_cfg_tqp/grip/floating/full.npy", "grip", "tqp", ext_wrench=wp)
variant(base, f"{g}/scene_cfg_tqn/grip/floating/full.npy", "grip", "tqn", ext_wrench=wn)
variant(base, f"{g}/scene_cfg_tqb/grip/floating/full.npy", "grip", "tqb", ext_wrench=w0, ext_wrench_alt=[wp, wn])
opp = dict(opp_min_deg=OPP, handle_axis=np.array([0.0, 1.0, 0.0]), handle_center=np.zeros(3))
variant(base, f"{g}/scene_cfg_fcopp/grip/floating/full.npy", "grip", "fcopp", **opp)
variant(base, f"{g}/scene_cfg_tqbopp/grip/floating/full.npy", "grip", "tqbopp", ext_wrench=w0, ext_wrench_alt=[wp, wn], **opp)
st = dict(structure_rule=True, handle_axis=np.array([0.0, 1.0, 0.0]), handle_center=np.zeros(3))   # four-condition rule in Dexonomy
variant(base, f"{g}/scene_cfg_fcst/grip/floating/full.npy", "grip", "fcst", **st)
variant(base, f"{g}/scene_cfg_tqbst/grip/floating/full.npy", "grip", "tqbst", ext_wrench=w0, ext_wrench_alt=[wp, wn], **st)
d = f"{OBJ}/DGN_drill"
variant(f"{d}/scene_cfg_handle/drill/floating/handle.npy", f"{d}/scene_cfg_handle_tqb/drill/floating/handle.npy", "drill", "handle_tqb",
        ext_wrench=w0, ext_wrench_alt=[wp, wn])
# structure rule on the drill handle: axis / centre of dga/handle_guidance.py, moved to the Dexonomy frame (mesh - centre)
import json
cd = np.array(json.load(open(f"{d}/processed_data/drill/info/normalisation.json"))["center"])
variant(f"{d}/scene_cfg_handle/drill/floating/handle.npy", f"{d}/scene_cfg_handle_fcst/drill/floating/handle.npy", "drill", "handle_fcst",
        structure_rule=True, handle_axis=np.array([0.075, -0.996, 0.041]), handle_center=np.array([-0.007, 0.002, 0.023]) - cd)
