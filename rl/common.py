"""Shared assets / constants for the drill-holding RL environment (must match sim/drill_test.py)."""
import os
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USD = os.path.join(REPO, "assets", "usd")
DRILL_Z = 0.6
DRILL_MASS = 0.895
CHUCK_POINT = (0.0, 0.078, 0.024)  # a point on the chuck axis (parallel to mesh x), drill mesh frame
STIFFNESS, DAMPING = 400.0, 40.0
# Real Shadow Hand joint torque limits [Nm] (IsaacLab lab_assets/shadow_hand.py, J index shifted by one; see drill_test.py)
SHADOW_EFFORT = {
    "WRJ2": 4.785, "WRJ1": 2.175,
    "(FF|MF|RF|LF)J(2|1)": 0.7245,
    "(FF|MF|RF)J(4|3)": 0.9,
    "LFJ(5|4|3)": 0.9,
    "THJ5": 2.3722, "THJ4": 1.45, "THJ(3|2)": 0.99, "THJ1": 0.81,
}
FLEX = ["FFJ3", "FFJ2", "FFJ1", "MFJ3", "MFJ2", "MFJ1", "RFJ3", "RFJ2", "RFJ1", "LFJ3", "LFJ2", "LFJ1",
        "THJ4", "THJ2", "THJ1"]
R_WD = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # drill upright: mesh y -> world z


def make_profiles(levels, n_prof, n_motor, n_switch=3, min_seg_s=0.6, ramp_s=0.05, dt=1 / 240, seed=0):
    """Identical to sim/drill_test.py make_profiles (same RNG calls) so evaluation profiles match."""
    rng = np.random.default_rng(seed)
    min_seg = int(round(min_seg_s / dt)); ramp = max(1, int(round(ramp_s / dt)))
    seqs, switches = [], []
    for _ in range(n_prof):
        for _try in range(1000):
            cuts = np.sort(rng.choice(np.arange(min_seg, n_motor - min_seg), n_switch, replace=False))
            if np.all(np.diff(np.r_[0, cuts, n_motor]) >= min_seg):
                break
        lv = [rng.choice(levels)]
        for _k in range(n_switch):
            lv.append(rng.choice([l for l in levels if l != lv[-1]]))
        tgt = np.zeros(n_motor, dtype=np.float32)
        for k, (a, b) in enumerate(zip(np.r_[0, cuts], np.r_[cuts, n_motor])):
            tgt[a:b] = lv[k]
        seq = np.zeros(n_motor, dtype=np.float32); cur = 0.0
        start_ramp = int(round(0.1 / dt))
        for i in range(n_motor):
            step = abs(lv[0]) / start_ramp if i < start_ramp else max(abs(np.diff(lv)).max() if len(lv) > 1 else 0, 1e-9) / ramp
            cur = min(cur + step, tgt[i]) if tgt[i] >= cur else max(cur - step, tgt[i])
            seq[i] = cur
        seqs.append(seq); switches.append([int(c) for c in cuts])
    return np.stack(seqs), switches


def make_pair_profiles(levels, n_motor, switch_s, ramp_s=0.05, dt=1 / 240):
    """Single gear change: one profile per ordered pair (A, B), A != B, of `levels`; level A from motor onset
    (0.1 s start ramp, as make_profiles), switch to B at `switch_s` after onset with a `ramp_s` transition.
    Returns (seq [P, n_motor], pairs [P, 2], switch_step)."""
    pairs = [(a, b) for a in levels for b in levels if a != b]
    sw = int(round(switch_s / dt)); start_ramp = int(round(0.1 / dt)); ramp = max(1, int(round(ramp_s / dt)))
    seqs = []
    for a, b in pairs:
        seq = np.zeros(n_motor, dtype=np.float32); cur = 0.0
        for i in range(n_motor):
            tgt = a if i < sw else b
            step = abs(a) / start_ramp if i < start_ramp else abs(b - a) / ramp
            cur = min(cur + step, tgt) if tgt >= cur else max(cur - step, tgt)
            seq[i] = cur
        seqs.append(seq)
    return np.stack(seqs), np.array(pairs, dtype=np.float32), sw


# ----------------------------------------------------------------------------------------------- official Shadow Hand
# IsaacLab's official Shadow Hand (lab_assets/shadow_hand.py, OpenAI MJCF) vs. the DGA sr_grasp_description hand:
#   joints: DGA FFJk  ->  official robot0_FFJ(k-1)   (FFJ4 abduction ... FFJ1 distal  ->  robot0_FFJ3 ... robot0_FFJ0)
#           robot0_{FF,MF,RF,LF}J0 is passive, coupled to J1 by a fixed tendon.
#   root:   X_OUR2OFF maps points in the DGA-hand root frame to the official root frame (zero pose, fitted on 13 link
#           origins, max residual 1.5 mm; tools/convert_grasps_official.py, sim alignment check in figure notes).
#   official root pose = DGA root pose @ inv(X_OUR2OFF)
X_OUR2OFF = np.array([[0.999991, 0.003399, 0.002351, -0.000925],
                      [-0.003403, 0.999993, 0.001517, 0.019429],
                      [-0.002345, -0.001525, 0.999996, 0.043262],
                      [0.0, 0.0, 0.0, 1.0]])
# Joints whose positive direction is opposite between the two models (verified per joint by comparing link positions
# and orientations after moving one joint at a time; all others agree within ~2 mm).
DGA_TO_OFFICIAL_SIGN = {"FFJ4": -1.0, "MFJ4": -1.0, "THJ2": -1.0, "THJ1": -1.0}
# Flexion joints closed by drill_test.py / the RL env, with the sign that closes the hand on the official model
# (the DGA flex set FF/MF/RF/LF J3-J1, TH J4, J2, J1 mapped and sign-corrected).
OFFICIAL_FLEX_V1 = {"robot0_FFJ2": 1.0, "robot0_FFJ1": 1.0, "robot0_FFJ0": 1.0, "robot0_MFJ2": 1.0, "robot0_MFJ1": 1.0,
                 "robot0_MFJ0": 1.0, "robot0_RFJ2": 1.0, "robot0_RFJ1": 1.0, "robot0_RFJ0": 1.0, "robot0_LFJ2": 1.0,
                 "robot0_LFJ1": 1.0, "robot0_LFJ0": 1.0, "robot0_THJ3": 1.0, "robot0_THJ1": -1.0, "robot0_THJ0": -1.0}
# v2 (2026-12-10): closing direction of every flexion joint checked on generated grasps (moving the joint by +0.05 rad
# moves its near-contact points into / out of the object): THJ3 opens in + for 84 % of the grasps -> closing is -1.
# v1 (all experiments up to Exp L) squeezed THJ3 in +, i.e. the thumb's proximal joint pulled the thumb away.
OFFICIAL_FLEX = {**OFFICIAL_FLEX_V1, "robot0_THJ3": -1.0}


def dga_to_official_name(n):
    f, k = n[:-1], int(n[-1])
    return f"robot0_{f}{k - 1}"


def official_hand_cfg(prim_path, stiffness=STIFFNESS, damping=DAMPING):
    """Official Shadow Hand with this project's controller: same implicit-PD gains as the DGA hand (K=400/D=40
    fingers, 5x on the wrist) and the official (real-hand) torque limits; tendons as in the asset."""
    import omni.isaac.lab.sim as sim_utils
    from omni.isaac.lab.actuators import ImplicitActuatorCfg
    from omni.isaac.lab_assets.shadow_hand import SHADOW_HAND_CFG
    base = SHADOW_HAND_CFG.actuators["fingers"]
    eff = dict(base.effort_limit)
    cfg = SHADOW_HAND_CFG.replace(prim_path=prim_path)
    cfg.spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=1.0)
    cfg.spawn.articulation_props = sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=4)
    cfg.init_state.pos = (0.0, 0.0, 0.3); cfg.init_state.rot = (1.0, 0.0, 0.0, 0.0)
    cfg.init_state.joint_pos = {".*": 0.0}
    cfg.actuators = {
        "wrist": ImplicitActuatorCfg(joint_names_expr=["robot0_WR.*"], stiffness=stiffness * 5, damping=damping * 5,
                                     effort_limit={k: v for k, v in eff.items() if "WR" in k}),
        "fingers": ImplicitActuatorCfg(joint_names_expr=["robot0_(FF|MF|RF|LF|TH)J(3|2|1)", "robot0_(LF|TH)J4", "robot0_THJ0"],
                                       stiffness=stiffness, damping=damping,
                                       effort_limit={k: v for k, v in eff.items() if "WR" not in k}),
    }
    return cfg


# Allegro Hand (IsaacLab asset, Wonik): 4 fingers x 4 joints (index / middle / ring / thumb _joint_0..3). Joint 0 is
# ab/adduction (thumb: rotation), joints 1-3 flex in +. Real-hand torque limit ~0.7 N m per joint (the IsaacLab default
# 0.5 / stiffness 3 is tuned for in-hand cube reorientation); same PD gains as the Shadow setup.
ALLEGRO_EFFORT = 0.7
ALLEGRO_FLEX_V1 = {f"{f}_joint_{k}": 1.0 for f in ("index", "middle", "ring", "thumb") for k in (1, 2, 3)}
ALLEGRO_FLEX = {**ALLEGRO_FLEX_V1, "thumb_joint_1": -1.0}     # v2: thumb_joint_1 + moves the thumb away in 95 % of grasps


def allegro_hand_cfg(prim_path, stiffness=STIFFNESS, damping=DAMPING, effort=None, thumb_effort=None):
    import omni.isaac.lab.sim as sim_utils
    from omni.isaac.lab.actuators import ImplicitActuatorCfg
    from omni.isaac.lab_assets.allegro import ALLEGRO_HAND_CFG
    cfg = ALLEGRO_HAND_CFG.replace(prim_path=prim_path)
    cfg.spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=1.0)
    cfg.spawn.articulation_props = sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=4)
    cfg.init_state.pos = (0.0, 0.0, 0.3); cfg.init_state.rot = (1.0, 0.0, 0.0, 0.0)
    cfg.init_state.joint_pos = {"^(?!thumb_joint_0).*": 0.0, "thumb_joint_0": 0.28}      # thumb_joint_0 limits [0.263, 1.396]
    cfg.actuators = {"fingers": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=stiffness, damping=damping,
                                                    effort_limit={"thumb_.*": thumb_effort or effort or ALLEGRO_EFFORT,
                                                                  "(index|middle|ring)_.*": effort or ALLEGRO_EFFORT}, velocity_limit=100.0)}
    return cfg


# LEAP Hand (MuJoCo menagerie leap_hand/right_hand.xml converted to USD with IsaacLab's convert_mjcf.py --fix-base ->
# assets/usd/leap_hand/leap_right.usd): 4 fingers x 4 joints (if/mf/rf: mcp, rot, pip, dip; th: cmc, axl, mcp, ipl).
# Dynamixel XC330 stall torque ~0.6 N m; flexion: mcp / pip / dip (fingers), cmc? / mcp / ipl (thumb), closing in +.
LEAP_EFFORT = 0.6
LEAP_FLEX_V1 = {**{f"{f}_{j}": 1.0 for f in ("if", "mf", "rf") for j in ("mcp", "pip", "dip")}, "th_mcp": 1.0, "th_ipl": 1.0, "th_axl": 1.0}
LEAP_FLEX = {k: v for k, v in LEAP_FLEX_V1.items() if k != "th_axl"}   # v2: th_axl has no consistent closing direction


def leap_hand_cfg(prim_path, stiffness=STIFFNESS, damping=DAMPING, effort=None, thumb_effort=None, nonflex_stiffness=None):
    import omni.isaac.lab.sim as sim_utils
    from omni.isaac.lab.actuators import ImplicitActuatorCfg
    from omni.isaac.lab.assets.articulation import ArticulationCfg
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{REPO}/assets/usd/leap_hand/leap_right.usd", activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False, solver_position_iteration_count=16,
                                                                       solver_velocity_iteration_count=4)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.3), rot=(1.0, 0.0, 0.0, 0.0), joint_pos={".*": 0.0}),
        actuators={"fingers": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=stiffness, damping=damping,
                                                  effort_limit={"th_.*": thumb_effort or effort or LEAP_EFFORT, "(if|mf|rf)_.*": effort or LEAP_EFFORT},
                                                  velocity_limit=100.0)} if not nonflex_stiffness else {
            # diagnosis: the joints outside the squeeze (finger rot = mid-chain ab/adduction, thumb cmc / axl) made stiff
            "flex": ImplicitActuatorCfg(joint_names_expr=["(if|mf|rf)_(mcp|pip|dip)", "th_(mcp|ipl)"], stiffness=stiffness, damping=damping,
                                        effort_limit=effort or LEAP_EFFORT, velocity_limit=100.0),
            "nonflex": ImplicitActuatorCfg(joint_names_expr=["(if|mf|rf)_rot", "th_(cmc|axl)"], stiffness=nonflex_stiffness,
                                           damping=DAMPING * (nonflex_stiffness / STIFFNESS) ** 0.5, effort_limit=thumb_effort or effort or LEAP_EFFORT, velocity_limit=100.0)},
        soft_joint_pos_limit_factor=1.0)


# Unitree Dex3-1 (Dexonomy assets/hand/unitree_g1/dex_3_1_r.xml -> USD with convert_mjcf.py --fix-base + tools/fix_mjcf_usd.py
# -> assets/usd/dex3/dex3_right.usd): 3 fingers, 7 joints (thumb 0-2, index 0-1, middle 0-1). Torque limit 0.76 N m (Unitree's
# F-1515-108 joint motor, ideal max torque; the larger F-1515-214 variant is 1.5 N m and the joint assignment is not published).
# Closing directions decided from generated grasps (as v2 for the other hands): DEX3_FLEX filled after the check.
DEX3_EFFORT = 0.76
DEX3_FLEX = {"right_hand_index_0_joint": 1.0, "right_hand_index_1_joint": 1.0, "right_hand_middle_0_joint": 1.0, "right_hand_middle_1_joint": 1.0,
             "right_hand_thumb_1_joint": -1.0, "right_hand_thumb_2_joint": -1.0}   # checked: thumb_1/2 move the thumb away in + for 100 % of grasps; thumb_0 inconsistent


def dex3_hand_cfg(prim_path, stiffness=STIFFNESS, damping=DAMPING, effort=None, thumb_effort=None):
    import omni.isaac.lab.sim as sim_utils
    from omni.isaac.lab.actuators import ImplicitActuatorCfg
    from omni.isaac.lab.assets.articulation import ArticulationCfg
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{REPO}/assets/usd/dex3/dex3_right.usd", activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False, solver_position_iteration_count=16,
                                                                       solver_velocity_iteration_count=4)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.3), rot=(1.0, 0.0, 0.0, 0.0), joint_pos={".*": 0.0}),
        actuators={"fingers": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=stiffness, damping=damping,
                                                  effort_limit={".*thumb.*": thumb_effort or effort or DEX3_EFFORT, ".*(index|middle).*": effort or DEX3_EFFORT},
                                                  velocity_limit=100.0)},
        soft_joint_pos_limit_factor=1.0)


# MANO (human hand; Dexonomy assets/hand/mano/right.xml with its option typo fixed -> USD with convert_mjcf.py --fix-base +
# tools/fix_mjcf_usd.py --mass rh_palm=0.4; the MJCF's link inertials are kept: 1 g, 1e-4 kg m^2, the same placeholder values as
# Dex3-1's MJCF; with realistic 5-30 g links and matching small inertias the 16-iteration solver held far less): 5 chains, 20 hinges (fingers: 1y abduction, 1x MCP, 2 PIP, 3 DIP; thumb: 1y, 1z CMC, 2 MCP,
# 3 IP). Collision meshes are already convex (hull volume ratio 1.00), so IsaacLab's convexHull approximation is exact.
# Torque limits: estimates from fingertip strength x MANO segment lengths (no per-joint N m table was found in the literature):
#   fingers: ~40 N maximal single-finger flexion force at the pad (order of single-finger MVC pressing forces) -> DIP 40 N x
#     ~15 mm = 0.6, PIP 40 N x ~37 mm = 1.5, MCP 40 N x ~69 mm = 2.8 N m; abduction (1y) 0.6 N m;
#   thumb: ~60 N at the pad (thumb flexion force at the IP joint ~105 N, Li & Goitz 2003) -> IP 1.2, MCP 3.0, CMC (1y, 1z) 4.0 N m.
# The default squeeze demands ~1 N m per joint, so only the DIP limit can bind; under full-strength squeezes the limits matter.
MANO_EFFORT = {"j_(index|middle|ring|pinky)1y": 0.6, "j_(index|middle|ring|pinky)1x": 2.8, "j_(index|middle|ring|pinky)2": 1.5,
               "j_(index|middle|ring|pinky)3": 0.6, "j_thumb1[yz]": 4.0, "j_thumb2": 3.0, "j_thumb3": 1.2}
MANO_FLEX = {**{f"j_{f}{s}": 1.0 for f in ("index", "middle", "ring", "pinky") for s in ("1x", "2", "3")},
             "j_thumb1y": 1.0, "j_thumb1z": -1.0, "j_thumb2": 1.0, "j_thumb3": 1.0}
# checked on 1053 seed-99 grasps (contact points' signed distance under +0.05 rad): finger 1x/2/3, thumb 1y/2/3 press into the
# object for 91-100 %; thumb1z moves away for 100 % (-> -1); the 1y abduction joints are inconsistent (excluded)


def mano_hand_cfg(prim_path, stiffness=STIFFNESS, damping=DAMPING, effort=None, thumb_effort=None):
    """effort / thumb_effort: optional uniform overrides (finger / thumb joints) of the per-joint estimates above"""
    import omni.isaac.lab.sim as sim_utils
    from omni.isaac.lab.actuators import ImplicitActuatorCfg
    from omni.isaac.lab.assets.articulation import ArticulationCfg
    eff = {k: (thumb_effort if "thumb" in k else effort) or v for k, v in MANO_EFFORT.items()}
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{REPO}/assets/usd/mano/mano_right.usd", activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False, solver_position_iteration_count=16,
                                                                       solver_velocity_iteration_count=4)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.3), rot=(1.0, 0.0, 0.0, 0.0), joint_pos={".*": 0.0}),
        actuators={"fingers": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=stiffness, damping=damping, effort_limit=eff,
                                                  velocity_limit=100.0)},
        soft_joint_pos_limit_factor=1.0)
