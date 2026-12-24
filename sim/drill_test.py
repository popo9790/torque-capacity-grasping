"""Deploy DexGrasp-Anything grasps on a YCB power drill in IsaacLab and switch the motor on.

One env per (grasp, motor torque) pair. The ShadowHand root (forearm) is fixed to the world
("mounted on an arm"). The drill is a free rigid body (real mass, gravity on).

Phases (per env, all in parallel):
  settle : joint targets = DGA qpos, drill gravity-compensated            (--t_settle s)
  close  : targets ramp to qpos + close_delta on flexion joints, comp on   (--t_close  s)
  hold   : gravity compensation removed -> must carry the drill's weight   (--t_hold   s)
  motor  : reaction torque tau about the chuck axis (drill body +x)        (--t_motor  s)

Metrics (relative to the drill pose at the end of `close`):
  drop_hold / rot_hold   : translation [m] / rotation [deg] after `hold`
  drop_motor / rot_motor : after `motor`
  axis_rot_motor         : signed rotation about the chuck axis during `motor` [deg]
  success_hold  : drop_hold < 2cm and rot_hold < 10deg
  success_motor : success_hold and drop_motor < 2cm and rot_motor < 10deg

Usage:
  ./isaaclab.sh -p drill_test.py --grasps grasps.npz --torques 0 0.5 1 2 5 --headless
"""
import argparse
import os
import sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import functools, builtins
print = functools.partial(builtins.print, flush=True)  # app.close() hard-exits

# Pre-import the site-packages botocore/s3transfer pair so Kit's older prebundled botocore
# doesn't get mixed with the newer s3transfer (breaks omni.replicator -> cameras).
try:
    import botocore, botocore.httpchecksum, s3transfer, boto3  # noqa: F401
except Exception:
    pass
from omni.isaac.lab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--grasps", required=True)
parser.add_argument("--num_grasps", type=int, default=None)
parser.add_argument("--torques", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 5.0],
                    help="motor reaction torque magnitudes about chuck axis [Nm]")
parser.add_argument("--torque_sign", type=float, default=1.0, help="+1: torque along drill +x (body)")
parser.add_argument("--finger_effort", type=float, default=100.0, help="finger joint torque limit [Nm] (URDF: 100); used by --effort_profile uniform")
parser.add_argument("--effort_profile", default="uniform", choices=["uniform", "shadow"],
                    help="uniform: every finger joint = --finger_effort; shadow: per-joint limits of the real Shadow Hand "
                         "(IsaacLab lab_assets/shadow_hand.py, ~0.7-0.9 Nm fingers, up to 2.4 Nm thumb base)")
parser.add_argument("--effort_scale", type=float, default=1.0, help="multiplier on the shadow profile limits")
parser.add_argument("--hand", default="dga", choices=["dga", "official"],
                    help="dga: DGA sr_grasp_description hand (assets/usd/shadowhand); official: IsaacLab's official Shadow "
                         "Hand with the same PD gains and real torque limits (grasps must be converted with "
                         "tools/convert_grasps_official.py)")
parser.add_argument("--stiffness", type=float, default=400.0)
parser.add_argument("--damping", type=float, default=40.0)
parser.add_argument("--friction", type=float, default=1.0)
parser.add_argument("--close_delta", type=float, default=0.3, help="rad added to flexion targets when closing")
parser.add_argument("--drill_mass", type=float, default=0.895)
parser.add_argument("--upright", action="store_true", default=True,
                    help="drill upright in world (battery down). Hand pose follows the grasp.")
parser.add_argument("--t_settle", type=float, default=0.3)
parser.add_argument("--t_close", type=float, default=0.7)
parser.add_argument("--t_hold", type=float, default=1.0)
parser.add_argument("--t_motor", type=float, default=2.0)
parser.add_argument("--dt", type=float, default=1.0 / 240.0)
parser.add_argument("--out", default="results.npz")
parser.add_argument("--record_envs", type=int, nargs="*", default=[], help="env ids to film (needs --enable_cameras)")
parser.add_argument("--video_dir", default=os.path.join(REPO, "videos"))
parser.add_argument("--video_fps", type=int, default=30)
parser.add_argument("--video_label", default=None, help="method name drawn on the videos")
parser.add_argument("--collision", default="convexDecomposition", help="drill USD variant: convexDecomposition | sdf")
# torque schedule
parser.add_argument("--schedule", default="const", choices=["const", "steps", "ramp"],
                    help="const: one torque per env (--torques). steps: piecewise-constant 'gear' profile per env, levels "
                         "drawn from --torques, switching at random times during the motor phase. ramp: torque rises linearly "
                         "from 0 to max(--torques) over the motor phase (--n_profiles identical copies; grasp capacity test)")
parser.add_argument("--n_profiles", type=int, default=4, help="steps: number of random profiles (shared by all grasps)")
parser.add_argument("--n_switch", type=int, default=3, help="steps: gear changes per profile")
parser.add_argument("--min_seg", type=float, default=0.6, help="steps: minimum segment length [s]")
parser.add_argument("--ramp", type=float, default=0.05, help="steps: transition time at a gear change [s]")
parser.add_argument("--seed", type=int, default=0)
# controller
parser.add_argument("--controller", default="static", choices=["static", "slip"],
                    help="static: fixed close target, full effort. slip: slip-reactive grip force (Romano et al. 2011 "
                         "style): raise the finger torque limit when the drill moves, decay toward --grip_low when still")
parser.add_argument("--ctrl_start", default="hold", choices=["hold", "motor"],
                    help="slip controller active from gravity release (hold) or only from motor onset (static grip before)")
parser.add_argument("--grip_low", type=float, default=0.4, help="slip: resting grip level (fraction of finger effort)")
parser.add_argument("--grip_up", type=float, default=0.25, help="slip: grip increase per detected slip event")
parser.add_argument("--grip_decay", type=float, default=0.5, help="slip: grip decrease per second while still")
parser.add_argument("--slip_w", type=float, default=0.3, help="slip: drill angular speed threshold [rad/s]")
parser.add_argument("--slip_v", type=float, default=0.02, help="slip: drill linear speed threshold [m/s]")
parser.add_argument("--grip_update", type=int, default=4, help="slip: controller period [sim steps]")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

# ------------------------------------------------------------------------------------------
import numpy as np
import torch

import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.actuators import ImplicitActuatorCfg
from omni.isaac.lab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from omni.isaac.lab.scene import InteractiveScene, InteractiveSceneCfg
from omni.isaac.lab.utils import configclass
from omni.isaac.lab.utils import math as M
from omni.isaac.lab.sensors import Camera, CameraCfg

A = os.path.join(REPO, "assets", "usd")
DRILL_Z = 0.6  # drill origin height above env origin

# Real Shadow Hand joint torque limits [Nm], from IsaacLab lab_assets/shadow_hand.py (OpenAI MJCF).
# That file indexes joints from 0 (J0 = distal); the DGA URDF indexes from 1, so IsaacLab Jk -> URDF J(k+1).
# URDF J1 (distal) is tendon-coupled on the real hand; here it is an independent joint, given the J2 limit.
SHADOW_EFFORT = {
    "WRJ2": 4.785, "WRJ1": 2.175,
    "(FF|MF|RF|LF)J(2|1)": 0.7245,
    "(FF|MF|RF)J(4|3)": 0.9,
    "LFJ(5|4|3)": 0.9,
    "THJ5": 2.3722, "THJ4": 1.45, "THJ(3|2)": 0.99, "THJ1": 0.81,
}


def make_profiles(levels, n_prof, n_motor):
    """Random piecewise-constant torque profiles: motor starts at the first level (0.1 s ramp), then --n_switch gear
    changes at random times (segments >= --min_seg), each to a different level, with a --ramp linear transition."""
    rng = np.random.default_rng(args.seed)
    min_seg = int(round(args.min_seg / args.dt)); ramp = max(1, int(round(args.ramp / args.dt)))
    seqs, switches = [], []
    for _ in range(n_prof):
        for _try in range(1000):
            cuts = np.sort(rng.choice(np.arange(min_seg, n_motor - min_seg), args.n_switch, replace=False))
            if np.all(np.diff(np.r_[0, cuts, n_motor]) >= min_seg):
                break
        lv = [rng.choice(levels)]
        for _k in range(args.n_switch):
            lv.append(rng.choice([l for l in levels if l != lv[-1]]))
        tgt = np.zeros(n_motor, dtype=np.float32)
        for k, (a, b) in enumerate(zip(np.r_[0, cuts], np.r_[cuts, n_motor])):
            tgt[a:b] = lv[k]
        seq = np.zeros(n_motor, dtype=np.float32); cur = 0.0
        start_ramp = int(round(0.1 / args.dt))
        for i in range(n_motor):
            r = start_ramp if i < start_ramp else ramp
            step = abs(lv[0]) / r if i < start_ramp else max(abs(np.diff(lv)).max() if len(lv) > 1 else 0, 1e-9) / ramp
            cur = min(cur + step, tgt[i]) if tgt[i] >= cur else max(cur - step, tgt[i])
            seq[i] = cur
        seqs.append(seq); switches.append([int(c) for c in cuts])
    return np.stack(seqs), switches


def _efforts(prefix_regex):
    if args.effort_profile == "uniform":
        return max(args.finger_effort, 5.0) if prefix_regex == "WR" else args.finger_effort
    return {k: v * args.effort_scale for k, v in SHADOW_EFFORT.items() if (k.startswith("WR") == (prefix_regex == "WR"))}


sys.path.insert(0, os.path.join(REPO, "rl"))
from common import official_hand_cfg, OFFICIAL_FLEX  # noqa: E402


@configclass
class SceneCfg(InteractiveSceneCfg):
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    hand = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Hand",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{A}/shadowhand/shadowhand.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=4),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.3)),
        actuators={
            "wrist": ImplicitActuatorCfg(joint_names_expr=["WRJ.*"], stiffness=args.stiffness * 5,
                                         damping=args.damping * 5, effort_limit=_efforts("WR")),
            "fingers": ImplicitActuatorCfg(joint_names_expr=["(FF|MF|RF|LF|TH)J.*"], stiffness=args.stiffness,
                                           damping=args.damping, effort_limit=_efforts("F")),
        },
    )
    if args.hand == "official":
        hand = official_hand_cfg("{ENV_REGEX_NS}/Hand", stiffness=args.stiffness, damping=args.damping)
    drill = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Drill",
        spawn=sim_utils.UsdFileCfg(
            usd_path=(f"{A}/drill/drill.usd" if args.collision == "convexDecomposition" else f"{A}/drill_{args.collision}/drill.usd"),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0, solver_position_iteration_count=16,
                                                         solver_velocity_iteration_count=4),
            mass_props=sim_utils.MassPropertiesCfg(mass=args.drill_mass),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, DRILL_Z)),
    )


def main():
    g = np.load(args.grasps)
    G = len(g["qpos"]) if args.num_grasps is None else min(args.num_grasps, len(g["qpos"]))
    torques = list(args.torques)
    n_motor = int(round(args.t_motor / args.dt))
    if args.schedule == "const":
        T = len(torques)
        tau_seq = np.zeros((T, n_motor), dtype=np.float32)
        for j, t in enumerate(torques):
            # same float32 product as the original per-step `ramp * tau` on GPU, so results stay bit-identical
            ramp = np.array([min(1.0, (i + 1) * args.dt / 0.1) for i in range(n_motor)]).astype(np.float32)
            tau_seq[j] = np.float32(t) * ramp
        switch_steps = [[] for _ in range(T)]
    elif args.schedule == "ramp":
        T = args.n_profiles
        lin = (np.arange(1, n_motor + 1) / n_motor * max(torques)).astype(np.float32)
        tau_seq = np.repeat(lin[None], T, 0)
        switch_steps = [[] for _ in range(T)]
    else:
        T = args.n_profiles
        tau_seq, switch_steps = make_profiles(torques, T, n_motor)
    N = G * T
    print(f"[info] {G} grasps x {T} {'torques' if args.schedule == 'const' else 'profiles'} = {N} envs")

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
        dt=args.dt, device=args.device, gravity=(0.0, 0.0, -9.81),
        physx=sim_utils.PhysxCfg(solver_type=1, bounce_threshold_velocity=0.2,
                                 gpu_max_rigid_contact_count=2**23, gpu_max_rigid_patch_count=2**21,
                                 gpu_collision_stack_size=2**28)))
    sim.set_camera_view([1.0, 1.0, 1.2], [0.0, 0.0, DRILL_Z])
    scene = InteractiveScene(SceneCfg(num_envs=N, env_spacing=1.0, replicate_physics=True))
    cams = {}
    for e in args.record_envs:
        cams[e] = Camera(CameraCfg(prim_path=f"/World/Cams/cam_{e}", update_period=0, height=960, width=1280,
                                   data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0,
                                   clipping_range=(0.01, 10.0))))
    frames = {e: [] for e in cams}
    if cams:  # render-only lighting (same as rl/eval.py): grey-blue backdrop + key light
        from pxr import Gf
        light = sim.stage.GetPrimAtPath("/World/light")
        light.GetAttribute("inputs:intensity").Set(700.0)
        light.GetAttribute("inputs:color").Set(Gf.Vec3f(0.42, 0.46, 0.52))
        key = sim_utils.DistantLightCfg(intensity=2200.0, angle=2.0)
        key.func("/World/KeyLight", key, orientation=(0.85, 0.25, -0.35, 0.3))
    sim.reset()
    hand, drill = scene["hand"], scene["drill"]
    dev = sim.device

    # ---- joint order mapping (DGA URDF order -> articulation order) ----
    dga_names = [str(n) for n in g["joint_names"]]
    art_names = hand.data.joint_names
    print("[info] articulation joints:", art_names)
    assert sorted(dga_names) == sorted(art_names), (dga_names, art_names)
    perm = [dga_names.index(n) for n in art_names]

    gi = torch.arange(N, device=dev) // T  # grasp index per env
    ti = torch.arange(N, device=dev) % T  # torque index per env
    tau_seq_t = torch.tensor(tau_seq, device=dev)  # [T, n_motor]
    tau = tau_seq_t[ti, -1]  # (const: the env's torque; steps: final level) -- used for labels only
    tau_now = torch.zeros(N, device=dev)

    qpos = torch.tensor(g["qpos"][:G], device=dev, dtype=torch.float32)[:, perm][gi]  # [N,24]
    hand_pos_m = torch.tensor(g["hand_pos"][:G], device=dev, dtype=torch.float32)[gi]  # mesh frame
    hand_rot_m = torch.tensor(g["hand_rot"][:G], device=dev, dtype=torch.float32)[gi]

    # ---- world placement: drill frame D (mesh frame) placed upright, hand = D * (hand pose in mesh frame) ----
    if args.upright:  # mesh y (battery->motor, i.e. up) -> world z, mesh z -> world -y
        R_wd = torch.tensor([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]], device=dev)
    else:
        R_wd = torch.eye(3, device=dev)
    q_wd = M.quat_from_matrix(R_wd).unsqueeze(0).repeat(N, 1)
    origins = scene.env_origins
    p_wd = origins + torch.tensor([0, 0, DRILL_Z], device=dev)
    p_wh = p_wd + (R_wd @ hand_pos_m.T).T
    q_wh = M.quat_from_matrix(R_wd.unsqueeze(0) @ hand_rot_m)

    # ---- close targets ----
    lim = hand.data.joint_limits.clone()  # [N,J,2]
    if args.hand == "official":
        flex = torch.tensor([OFFICIAL_FLEX.get(n, 0.0) for n in art_names], device=dev, dtype=torch.float32)  # signed
    else:
        flex = torch.tensor([any(n.startswith(p) for p in ["FFJ3", "FFJ2", "FFJ1", "MFJ3", "MFJ2", "MFJ1", "RFJ3", "RFJ2",
                                                              "RFJ1", "LFJ3", "LFJ2", "LFJ1", "THJ4", "THJ2", "THJ1"])
                             for n in art_names], device=dev, dtype=torch.float32)
    q_close = torch.clamp(qpos + args.close_delta * flex, lim[..., 0], lim[..., 1])

    # ---- friction ----
    for asset in (hand, drill):
        mat = asset.root_physx_view.get_material_properties()
        mat[..., 0] = args.friction
        mat[..., 1] = args.friction
        mat[..., 2] = 0.0
        asset.root_physx_view.set_material_properties(mat, torch.arange(N, dtype=torch.int32))

    # ---- reset state ----
    zeros6 = torch.zeros(N, 6, device=dev)
    hand.write_root_state_to_sim(torch.cat([p_wh, q_wh, zeros6], -1))
    hand.write_joint_state_to_sim(qpos, torch.zeros_like(qpos))
    hand.set_joint_position_target(qpos)
    drill.write_root_state_to_sim(torch.cat([p_wd, q_wd, zeros6], -1))
    scene.write_data_to_sim()

    for e, cam in cams.items():
        tgt = p_wd[e:e + 1]
        cam.set_world_poses_from_view(tgt + torch.tensor([[0.34, 0.32, 0.22]], device=dev), tgt)
    rec_every = max(1, int(round(1.0 / (args.video_fps * args.dt))))
    step_count = 0

    def grab(label):
        if not cams:
            return
        sim.render()
        for e, cam in cams.items():
            cam.update(args.dt)
            img = cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8).copy()
            if ref_pos is not None:
                dp_, dr_ = pose_err(); rot_, mv_ = float(dr_[e]), float(100 * dp_[e])
            else:
                rot_ = mv_ = 0.0
            frames[e].append((img, label, step_count * args.dt, float(tau_now[e]), rot_, mv_))

    mass = drill.root_physx_view.get_masses().to(dev).sum(-1)  # [N]
    print(f"[info] drill mass {mass[0].item():.3f} kg, friction {args.friction}, effort profile {args.effort_profile} "
          f"(uniform {args.finger_effort} Nm / shadow x{args.effort_scale})")
    eff = hand.root_physx_view.get_dof_max_forces()[0]
    print("[info] applied joint effort limits:", {n: round(float(v), 3) for n, v in zip(art_names, eff)}, flush=True)
    steps = {k: int(round(getattr(args, f"t_{k}") / args.dt)) for k in ["settle", "close", "hold", "motor"]}
    ref_pos = ref_quat = None
    rec = {}
    axis_rot = torch.zeros(N, device=dev)
    q_prev = None

    # ---- grip controller state ----
    fing = torch.tensor(["WR" not in n for n in art_names], device=dev)
    base_eff = hand.root_physx_view.get_dof_max_forces().to(dev).clone()  # [N,J]
    grip = torch.ones(N, device=dev)
    Kp = torch.where(fing, torch.tensor(args.stiffness, device=dev), torch.tensor(args.stiffness * 5, device=dev))
    Kd = torch.where(fing, torch.tensor(args.damping, device=dev), torch.tensor(args.damping * 5, device=dev))
    q_target = qpos.clone()
    stride = 4  # time-series logging stride [steps]
    log = {k: [] for k in ["tau", "w_axis", "grip", "effort", "axis_rot"]}
    track = {"pos": [], "rot": []}  # pose error vs the post-close reference, every `stride` steps of hold + motor
    eff_sum = {"hold": torch.zeros(N, device=dev), "motor": torch.zeros(N, device=dev)}

    def set_grip():
        lim_now = base_eff.clone()
        lim_now[:, fing] = base_eff[:, fing] * grip.unsqueeze(1)
        hand.write_joint_effort_limit_to_sim(lim_now)
        return lim_now

    lim_now = base_eff.clone()

    def finger_effort(lim_now):  # implicit-PD torque estimate, clipped to the current limit, summed over fingers
        t = Kp * (q_target - hand.data.joint_pos) - Kd * hand.data.joint_vel
        t = torch.maximum(torch.minimum(t, lim_now), -lim_now)
        return t[:, fing].abs().sum(-1)

    def drill_wrench(gravity_comp: bool, motor: float):
        q = drill.data.root_quat_w
        f_w = torch.zeros(N, 3, device=dev)
        if gravity_comp:
            f_w[:, 2] = mass * 9.81
        f_b = M.quat_rotate_inverse(q, f_w)
        t_b = torch.zeros(N, 3, device=dev)
        t_b[:, 0] = args.torque_sign * motor * tau_now
        drill.set_external_force_and_torque(f_b.unsqueeze(1), t_b.unsqueeze(1))

    def pose_err():
        dp = torch.norm(drill.data.root_pos_w - ref_pos, dim=-1)
        dr = torch.rad2deg(M.quat_error_magnitude(drill.data.root_quat_w, ref_quat))
        return dp, dr

    for phase in ["settle", "close", "hold", "motor"]:
        n = steps[phase]
        for i in range(n):
            if phase == "settle":
                q_target = qpos
                drill_wrench(True, 0.0)
            elif phase == "close":
                a = (i + 1) / n
                q_target = qpos + a * (q_close - qpos)
                drill_wrench(True, 0.0)
            elif phase == "hold":
                q_target = q_close
                drill_wrench(False, 0.0)
            else:
                q_target = q_close
                tau_now = tau_seq_t[ti, i]
                drill_wrench(False, 1.0)
            hand.set_joint_position_target(q_target)
            if args.controller == "slip" and phase in (("hold", "motor") if args.ctrl_start == "hold" else ("motor",)) and step_count % args.grip_update == 0:
                w = torch.norm(drill.data.root_ang_vel_w, dim=-1)
                v = torch.norm(drill.data.root_lin_vel_w, dim=-1)
                slip = (w > args.slip_w) | (v > args.slip_v)
                grip = torch.where(slip, grip + args.grip_up, grip - args.grip_decay * args.dt * args.grip_update)
                grip = grip.clamp(args.grip_low, 1.0)
                lim_now = set_grip()
            scene.write_data_to_sim()
            sim.step(render=not args.headless)
            scene.update(args.dt)
            step_count += 1
            if cams and step_count % rec_every == 0:
                grab(phase)
            if phase in ("hold", "motor"):
                eff_sum[phase] += finger_effort(lim_now)
                if i % stride == 0:
                    dp_, dr_ = pose_err()
                    track["pos"].append(dp_); track["rot"].append(dr_)
            if phase == "motor":  # integrate rotation about the chuck axis (body x)
                if i == 0:  # start counting at motor on (earlier versions also counted the hold-phase rotation)
                    q_prev = drill.data.root_quat_w.clone()
                qc = drill.data.root_quat_w
                dq = M.quat_mul(M.quat_conjugate(q_prev), qc)  # body-frame delta
                axis_rot += M.axis_angle_from_quat(dq)[:, 0]
                q_prev = qc.clone()
                if i % stride == 0:
                    w_b = M.quat_rotate_inverse(qc, drill.data.root_ang_vel_w)
                    log["tau"].append(tau_now.clone()); log["w_axis"].append(w_b[:, 0].clone())
                    log["grip"].append(grip.clone()); log["effort"].append(finger_effort(lim_now))
                    log["axis_rot"].append(axis_rot.clone())
        if phase == "close":
            ref_pos, ref_quat = drill.data.root_pos_w.clone(), drill.data.root_quat_w.clone()
            # hand state after closing, in the drill mesh frame (for tools/torque_capacity.py on the actual contacts)
            R_dw = M.matrix_from_quat(ref_quat).transpose(1, 2)  # world -> drill body (= mesh frame)
            rec["close_hand_pos_mesh"] = (R_dw @ (hand.data.root_pos_w - ref_pos).unsqueeze(-1)).squeeze(-1)
            rec["close_hand_rot_mesh"] = R_dw @ M.matrix_from_quat(hand.data.root_quat_w)
            rec["close_joint_pos"] = hand.data.joint_pos.clone()
            q_prev = ref_quat.clone()
            # sanity: drill moved during settle/close?
            rec["drift_close"] = torch.norm(ref_pos - p_wd, dim=-1)
        if phase in ("hold", "motor"):
            dp, dr = pose_err()
            rec[f"drop_{phase}"], rec[f"rot_{phase}"] = dp, dr
        print(f"[phase] {phase} done ({n} steps)", flush=True)
        if phase == "settle":
            # hand link origins in the drill mesh frame (for checking against DGA's own forward kinematics)
            bp = hand.data.body_pos_w - drill.data.root_pos_w.unsqueeze(1)
            rec["settle_body_pos_mesh"] = (R_wd.T.unsqueeze(0) @ bp.transpose(1, 2)).transpose(1, 2)
            rec["settle_joint_pos"] = hand.data.joint_pos.clone()
            e_root = torch.norm(hand.data.root_pos_w - p_wh, dim=-1)
            e_q = (hand.data.joint_pos - qpos).abs().max(-1).values
            print(f"[debug] hand root pos err: max {e_root.max():.4f} median {e_root.median():.4f} m | "
                  f"joint err median {e_q.median():.3f} rad")

    rec["axis_rot_motor"] = torch.rad2deg(axis_rot)
    rec["ts_pos_err"] = torch.stack(track["pos"], 1)          # [N, (hold+motor)/stride] metres
    rec["ts_rot_err"] = torch.stack(track["rot"], 1)          # degrees
    rec["max_pos_err"] = rec["ts_pos_err"].max(1).values
    rec["max_rot_err"] = rec["ts_rot_err"].max(1).values
    for k, v in log.items():
        rec[f"ts_{k}"] = torch.stack(v, 1)  # [N, n_motor/stride]
    rec["effort_hold"] = eff_sum["hold"] / max(steps["hold"], 1)
    rec["effort_motor"] = eff_sum["motor"] / max(steps["motor"], 1)
    ok_hold = (rec["drop_hold"] < 0.02) & (rec["rot_hold"] < 10.0) & (rec["drift_close"] < 0.05)
    ok_motor = ok_hold & (rec["drop_motor"] < 0.02) & (rec["rot_motor"] < 10.0)
    rec["success_hold"], rec["success_motor"] = ok_hold, ok_motor
    # strict: within 2 cm / 10 deg of the post-close pose at EVERY logged step from gravity release to motor end
    # (also requires the endpoint checks, so the sampled track cannot miss a violation at the last step)
    rec["success_strict"] = ok_motor & (rec["max_pos_err"] < 0.02) & (rec["max_rot_err"] < 10.0)
    out = {k: v.cpu().numpy() for k, v in rec.items()}
    if cams:
        import os, imageio, cv2
        os.makedirs(args.video_dir, exist_ok=True)
        for e, fr in frames.items():
            fn = f"{args.video_dir}/env{e}_grasp{gi[e].item()}_tau{tau[e].item():g}.mp4"
            w = imageio.get_writer(fn, fps=args.video_fps, codec="libx264", bitrate="2000k", quality=None)
            name = args.video_label or f"grasp {gi[e].item()}"
            for img, label, st, tq, rot_, mv_ in fr:
                bad = rot_ >= 10 or mv_ >= 2
                k = img.shape[1] / 640
                lines = [(name, (255, 255, 255), 0.75),
                         (f"t={st:4.2f}s  {'MOTOR ON' if label == 'motor' else label}  torque={tq:.2f} Nm", (255, 255, 255), 0.6),
                         (f"rot {rot_:5.1f} deg  move {mv_:4.2f} cm" + ("  (over limit)" if bad else ""),
                          (255, 80, 80) if bad else (255, 255, 255), 0.6)]
                for j, (txt, c_, sz) in enumerate(lines):
                    y = int((28 + 27 * j) * k)
                    cv2.putText(img, txt, (int(10 * k), y), cv2.FONT_HERSHEY_SIMPLEX, sz * k, (0, 0, 0), int(5 * k))
                    cv2.putText(img, txt, (int(10 * k), y), cv2.FONT_HERSHEY_SIMPLEX, sz * k, c_, max(1, int(2 * k)))
                w.append_data(img)
            w.close()
            print(f"[video] {fn}")
    out.update(tau_seq=tau_seq, ts_stride=stride, profile_idx=ti.cpu().numpy(),
               switch_steps=np.array([np.pad(np.array(s_, dtype=int), (0, max(1, args.n_switch) - len(s_)), constant_values=-1)
                                      for s_ in switch_steps]),
               grasp_idx=gi.cpu().numpy(), torque=tau.cpu().numpy(), args=str(vars(args)),
               body_names=np.array(hand.data.body_names), joint_names_art=np.array(art_names))
    np.savez(args.out, **out)

    # ---- summary ----
    print("\n================ SUMMARY ================")
    eff_desc = f"{args.finger_effort} Nm" if args.effort_profile == "uniform" else f"shadow x{args.effort_scale}"
    print(f"grasps={G} friction={args.friction} effort={eff_desc} close_delta={args.close_delta}")
    sh = out["success_hold"].reshape(G, T)[:, 0]
    print(f"hold success (no motor): {sh.sum()}/{G}  ({100 * sh.mean():.1f}%)")
    for j in range(T):
        m = (out["profile_idx"] == j)
        sm = out["success_motor"][m]
        ar = np.abs(out["axis_rot_motor"][m][out["success_hold"][m]])
        med = np.median(ar) if len(ar) else float("nan")
        label = f"tau={torques[j]:5.2f} Nm" if args.schedule == "const" else \
            f"profile {j} ({'->'.join(f'{tau_seq[j][(a + b) // 2]:g}' for a, b in zip([0] + switch_steps[j], switch_steps[j] + [n_motor]))})"
        print(f"  {label} : motor success {sm.sum():3d}/{G} ({100 * sm.mean():5.1f}%) | "
              f"median |axis rot| among held = {med:6.2f} deg | mean finger effort {out['effort_motor'][m].mean():5.2f} Nm", flush=True)
    print(f"saved -> {args.out}", flush=True)
    import sys; sys.stdout.flush()
    app.close()


if __name__ == "__main__":
    main()
