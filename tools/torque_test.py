"""Static torque-tolerance test of DGA grasps (no learning, no filtering, no takeover logic).

Every grasp, K copies:
  0.0-0.3 s  hand at the DGA pose, drill weight compensated
  0.3-1.0 s  joint targets move from the DGA pose toward the closed pose: flexion joints + delta (squeeze, the
             standard grasp-evaluation step; delta is the only protocol parameter and is varied in a sensitivity test)
  1.0 s      gravity on (unless --weightless); the pose at this moment is the reference
  1.5-5.5 s  motor reaction torque about the chuck axis (--torque_axis x; y / z: the other object axes) rises linearly 0 -> --tau_max (sign --sign)
Joint targets stay at the closed pose (static grip, real Shadow Hand torque limits).
Tolerance = motor torque when the drill first leaves 2 cm / 10 deg of its reference pose (0 if that happens before the
torque starts, tau_max if never). Optionally logs the contact force on every hand body during the run.

usage (IsaacLab dir): ./isaaclab.sh -p <repo>/tools/torque_test.py --grasps g.npz --out r.npz [--sign -1] [--weightless]
                       [--delta 0.3] [--copies 4] [--log_forces]
"""
import argparse, os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "rl"))
try:   # recording needs omni.replicator: pre-import the site-packages botocore/s3transfer pair (as rl/eval.py)
    import botocore, botocore.httpchecksum, s3transfer, boto3  # noqa: F401
except Exception:
    pass
from omni.isaac.lab.app import AppLauncher
ap = argparse.ArgumentParser()
ap.add_argument("--grasps", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--sign", type=float, default=1.0)
ap.add_argument("--torque_axis", default="x", choices=["x", "y", "z"], help="object-frame axis of the reaction torque (x: chuck axis, all experiments to 2026-12-19; y: along the handle; z: nodding)")
ap.add_argument("--axis_key", default="", help="per-grasp torque direction: key of an [G, 3] array (object frame) in --grasps; overrides --torque_axis (mixed-axis test, A8.57)")
ap.add_argument("--rotate_dps", type=float, default=0.0, help="with --axis_key: the torque direction turns about the object z axis at this rate [deg/s] from torque onset (rotating-direction test, A8.60)")
ap.add_argument("--weightless", action="store_true")
ap.add_argument("--delta", type=float, default=0.3)
ap.add_argument("--copies", type=int, default=4)
ap.add_argument("--tau_max", type=float, default=5.0)
ap.add_argument("--log_forces", action="store_true")
ap.add_argument("--log_q", action="store_true", help="also save the hand joint positions at torque onset and at the end, the "
                "joint limits and the joint names (are fingers at their limits?)")
ap.add_argument("--effort", type=float, default=0.0, help="allegro / leap: override all joint torque limits [N m]")
ap.add_argument("--thumb_effort", type=float, default=0.0, help="allegro / leap: override the thumb joints' torque limit [N m]")
ap.add_argument("--t_on", type=float, default=0.0, help="diagnosis: torque onset [s] (0 = 1.5; closing ends at 1.0, weight fully on at 1.3)")
ap.add_argument("--sim_dt", type=float, default=0.0, help="diagnosis: physics time step [s] (0 = the cfg's 1/240)")
ap.add_argument("--solver_iters", type=int, default=0, help="diagnosis: solver position iterations (hand + object; 0 = 16)")
ap.add_argument("--inertia_scale", type=float, default=0.0, help="diagnosis: multiply the hand's link inertias (0 = off)")
ap.add_argument("--nonflex_stiffness", type=float, default=0.0, help="leap diagnosis: stiffness of the joints outside the squeeze")
ap.add_argument("--squeeze_dirs", default="v2", choices=["v1", "v2"], help="closing directions of the squeeze (v1: experiments before 2026-12-10 19:30)")
ap.add_argument("--hold_drill", action="store_true", help="drill held at its initial pose until the close phase ends")
ap.add_argument("--bench", action="store_true", help="torque bench: weightless, drill held until 1.0 s, then it can only "
                "rotate about the chuck axis (no drops, pure torque); tolerance = torque at 10 deg rotation")
ap.add_argument("--target", default="", help="grasp file whose qpos is the close target (replaces --delta)")
ap.add_argument("--k_scale", type=float, default=1.0, help="hand stiffness x k_scale (damping x sqrt)")
ap.add_argument("--hand", default="official", choices=["official", "dga", "allegro", "leap", "dex3", "mano"], help="simulated hand model (dga: the "
                "sr_grasp_description hand the DGA grasps were generated with; grasps must then be in DGA format)")
ap.add_argument("--object", default="drill", help="drill | cylinder:<radius>:<height> (plain handle)")
ap.add_argument("--object_friction", type=float, nargs=2, default=None, help="object static/dynamic friction")
ap.add_argument("--hand_friction", type=float, nargs=2, default=None, help="hand static/dynamic friction (PhysX averages hand and "
                "object friction: a frictionless contact needs both at 0)")
ap.add_argument("--gravity_ramp", type=float, default=0.0, help="free + weightless while closing, then fade the weight in over this time [s]")
ap.add_argument("--force_dir", type=float, nargs=3, default=None, help="static test: ramp a world-frame force [N] "
                "along this direction instead of the torque (--tau_max is then the max force)")
ap.add_argument("--t_ramp", type=float, default=4.0, help="duration of the 0 -> tau_max ramp [s]")
ap.add_argument("--mass", type=float, default=0.0, help="drill mass override [kg] (0 = real 0.895 kg)")
ap.add_argument("--open", type=float, default=0.0, help="pregrasp: flexion joints opened by this much at the start [rad]")
ap.add_argument("--record_envs", type=int, nargs="*", default=[], help="env ids to film (env = grasp * copies + copy)")
ap.add_argument("--video_dir", default="videos")
ap.add_argument("--video_labels", nargs="*", default=[], help="one title line per recorded env (default: grasp id)")
ap.add_argument("--cam_offsets", type=float, nargs="*", default=[0.2, 0.18, 0.12], help="camera position relative to "
                "--cam_center [m, world frame]; 3 numbers per recorded env, cycled")
ap.add_argument("--cam_center", type=float, nargs=3, default=[0.0, 0.0, 0.0], help="look-at point, object frame [m]")
ap.add_argument("--video_speed", type=int, default=1, help="playback speed-up (1 = real time at 30 fps)")
ap.add_argument("--cam_res", type=int, nargs=2, default=[960, 720])
ap.add_argument("--object_color", type=float, nargs=3, default=None, help="render only: colour of a usd: object (stills)")
ap.add_argument("--env_spacing", type=float, default=0.0, help="> 0: distance between envs [m] (stills: keep the neighbours out of view)")
ap.add_argument("--cam_aim", default="object", choices=["object", "hand"], help="look-at point: --cam_center on the object, "
                "or the mean of the hand's link positions after the first step (stills of the grasp)")
ap.add_argument("--snap_at", type=float, default=0.0, help="> 0: save a clean PNG (no text) per recorded env at this time [s], "
                "and no video")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args(); args.headless = True
if args.record_envs:
    args.enable_cameras = True
app = AppLauncher(args).app
import math
import numpy as np, torch
from drill_env import DrillEnv, DrillEnvCfg

cfg = DrillEnvCfg(); cfg.hand = args.hand; cfg.grasps = args.grasps; cfg.obs_mode = "proprio"
cfg.policy_start = "close"            # zero action from the end of the close phase = static grip
cfg.close_delta = args.delta; cfg.weightless = args.weightless; cfg.torque_sign = args.sign; cfg.torque_axis = "xyz".index(args.torque_axis)
cfg.filter_env_collisions = True; cfg.terminate_on_fail = False; cfg.contact_report = args.log_forces; cfg.squeeze_dirs = args.squeeze_dirs
cfg.effort_override = args.effort; cfg.thumb_effort_override = args.thumb_effort; cfg.nonflex_stiffness = args.nonflex_stiffness
cfg.solver_iters = args.solver_iters; cfg.inertia_scale = args.inertia_scale
if args.sim_dt:
    cfg.sim.dt = args.sim_dt
cfg.hold_drill_until_release = args.hold_drill; cfg.pregrasp_open = args.open
cfg.grasps_target = args.target; cfg.k_scale = args.k_scale; cfg.drill_mass = args.mass; cfg.object = args.object; cfg.gravity_ramp_s = args.gravity_ramp
if args.force_dir:
    cfg.eval_force_dir = tuple(args.force_dir)
if args.object_friction:
    cfg.object_friction = tuple(args.object_friction)
if args.hand_friction:
    cfg.hand_friction = tuple(args.hand_friction)
if args.bench:
    cfg.torque_bench = cfg.weightless = cfg.hold_drill_until_release = True
    cfg.scene.replicate_physics = False  # each env's bench joint has its own world anchor
cfg.eval_mode = True; cfg.eval_profiles = args.copies; cfg.eval_t_on = 1.5; cfg.eval_t_motor = args.t_ramp
if args.t_on:
    cfg.eval_t_on = args.t_on
cfg.eval_ramp_max = args.tau_max; cfg.eval_levels = (args.tau_max,)
G = len(np.load(args.grasps)["qpos"]); N = G * args.copies; cfg.scene.num_envs = N
cfg.record_envs = tuple(args.record_envs); cfg.cam_res = tuple(args.cam_res)
if args.object_color:
    cfg.object_color = tuple(args.object_color)
if args.env_spacing:
    cfg.scene.env_spacing = args.env_spacing
cfg.episode_length_s = cfg.eval_t_on + cfg.eval_t_motor + 0.5
env = DrillEnv(cfg); env.reset()
if args.axis_key:   # per-grasp unit direction, one row per env (env = grasp * copies + copy)
    _ax = np.asarray(np.load(args.grasps)[args.axis_key], np.float32); _ax = _ax / np.linalg.norm(_ax, axis=1, keepdims=True)
    env.torque_dirs = torch.tensor(np.repeat(_ax, args.copies, 0), device=env.device)
if args.rotate_dps:
    assert args.axis_key, "--rotate_dps needs --axis_key (start direction per grasp)"
    _u0 = env.torque_dirs.clone(); _w = math.radians(args.rotate_dps)
frames = {e: [] for e in args.record_envs}
def aim_cams():   # static cameras aimed at the object's look-at point at its initial pose, or at the hand
    from omni.isaac.lab.utils import math as M
    _cc = torch.tensor([args.cam_center], device=env.device)
    for j, (e, cam) in enumerate(env.cams.items()):
        if args.cam_aim == "hand":
            tgt = env.hand.data.body_pos_w[e].mean(0, keepdim=True)
        else:
            tgt = env.drill.data.root_pos_w[e:e + 1] + M.quat_apply(env.drill.data.root_quat_w[e:e + 1], _cc)
        o = args.cam_offsets[3 * (j % (len(args.cam_offsets) // 3)):][:3]
        cam.set_world_poses_from_view(tgt + torch.tensor([o], device=env.device), tgt)
if frames and args.cam_aim == "object":
    aim_cams()
snapped = set()
rec_every = 2 * args.video_speed   # env step 1/60 s -> 30 sim-frames per s, x speed
views = []
if args.log_forces:
    views = [env.sim.physics_sim_view.create_rigid_contact_view(f"/World/envs/env_*/Hand/{n}", filter_patterns=["/World/envs/env_*/Drill"])
             for n in env.hand.body_names]
dt = env.step_dt; n_steps = int(round((cfg.eval_t_on + cfg.eval_t_motor) / dt))
k_rel = int(round(1.0 / dt)); k_on = int(round(cfg.eval_t_on / dt))
pos, rot, tau, frc, ftau = [], [], [], [], []
q_on, q_end = [], []
with torch.inference_mode():
    for t in range(n_steps):
        if args.rotate_dps:   # direction at the start of this step: u0 turned by w * (time since torque onset) about z
            _a = _w * max(0.0, t * dt - cfg.eval_t_on); _c, _s = math.cos(_a), math.sin(_a)
            env.torque_dirs = torch.stack([_c * _u0[:, 0] - _s * _u0[:, 1], _s * _u0[:, 0] + _c * _u0[:, 1], _u0[:, 2]], 1)
        env.step(torch.zeros(N, 29, device=env.device))
        if frames and t == 0 and args.cam_aim == "hand":
            aim_cams()
        if frames and args.snap_at and (t + 1) * dt >= args.snap_at - 0.25 and not snapped:   # snapshot: render every step for ~0.25 s first
            import cv2
            for e, cam in env.cams.items():
                cam.update(dt)
                if (t + 1) * dt >= args.snap_at:
                    os.makedirs(args.video_dir, exist_ok=True); fn = f"{args.video_dir}/snap_env{e}.png"
                    cv2.imwrite(fn, cv2.cvtColor(cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype("uint8"), cv2.COLOR_RGB2BGR))
                    print(f"[snap] {fn}", flush=True)
            if (t + 1) * dt >= args.snap_at:
                snapped.add(1)
        elif frames and not args.snap_at and t % rec_every == 0:
            dp_, aa_ = env._drill_err(); st = (t + 1) * dt
            for e, cam in env.cams.items():
                cam.update(dt * rec_every)
                img = cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype("uint8").copy()
                on = t + 1 >= k_rel
                frames[e].append((img, (st, "close" if st < 1.0 else "hold" if st < cfg.eval_t_on else "TORQUE ON", float(env.tau_now[e]),
                                        float(torch.rad2deg(aa_[e].norm())) if on else 0.0, float(100 * dp_[e].norm()) if on else 0.0)))
        if args.log_q and t + 1 in (k_on, n_steps):
            (q_on if t + 1 == k_on else q_end).append(env.hand.data.joint_pos.clone())
        if t + 1 >= k_rel:
            dp, aa = env._drill_err()
            pos.append(dp.norm(dim=-1)); rot.append(torch.rad2deg(aa.norm(dim=-1))); tau.append(env.tau_now.clone())
            if views and (t + 1) % 3 == 0:
                frc.append(torch.stack([v.get_contact_force_matrix(env.physics_dt)[:, 0, :].norm(dim=-1).to(env.device) for v in views], 1))
                ftau.append(env.tau_now.clone())
pos, rot, tau = torch.stack(pos, 1).cpu().numpy(), torch.stack(rot, 1).cpu().numpy(), torch.stack(tau, 1).cpu().numpy()
bad = (pos >= 0.02) | (rot >= 10.0)
first = np.where(bad.any(1), bad.argmax(1), -1)
tol = np.full(N, args.tau_max, np.float32)
fail = first >= 0
tol[fail] = tau[np.arange(N), np.maximum(first, 0)][fail]          # 0 before the motor starts (tau = 0)
out = dict(tolerance=tol, grasp_idx=np.arange(N) // args.copies, first_fail_row=first, rows_before_motor=k_on - k_rel + 1,
           max_rot=rot.max(1), max_pos=pos.max(1), args=str(vars(args)))
if frc:
    out.update(contact_force=torch.stack(frc, 1).cpu().numpy().astype(np.float16), body_names=np.array(env.hand.body_names),
               force_tau=torch.stack(ftau, 1).cpu().numpy())
out["torque_axis"] = args.torque_axis
if args.log_q:
    out.update(q_on=q_on[0].cpu().numpy(), q_end=q_end[0].cpu().numpy(), q_lim=env.hand.data.joint_limits[0].cpu().numpy(),
               q_names=np.array(env.hand.joint_names))
if args.axis_key:
    out["torque_dirs"] = np.load(args.grasps)[args.axis_key]
np.savez(args.out, **out)
if frames and not args.snap_at:
    import imageio, cv2
    os.makedirs(args.video_dir, exist_ok=True)
    for j, (e, fr) in enumerate(frames.items()):
        fn = f"{args.video_dir}/env{e}_g{e // args.copies}.mp4"
        lab = args.video_labels[j] if j < len(args.video_labels) else f"grasp {e // args.copies}"
        w = imageio.get_writer(fn, fps=30, codec="libx264", bitrate="3000k", quality=None, macro_block_size=8)
        for img, (st, phase, tq, rt, ps) in fr:
            bad = rt >= 10 or ps >= 2; k = img.shape[1] / 640
            for i, (txt, c_, sz) in enumerate([(lab, (255, 255, 255), 0.6),
                                               (f"t={st:5.2f}s  {phase}  torque={tq:5.2f} Nm  (Q={tol[e]:.2f})", (255, 255, 255), 0.5),
                                               (f"rot {rt:5.1f} deg  move {ps:4.2f} cm" + ("  (over limit)" if bad else ""), (255, 80, 80) if bad else (255, 255, 255), 0.5)]):
                y = int((24 + 22 * i) * k)
                cv2.putText(img, txt, (int(8 * k), y), cv2.FONT_HERSHEY_SIMPLEX, sz * k, (0, 0, 0), int(4 * k))
                cv2.putText(img, txt, (int(8 * k), y), cv2.FONT_HERSHEY_SIMPLEX, sz * k, c_, max(1, int(1.5 * k)))
            w.append_data(img)
        w.close(); print(f"[video] {fn}", flush=True)
g = out["grasp_idx"]; tg = np.array([np.median(tol[g == i]) for i in range(G)])
print(f"[torque_test] {G} grasps x {args.copies}: median tolerance {np.median(tg):.2f} Nm, held the weight "
      f"{100 * np.mean(tg > 0):.0f}%, >= 1 Nm {100 * np.mean(tg >= 1):.0f}% -> {args.out}", flush=True)
app.close()
