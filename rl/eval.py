"""Evaluate a drill-holding policy on the fixed protocol (29 grasps x 4 gear-change profiles, as drill_test.py
--schedule steps --torques 0.05 0.1 0.2 0.3 --n_profiles 4 --n_switch 3 --t_motor 4). Writes an npz readable by
tools/eval_schedule.py.
Usage (from the IsaacLab dir):
  ./isaaclab.sh -p <repo>/rl/eval.py --variant mlp --ckpt <run>/model_1500.pt --out res_rl/mlp.npz
  ./isaaclab.sh -p <repo>/rl/eval.py --zero_action --out res_rl/zero.npz      # static baseline inside the RL env
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Recording needs omni.replicator; pre-import the site-packages botocore/s3transfer pair so Kit's older prebundled
# botocore does not get mixed with the newer s3transfer (same workaround as sim/drill_test.py).
try:
    import botocore, botocore.httpchecksum, s3transfer, boto3  # noqa: F401
except Exception:
    pass
from omni.isaac.lab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="mlp", choices=["mlp", "lstm", "oracle", "rma_teacher", "rma"])
ap.add_argument("--hand", default="dga", choices=["dga", "official"])
ap.add_argument("--obs_mode", default="full", choices=["full", "proprio"])
ap.add_argument("--oracle_tau", default="true", choices=["true", "zero"], help="diagnostic: feed the oracle torque 0")
ap.add_argument("--policy_start", default="close", choices=["close", "motor", "stable"])
ap.add_argument("--grasps", default=None, help="grasp file (default: the hand's baseline set)")
ap.add_argument("--ckpt", default=None, help="rsl_rl checkpoint; for --variant rma: the rma_adapt.pt file")
ap.add_argument("--stochastic", action="store_true", help="diagnostic: sample actions from the policy distribution (as in training)")
ap.add_argument("--zero_action", action="store_true", help="= --scripted zero")
ap.add_argument("--scripted", default=None, choices=["zero", "squeeze", "slip"],
                help="rule-based baselines in the RL env (same env layout as the policies): zero = B2 static grip, "
                     "squeeze = B3 (every flexion joint +0.3 rad further, full grip), slip = B4 (drill_test.py slip rule "
                     "on the 5 grip levels)")
ap.add_argument("--slip_w", type=float, default=0.3); ap.add_argument("--slip_v", type=float, default=0.02)
ap.add_argument("--grip_low", type=float, default=0.4); ap.add_argument("--grip_up", type=float, default=0.25)
ap.add_argument("--grip_decay", type=float, default=0.5)
ap.add_argument("--levels", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3])
ap.add_argument("--profiles", type=int, default=4)
ap.add_argument("--pairs", action="store_true", help="single gear change: all ordered level pairs, switch at --switch_s")
ap.add_argument("--switch_s", type=float, default=2.0, help="--pairs: switch time after motor onset [s]")
ap.add_argument("--filter_env_collisions", action="store_true")
ap.add_argument("--gcomp_after_takeover", action="store_true", help="diagnostic: no drill weight between takeover and motor onset")
ap.add_argument("--motor_flag", action="store_true", help="policy observes whether the motor is on (0/1)")
ap.add_argument("--log_actions", action="store_true", help="save the applied action and joint offsets every control step")
ap.add_argument("--weightless", action="store_true", help="keep the drill's weight compensated (torque only)")
ap.add_argument("--reref_at_motor", action="store_true", help="pose error after motor onset relative to the onset pose")
ap.add_argument("--close_delta", type=float, default=None, help="extra flexion added when closing [rad] (default 0.3)")
ap.add_argument("--torque_sign", type=float, default=1.0, help="+1 / -1: direction of the motor torque")
ap.add_argument("--ablate_finger", type=int, default=-1, help="scripted zero: from motor onset, finger k (0 FF 1 MF 2 RF 3 LF 4 TH) at the minimum grip (10%%)")
ap.add_argument("--ramp", type=float, default=0.0, help="capacity test: torque 0 -> RAMP N·m linearly over the motor run")
ap.add_argument("--seed", type=int, default=0, help="profile seed (0 = same profiles as drill_test.py)")
ap.add_argument("--out", required=True)
ap.add_argument("--record_envs", type=int, nargs="*", default=[], help="env ids to film")
ap.add_argument("--video_dir", default=None)
ap.add_argument("--label", default=None, help="method name drawn on the videos")
ap.add_argument("--cam_offset", type=float, nargs=3, default=None, help="camera position relative to the drill [m]")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
if args.zero_action:
    args.scripted = "zero"
args.zero_action = args.scripted is not None  # no network
if args.record_envs:
    args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np, torch
from omni.isaac.lab.utils import math as M
from drill_env import DrillEnv, DrillEnvCfg
from common import REPO

cfg = DrillEnvCfg()
cfg.variant = "rma_teacher" if args.variant == "rma" else args.variant
cfg.hand = args.hand
cfg.obs_mode = args.obs_mode
cfg.oracle_tau = args.oracle_tau
NB = (125 if args.obs_mode == "proprio" else 113) + int(args.motor_flag)  # base policy observation size
if args.hand == "official":
    cfg.grasps = f"{REPO}/grasps/official_handle_baseline.npz"
if args.grasps:
    cfg.grasps = args.grasps
cfg.policy_start = args.policy_start
cfg.eval_mode = True
cfg.eval_levels = tuple(args.levels)
if args.pairs:
    args.profiles = len(args.levels) * (len(args.levels) - 1)
cfg.eval_profiles = args.profiles
cfg.eval_pairs = args.pairs
cfg.eval_switch_s = args.switch_s
cfg.filter_env_collisions = args.filter_env_collisions
cfg.eval_ramp_max = args.ramp
cfg.weightless = args.weightless
cfg.torque_sign = args.torque_sign
cfg.reref_at_motor = args.reref_at_motor
if args.close_delta is not None:
    cfg.close_delta = args.close_delta
cfg.gcomp_after_takeover = args.gcomp_after_takeover
cfg.motor_flag_obs = args.motor_flag
cfg.eval_seed = args.seed
cfg.terminate_on_fail = False
cfg.record_envs = tuple(args.record_envs)
if args.cam_offset:
    cfg.cam_offset = tuple(args.cam_offset)
G = len(np.load(cfg.grasps)["qpos"])
cfg.scene.num_envs = G * args.profiles
cfg.episode_length_s = cfg.eval_t_on + cfg.eval_t_motor + 1.0  # no auto-reset inside the evaluated window
env = DrillEnv(cfg)
dev = env.device
obs_dict, _ = env.reset()
frames = {e: [] for e in args.record_envs}
for e, cam in env.cams.items():  # same viewpoint as sim/drill_test.py
    tgt = env.scene.env_origins[e:e + 1] + torch.tensor([[0, 0, 0.6]], device=dev)
    cam.set_world_poses_from_view(tgt + torch.tensor([list(cfg.cam_offset)], device=dev), tgt)
label = args.label or ({"zero": "B2 static grip", "squeeze": "B3 full squeeze", "slip": "B4 slip-reactive"}[args.scripted]
                       if args.scripted else args.variant)

policy = None
use_wrapper = False
if args.variant == "rma" and not args.zero_action:
    import rma
    from rma import RMAActorCritic, AdaptationModule, N_BASE, N_PRIV, N_ACT, HIST
    from rsl_rl.modules.normalizer import EmpiricalNormalization
    ad = torch.load(args.ckpt, map_location=dev); ck = torch.load(ad["teacher"], map_location=dev)
    teacher = RMAActorCritic(NB + N_PRIV, 116, N_ACT, actor_hidden_dims=[256, 256, 128],
                             critic_hidden_dims=[256, 256, 128], activation="elu", init_noise_std=0.3).to(dev)
    teacher.load_state_dict(ck["model_state_dict"]); teacher.eval()
    norm = EmpiricalNormalization(shape=[NB + N_PRIV], until=1e8).to(dev); norm.load_state_dict(ck["obs_norm_state_dict"]); norm.eval()
    phi = AdaptationModule(n_in=NB + N_ACT).to(dev); phi.load_state_dict(ad["phi"]); phi.eval()

    class Student:  # RMA student: z_hat from 0.5 s of history, never sees the privileged part of the obs
        def __init__(self):
            self.h = torch.zeros(env.num_envs, HIST, NB + N_ACT, device=dev)
            self.prev = torch.zeros(env.num_envs, N_ACT, device=dev)
        def __call__(self, obs_policy):
            o = norm(obs_policy)[:, :NB]
            self.h = torch.cat([self.h[:, 1:], torch.cat([o, self.prev], -1).unsqueeze(1)], 1)
            a = teacher.actor.act_with_z(o, phi(self.h)); self.prev = a.clone(); return a
    policy = Student()
    obs = obs_dict["policy"]
elif not args.zero_action:
    use_wrapper = True
    if args.variant == "rma_teacher":
        import rma; rma.register()
    from rsl_rl.runners import OnPolicyRunner
    from omni.isaac.lab_tasks.utils.wrappers.rsl_rl import RslRlVecEnvWrapper
    wenv = RslRlVecEnvWrapper(env)
    pol = {"class_name": {"lstm": "ActorCriticRecurrent", "rma_teacher": "RMAActorCritic"}.get(args.variant, "ActorCritic"),
           "init_noise_std": 0.3,
           "actor_hidden_dims": [256, 256, 128], "critic_hidden_dims": [256, 256, 128], "activation": "elu"}
    if args.variant == "lstm":
        pol.update(rnn_type="lstm", rnn_hidden_size=256, rnn_num_layers=1)
    tc = {"seed": 0, "num_steps_per_env": 24, "max_iterations": 0, "empirical_normalization": True, "save_interval": 100,
          "experiment_name": "eval", "run_name": "", "logger": "tensorboard", "policy": pol,
          "algorithm": {"class_name": "PPO", "value_loss_coef": 1.0, "use_clipped_value_loss": True, "clip_param": 0.2,
                        "entropy_coef": 0.0, "num_learning_epochs": 1, "num_mini_batches": 1, "learning_rate": 1e-4,
                        "schedule": "fixed", "gamma": 0.99, "lam": 0.95, "desired_kl": 0.01, "max_grad_norm": 1.0}}
    runner = OnPolicyRunner(wenv, tc, log_dir=None, device=dev)
    runner.load(args.ckpt)
    policy = runner.get_inference_policy(device=dev)
    if args.stochastic:
        _ac = runner.alg.actor_critic
        _norm = runner.obs_normalizer if hasattr(runner, "obs_normalizer") else (lambda x: x)
        policy = lambda o: _ac.act(_norm(o))
    obs, _ = wenv.get_observations()  # wrapper reset the env again; start from this state

N = env.num_envs
n_steps = int(round((cfg.eval_t_on + cfg.eval_t_motor) / env.step_dt))
on_step = int(round(cfg.eval_t_on / env.step_dt))
log = {k: [] for k in ["tau", "w_axis", "effort", "axis_rot"]}
axis_rot = torch.zeros(N, device=dev); q_prev = None; hold_ok = None
track_pos, track_rot, track_act = [], [], []
act_log, dq_log = [], []  # pose error vs the post-close reference, every control step after gravity release
eff_sum = torch.zeros(N, device=dev); n_eff = 0
grip = torch.ones(N, device=dev)  # scripted slip baseline state


def scripted_action():
    act = torch.zeros(N, 29, device=dev)
    active = env._active().unsqueeze(1)  # the env also zeroes inactive actions; keep the rule's state in sync
    if args.scripted == "squeeze":
        act[:, :24] = env.flex.unsqueeze(0)
    elif args.scripted == "slip":
        global grip
        w = env.drill.data.root_ang_vel_w.norm(dim=-1); v = env.drill.data.root_lin_vel_w.norm(dim=-1)
        slip = (w > args.slip_w) | (v > args.slip_v)
        upd = torch.where(slip, grip + args.grip_up, grip - args.grip_decay * env.step_dt).clamp(args.grip_low, 1.0)
        grip = torch.where(active[:, 0], upd, grip)
        act[:, 24:] = (grip - 1.0).unsqueeze(1)
    if args.ablate_finger >= 0:
        act[:, 24 + args.ablate_finger] = torch.where(env._motor_on(), -1.0, 0.0)
    return torch.where(active, act, torch.zeros_like(act))
with torch.inference_mode():
    for t in range(n_steps):
        if policy is None:
            act = scripted_action()
            env.step(act)
        elif use_wrapper:
            act = policy(obs)
            obs, _, _, _ = wenv.step(act)
        else:
            act = policy(obs)
            obs = env.step(act)[0]["policy"]
        dp, aa = env._drill_err()
        if env.cams and t % 2 == 0:  # 30 fps video
            for e, cam in env.cams.items():
                cam.update(env.step_dt * 2)
                img = cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype("uint8").copy()
                st = t * env.step_dt
                phase = "settle" if st < 0.3 else "close" if st < 1.0 else "hold" if st < cfg.eval_t_on else "MOTOR ON"
                info = (st, phase, float(env.tau_now[e]), float(torch.rad2deg(aa[e].norm())) if env.ref_set[e] else 0.0,
                        float(100 * dp[e].norm()) if env.ref_set[e] else 0.0)
                frames[e].append((img, info))
        if bool(env.ref_set.all()):
            track_pos.append(dp.norm(dim=-1)); track_rot.append(torch.rad2deg(aa.norm(dim=-1)))
            track_act.append(env._active().clone())
            if args.log_actions:
                act_log.append(env.actions.clone()); dq_log.append((env.hand.data.joint_pos - env.q_close).clone())
        if t + 1 == on_step:  # end of the hold phase (1 s of gravity): same criterion as drill_test.py
            p0 = env.scene.env_origins + torch.tensor([0, 0, 0.6], device=dev)
            drift_close = (env.ref_pos - p0).norm(dim=-1)
            hold_ok = (dp.norm(dim=-1) < 0.02) & (torch.rad2deg(aa.norm(dim=-1)) < 10.0) & (drift_close < 0.05)
            drift_ok = drift_close < 0.05
            q_prev = env.drill.data.root_quat_w.clone()
        if t + 1 > on_step:
            qc = env.drill.data.root_quat_w
            axis_rot += M.axis_angle_from_quat(M.quat_mul(M.quat_conjugate(q_prev), qc))[:, 0]
            q_prev = qc.clone()
            w_b = M.quat_rotate_inverse(qc, env.drill.data.root_ang_vel_w)
            e = env.tau_applied.abs()[:, env.fing].sum(-1)
            eff_sum += e; n_eff += 1
            log["tau"].append(env.tau_now.clone()); log["w_axis"].append(w_b[:, 0].clone())
            log["effort"].append(e); log["axis_rot"].append(axis_rot.clone())
    dp, aa = env._drill_err()
    final_ok = hold_ok & (dp.norm(dim=-1) < 0.02) & (torch.rad2deg(aa.norm(dim=-1)) < 10.0)
    tp, tr = torch.stack(track_pos, 1), torch.stack(track_rot, 1)
    strict_ok = final_ok & (tp.max(1).values < 0.02) & (tr.max(1).values < 10.0)
    # precondition: held within 2 cm / 10 deg at every step from gravity release until the policy takes over
    # (identical for every method, since all hold the static grip until then); with policy_start=stable the takeover
    # flag must also have fired before motor onset.
    pre = ~torch.stack(track_act, 1)
    valid = drift_ok & (torch.where(pre, tp, 0).max(1).values < 0.02) & (torch.where(pre, tr, 0).max(1).values < 10.0)
    on_phys = int(round(cfg.eval_t_on / env.physics_dt))
    if cfg.policy_start == "stable":
        valid &= (env.take_step >= 0) & (env.take_step < on_phys)
    take_t = torch.where(env.take_step >= 0, env.take_step.float() * env.physics_dt, torch.full_like(tp[:, 0], float("nan")))
    n_pre = int(pre.sum(1).max())

stride = cfg.decimation
sw = [np.pad(np.array(s, dtype=int), (0, 3 - len(s)), constant_values=-1) for s in env.eval_switch]
extra = {}
if args.pairs:
    # after-switch metrics: rows of tp/tr are control steps after gravity release; the switch is at
    # eval_t_on + switch_s, i.e. (eval_t_on + switch_s - t_release) / step_dt rows in
    t_rel = (env.n_settle + env.n_close) * env.physics_dt
    k_sw = int(round((cfg.eval_t_on + args.switch_s - t_rel) / env.step_dt))
    tpn, trn = tp.cpu().numpy(), tr.cpu().numpy()
    pre_ok = (tpn[:, :k_sw].max(1) < 0.02) & (trn[:, :k_sw].max(1) < 10.0)
    extra = dict(pair_levels=env.eval_pair_levels[np.arange(N) % args.profiles], switch_row=k_sw,
                 held_at_switch=pre_ok, max_rot_after_switch=trn[:, k_sw:].max(1), max_pos_after_switch=tpn[:, k_sw:].max(1))
out = {f"ts_{k}": torch.stack(v, 1).cpu().numpy() for k, v in log.items()}
out.update(**extra)
if args.log_actions:
    out.update(ts_action=torch.stack(act_log, 1).cpu().numpy().astype(np.float16),
               ts_dq=torch.stack(dq_log, 1).cpu().numpy().astype(np.float16), joint_names=np.array(env.hand.data.joint_names),
               finger_group=env.finger_group.cpu().numpy())
out.update(valid=valid.cpu().numpy(), n_pre=n_pre, take_t=take_t.cpu().numpy(), success_hold=hold_ok.cpu().numpy(), success_motor=final_ok.cpu().numpy(), success_strict=strict_ok.cpu().numpy(),
           ts_pos_err=tp.cpu().numpy(), ts_rot_err=tr.cpu().numpy(),
           max_pos_err=tp.max(1).values.cpu().numpy(), max_rot_err=tr.max(1).values.cpu().numpy(),
           effort_motor=(eff_sum / max(n_eff, 1)).cpu().numpy(), ts_stride=stride,
           profile_idx=(np.arange(N) % args.profiles), grasp_idx=(np.arange(N) // args.profiles),
           switch_steps=np.array(sw), args=str({"dt": cfg.sim.dt, "variant": args.variant, "ckpt": args.ckpt,
                                                 "scripted": args.scripted, "policy_start": args.policy_start, "pairs": args.pairs,
                                                 "switch_s": args.switch_s, "filter_env_collisions": args.filter_env_collisions,
                                                 "levels": args.levels}))
if frames:
    import imageio, cv2
    vd = args.video_dir or os.path.join(os.path.dirname(os.path.abspath(args.out)), "videos")
    os.makedirs(vd, exist_ok=True)
    for e, fr in frames.items():
        fn = f"{vd}/env{e}_g{e // args.profiles}_p{e % args.profiles}.mp4"
        w = imageio.get_writer(fn, fps=30, codec="libx264", bitrate="2000k", quality=None)
        for img, (st, phase, tau, rot, pos) in fr:
            bad = rot >= 10 or pos >= 2
            col = (255, 80, 80) if bad else (255, 255, 255)
            k = img.shape[1] / 640
            for j, (txt, c_, sz) in enumerate([(f"{label}", (255, 255, 255), 0.75),
                                               (f"t={st:4.2f}s  {phase}  torque={tau:.2f} Nm", (255, 255, 255), 0.6),
                                               (f"rot {rot:5.1f} deg  move {pos:4.2f} cm" + ("  (over limit)" if bad else ""), col, 0.6)]):
                y = int((28 + 27 * j) * k)
                cv2.putText(img, txt, (int(10 * k), y), cv2.FONT_HERSHEY_SIMPLEX, sz * k, (0, 0, 0), int(5 * k))
                cv2.putText(img, txt, (int(10 * k), y), cv2.FONT_HERSHEY_SIMPLEX, sz * k, c_, max(1, int(2 * k)))
            w.append_data(img)
        w.close()
        print(f"[video] {fn}", flush=True)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
np.savez(args.out, **out)
v_ = out["valid"]
print(f"[eval] valid {v_.mean()*100:.0f}% | strict among valid {out['success_strict'][v_].mean()*100:.1f}% | "
      f"hold {out['success_hold'].mean()*100:.0f}%  success {out['success_motor'].mean()*100:.0f}%  "
      f"strict {out['success_strict'].mean()*100:.0f}%  "
      f"effort {out['effort_motor'].mean():.2f} Nm -> {args.out}", flush=True)
app.close()
