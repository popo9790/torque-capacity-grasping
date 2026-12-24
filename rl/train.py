"""Train a drill-holding policy with rsl_rl PPO.
Variants: mlp (DR, no history) | lstm (DR, recurrent) | oracle (true torque in the policy obs)
          | rma_teacher (RMA phase 1: privileged extrinsics -> encoder -> latent; see rl/rma.py).
Usage (from the IsaacLab dir): ./isaaclab.sh -p <repo>/rl/train.py --variant mlp --num_envs 1024 --max_iterations 1500
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omni.isaac.lab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="mlp", choices=["mlp", "lstm", "oracle", "rma_teacher"])
ap.add_argument("--hand", default="dga", choices=["dga", "official"])
ap.add_argument("--grasps", default=None, help="grasp file (default: the hand's baseline set)")
ap.add_argument("--torque_max", type=float, default=None, help="training torque range upper bound [Nm]")
ap.add_argument("--obs_mode", default="full", choices=["full", "proprio"], help="proprio: hand sensing only (no drill state)")
ap.add_argument("--num_envs", type=int, default=1024)
ap.add_argument("--max_iterations", type=int, default=6000, help="upper bound; training stops earlier once converged")
ap.add_argument("--chunk", type=int, default=300, help="convergence check every N iterations")
ap.add_argument("--patience", type=int, default=2, help="stop after this many chunks without improvement")
ap.add_argument("--min_iters", type=int, default=2000)
ap.add_argument("--tol", type=float, default=0.02, help="relative improvement of the chunk-mean episode return that counts")
ap.add_argument("--policy_start", default="close", choices=["close", "motor", "stable"],
                help="policy takes over after the close phase (old) or at motor onset (static grip before)")
ap.add_argument("--n_switch", type=int, default=-1, help="gear changes per training episode (-1 = unlimited)")
ap.add_argument("--seg_range", type=float, nargs=2, default=None, help="training: time between torque draws [s]")
ap.add_argument("--filter_env_collisions", action="store_true")
ap.add_argument("--motor_flag", action="store_true", help="policy observes whether the motor is on (0/1)")
ap.add_argument("--collapse", type=float, default=0.7,
                help="stop if a chunk's mean return falls below this fraction of the best chunk (PPO collapse); "
                     "model_best.pt (best chunk) is what to evaluate")
ap.add_argument("--fixed", action="store_true", help="train exactly --max_iterations (no convergence check)")
ap.add_argument("--steps_per_env", type=int, default=24)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--run_name", default="")
ap.add_argument("--resume", default=None, help="checkpoint .pt to continue from")
ap.add_argument("--reward", default="v2", choices=["v1", "v2"],
                help="v2: fail at 2 cm / 10 deg + quadratic pose penalty (default); v1: first version (5 cm / 30 deg)")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

import torch
from rsl_rl.runners import OnPolicyRunner
from omni.isaac.lab_tasks.utils.wrappers.rsl_rl import RslRlVecEnvWrapper
from drill_env import DrillEnv, DrillEnvCfg
from common import REPO

cfg = DrillEnvCfg()
cfg.variant = args.variant
cfg.scene.num_envs = args.num_envs
cfg.seed = args.seed
cfg.reward_version = args.reward
cfg.hand = args.hand
cfg.obs_mode = args.obs_mode
if args.hand == "official":
    cfg.grasps = f"{REPO}/grasps/official_handle_baseline.npz"
if args.grasps:
    cfg.grasps = args.grasps
cfg.policy_start = args.policy_start
cfg.train_n_switch = args.n_switch
cfg.filter_env_collisions = args.filter_env_collisions
cfg.motor_flag_obs = args.motor_flag
if args.seg_range:
    cfg.seg_range = tuple(args.seg_range)
if args.torque_max is not None:
    cfg.torque_range = (0.0, args.torque_max)
if args.reward == "v1":
    cfg.fail_pos, cfg.fail_rot_deg = 0.05, 30.0
env = RslRlVecEnvWrapper(DrillEnv(cfg))

if args.variant == "rma_teacher":
    import rma; rma.register()
policy = {"class_name": {"lstm": "ActorCriticRecurrent", "rma_teacher": "RMAActorCritic"}.get(args.variant, "ActorCritic"),
          "init_noise_std": 0.2, "actor_hidden_dims": [256, 256, 128], "critic_hidden_dims": [256, 256, 128],
          "activation": "elu"}
if args.variant == "lstm":
    policy.update(rnn_type="lstm", rnn_hidden_size=256, rnn_num_layers=1)
train_cfg = {
    "seed": args.seed, "num_steps_per_env": args.steps_per_env, "max_iterations": args.max_iterations,
    "empirical_normalization": True, "save_interval": 100, "experiment_name": "drill_hold",
    "run_name": args.run_name or f"{args.variant}_{args.reward}{'_off' if args.hand == 'official' else ''}{'_prop' if args.obs_mode == 'proprio' else ''}{'_pm' if args.policy_start == 'motor' else '_ps' if args.policy_start == 'stable' else ''}_s{args.seed}", "logger": "tensorboard",
    "policy": policy,
    "algorithm": {"class_name": "PPO", "value_loss_coef": 1.0, "use_clipped_value_loss": True, "clip_param": 0.2,
                  "entropy_coef": 0.002, "num_learning_epochs": 5, "num_mini_batches": 4, "learning_rate": 3e-4,
                  "schedule": "adaptive", "gamma": 0.99, "lam": 0.95, "desired_kl": 0.01, "max_grad_norm": 1.0},
}
log_dir = os.path.join(REPO, "rl_logs", f"{time.strftime('%Y%m%d_%H%M%S')}_{train_cfg['run_name']}")
runner = OnPolicyRunner(env, train_cfg, log_dir=log_dir, device=env.unwrapped.device)
if args.resume:
    runner.load(args.resume)
else:
    # start every variant at the static baseline: zero action == B2, so shrink the actor's output layer
    actor = runner.alg.actor_critic.actor
    last = [m for m in actor.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.weight.mul_(0.01); last.bias.zero_()
print(f"[train] variant={args.variant} envs={args.num_envs} obs={env.num_obs} priv={env.num_privileged_obs} -> {log_dir}", flush=True)
import json
denv = env.unwrapped
if args.fixed:
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
else:
    # Train in chunks; converged when the chunk-mean episode return has not beaten the best by > tol (relative)
    # for `patience` chunks in a row (and at least min_iters were done). PPO losses are too noisy for this.
    hist, best, stale, done_it, first = [], -float("inf"), 0, 0, True
    best_raw = -float("inf")  # best chunk-mean return, for model_best.pt and the collapse guard
    while done_it < args.max_iterations:
        n = min(args.chunk, args.max_iterations - done_it)
        denv.pop_episode_stats()  # drop episodes that started before this chunk's policy
        runner.learn(num_learning_iterations=n, init_at_random_ep_len=first); first = False
        done_it += n
        r, f = denv.pop_episode_stats()
        mean_r = r.mean().item() if len(r) else float("nan"); fail = f.float().mean().item() if len(f) else float("nan")
        improved = mean_r > best + args.tol * abs(best) if best != -float("inf") else True
        if improved:
            best, stale = mean_r, 0
        else:
            stale += 1
        hist.append({"iter": runner.current_learning_iteration, "episodes": len(r), "mean_return": mean_r,
                     "fail_rate": fail, "best": best, "stale": stale})
        print(f"[conv] iter {runner.current_learning_iteration:5d} | episodes {len(r):5d} | mean return {mean_r:7.2f} | "
              f"fail {100*fail:5.1f}% | best {best:7.2f} | no-improvement chunks {stale}/{args.patience}", flush=True)
        runner.save(os.path.join(log_dir, f"model_{runner.current_learning_iteration}.pt"))
        if mean_r > best_raw:
            best_raw = mean_r
            runner.save(os.path.join(log_dir, "model_best.pt"))
            json.dump({"iter": runner.current_learning_iteration, "mean_return": mean_r},
                      open(os.path.join(log_dir, "best.json"), "w"))
        json.dump(hist, open(os.path.join(log_dir, "convergence.json"), "w"), indent=1)
        if best_raw > 0 and mean_r < args.collapse * best_raw:
            print(f"[conv] collapse: chunk return {mean_r:.2f} < {args.collapse} x best {best_raw:.2f}; stopping "
                  f"(evaluate model_best.pt)", flush=True)
            break
        if done_it >= args.min_iters and stale >= args.patience:
            print(f"[conv] converged at iter {runner.current_learning_iteration} (best chunk return {best_raw:.2f}, "
                  f"model_best.pt)", flush=True)
            break
print("[train] done", flush=True)
env.close()
app.close()
