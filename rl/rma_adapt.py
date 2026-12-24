"""RMA phase 2: train the adaptation module phi on the student's own rollouts (teacher frozen).
Usage (from the IsaacLab dir):
  ./isaaclab.sh -p <repo>/rl/rma_adapt.py --teacher <run>/model_1499.pt --iters 15000
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omni.isaac.lab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", required=True)
ap.add_argument("--num_envs", type=int, default=1024)
ap.add_argument("--iters", type=int, default=15000, help="control steps")
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--out", default=None)
ap.add_argument("--hand", default="dga", choices=["dga", "official"])
ap.add_argument("--torque_max", type=float, default=None)
ap.add_argument("--obs_mode", default="full", choices=["full", "proprio"])
ap.add_argument("--policy_start", default="close", choices=["close", "motor", "stable"])
ap.add_argument("--grasps", default=None)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

import torch
from rsl_rl.modules.normalizer import EmpiricalNormalization
from drill_env import DrillEnv, DrillEnvCfg
import rma
from rma import RMAActorCritic, AdaptationModule, N_BASE, N_PRIV, N_ACT, HIST

cfg = DrillEnvCfg(); cfg.variant = "rma_teacher"; cfg.scene.num_envs = args.num_envs
cfg.hand = args.hand
cfg.obs_mode = args.obs_mode
cfg.policy_start = args.policy_start
NB = 125 if args.obs_mode == "proprio" else 113
if args.hand == "official":
    from common import REPO as _R
    cfg.grasps = f"{_R}/grasps/official_handle_baseline.npz"
if args.grasps:
    cfg.grasps = args.grasps
if args.torque_max is not None:
    cfg.torque_range = (0.0, args.torque_max)
env = DrillEnv(cfg); dev = env.device
ck = torch.load(args.teacher, map_location=dev)
teacher = RMAActorCritic(NB + N_PRIV, 116, N_ACT, actor_hidden_dims=[256, 256, 128], critic_hidden_dims=[256, 256, 128],
                         activation="elu", init_noise_std=0.3).to(dev)
teacher.load_state_dict(ck["model_state_dict"]); teacher.eval()
norm = EmpiricalNormalization(shape=[NB + N_PRIV], until=1e8).to(dev); norm.load_state_dict(ck["obs_norm_state_dict"]); norm.eval()
for p in list(teacher.parameters()) + list(norm.parameters()):
    p.requires_grad_(False)
phi = AdaptationModule(n_in=NB + N_ACT).to(dev)
opt = torch.optim.Adam(phi.parameters(), lr=args.lr)
out = args.out or os.path.join(os.path.dirname(args.teacher), "rma_adapt.pt")

obs_dict, _ = env.reset()
N = env.num_envs
hist = torch.zeros(N, HIST, NB + N_ACT, device=dev)
prev_act = torch.zeros(N, N_ACT, device=dev)
t0 = time.time(); run_loss = None
for it in range(args.iters):
    x = norm(obs_dict["policy"])
    o, e = x[:, :NB], x[:, NB:]
    hist = torch.cat([hist[:, 1:], torch.cat([o, prev_act], -1).unsqueeze(1)], 1)
    with torch.no_grad():
        z = teacher.actor.encoder(e)
    z_hat = phi(hist)
    loss = (z_hat - z).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        act = teacher.actor.act_with_z(o, z_hat.detach())   # student acts (on-policy data, as in RMA)
    obs_dict, _, term, trunc, _ = env.step(act)
    done = (term | trunc)
    prev_act = act.clone(); prev_act[done] = 0; hist[done] = 0
    run_loss = loss.item() if run_loss is None else 0.99 * run_loss + 0.01 * loss.item()
    if it % 500 == 0 or it == args.iters - 1:
        print(f"[rma] it {it:6d} loss {run_loss:.4f} fail {env.extras.get('log', {}).get('fail', float('nan')):.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        torch.save({"phi": phi.state_dict(), "teacher": args.teacher}, out)
print(f"[rma] saved {out}", flush=True)
app.close()
