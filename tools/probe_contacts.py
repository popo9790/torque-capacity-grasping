"""Record the hand-drill contacts of every grasp while the static grip holds the drill (no motor), for grasp metrics.

Runs the RL env (same settle/close/release/takeover as the experiments, zero action = static grip, inter-env
collisions off), K copies per grasp, and at --t_probe (before any motor) saves for each env: contact points,
normals and normal forces (drill mesh frame) with the hand body of each contact, joint positions / limits,
the PD joint torque estimate and torque limits, and the drill pose error.

usage (IsaacLab dir): ./isaaclab.sh -p <repo>/tools/probe_contacts.py --out res_handle/contacts.npz
"""
import argparse, os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "rl"))
from omni.isaac.lab.app import AppLauncher
ap = argparse.ArgumentParser()
ap.add_argument("--grasps", default=f"{R}/grasps/official_handle_baseline.npz")
ap.add_argument("--copies", type=int, default=4)
ap.add_argument("--t_probe", type=float, default=1.95)
ap.add_argument("--out", required=True)
ap.add_argument("--weightless", action="store_true", help="keep the drill's weight compensated")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args(); args.headless = True
app = AppLauncher(args).app
import numpy as np, torch
from omni.isaac.lab.utils import math as M
from drill_env import DrillEnv, DrillEnvCfg
cfg = DrillEnvCfg(); cfg.hand = "official"; cfg.grasps = args.grasps; cfg.obs_mode = "proprio"; cfg.policy_start = "stable"
cfg.filter_env_collisions = True; cfg.contact_report = True; cfg.weightless = args.weightless; cfg.terminate_on_fail = False
cfg.eval_mode = True; cfg.eval_profiles = args.copies; cfg.eval_t_on = 100.0  # motor never starts
cfg.eval_levels = (0.5, 1.0, 2.0, 4.0)
G = len(np.load(args.grasps)["qpos"]); N = G * args.copies; cfg.scene.num_envs = N
cfg.episode_length_s = args.t_probe + 1.0
env = DrillEnv(cfg); env.reset()
names = env.hand.body_names
# one contact view per hand body: the filter list must match the sensor count (one drill per env)
views = [env.sim.physics_sim_view.create_rigid_contact_view(f"/World/envs/env_*/Hand/{n}", filter_patterns=["/World/envs/env_*/Drill"],
                                                            max_contact_data_count=N * 256) for n in names]
B = len(names)
print(f"[probe] envs {N}, hand bodies {B}, sensors per view {[v.sensor_count for v in views][:3]}", flush=True)
n_steps = int(round(args.t_probe / env.step_dt))
with torch.inference_mode():
    for t in range(n_steps):
        env.step(torch.zeros(N, 29, device=env.device))
    data = [v.get_contact_data(env.physics_dt) for v in views]
qd = env.drill.data.root_quat_w; pd = env.drill.data.root_pos_w
R_dw = M.matrix_from_quat(qd).transpose(1, 2).cpu().numpy()  # world -> drill body (= mesh frame)
pd = pd.cpu().numpy()
K = 256
pts = np.zeros((N, K, 3), np.float32); nor = np.zeros((N, K, 3), np.float32); frc = np.zeros((N, K), np.float32)
bod = np.full((N, K), -1, np.int16); ncon = np.zeros(N, np.int32)
for b_i, (f, p, nrm, sep, cnt, start) in enumerate(data):
    f, p, nrm = f.cpu().numpy()[:, 0], p.cpu().numpy(), nrm.cpu().numpy()
    cnt, start = cnt.cpu().numpy().reshape(-1), start.cpu().numpy().reshape(-1)  # one entry per env (1 filter)
    for e in range(N):
        for j in range(start[e], start[e] + cnt[e]):
            if f[j] <= 1e-4 or ncon[e] >= K:
                continue
            k = ncon[e]; ncon[e] += 1
            pts[e, k] = R_dw[e] @ (p[j] - pd[e]); nor[e, k] = R_dw[e] @ nrm[j]; frc[e, k] = f[j]; bod[e, k] = b_i
dp, aa = env._drill_err()
out = dict(points=pts, normals=nor, force=frc, body=bod, n_contacts=ncon, body_names=np.array(names),
           grasp_idx=np.arange(N) // args.copies, take_t=(env.take_step.float() * env.physics_dt).cpu().numpy(),
           joint_pos=env.hand.data.joint_pos.cpu().numpy(), q_close=env.q_close.cpu().numpy(),
           q_lo=env.q_lo.cpu().numpy(), q_hi=env.q_hi.cpu().numpy(), flex=env.flex.cpu().numpy(),
           tau=env.tau_applied.cpu().numpy(), effort=env.effort.cpu().numpy(), fing=env.fing.cpu().numpy(),
           joint_names=np.array(env.hand.data.joint_names),
           pos_err=dp.norm(dim=-1).cpu().numpy(), rot_err_deg=torch.rad2deg(aa.norm(dim=-1)).cpu().numpy())
np.savez(args.out, **out)
print(f"[probe] contacts per env: median {np.median(ncon):.0f}, max {ncon.max()} (cap {K}); saved {args.out}", flush=True)
app.close()
