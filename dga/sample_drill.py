"""Sample DexGrasp-Anything grasps for an arbitrary mesh (e.g. YCB power drill).

Bypasses the dataset loader: builds the point-cloud condition directly from the mesh.
Output (npz), everything expressed in the *mesh frame* (the original .obj coordinates, meters):
    hand_pos  [K,3]   position of the ShadowHand root link (``forearm``)
    hand_rot  [K,3,3] rotation of the root link
    qpos      [K,24]  joint angles, URDF order WRJ2, WRJ1, FFJ4..1, MFJ4..1, RFJ4..1, LFJ5..1, THJ5..1
    joint_names, center (mesh-frame offset that was subtracted before feeding the model)

Usage:
    DGA_ROOT=third_party/DexGrasp-Anything python dga/sample_drill.py --mesh <obj> --ckpt <DexGraspNet.pth> --k 64 --out out.npz [--opt]
    (paths are resolved before chdir into DGA_ROOT, so relative paths are fine)
"""
import argparse
import os
import sys

import numpy as np
import torch
import trimesh
_CWD = os.getcwd()
from einops import rearrange
from hydra import compose, initialize_config_dir

DGA_ROOT = os.environ.get("DGA_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "DexGrasp-Anything"))
sys.path.insert(0, DGA_ROOT)
os.chdir(DGA_ROOT)  # handmodel loads assets/urdf/... relative to the DGA root
from datasets.DexGraspNet import DexGraspNet  # noqa: E402  (normalization bounds)
from models.base import create_model  # noqa: E402
from utils.misc import compute_model_dim  # noqa: E402
from utils.rot6d import random_rot  # noqa: E402

JOINT_NAMES = ["WRJ2", "WRJ1", "FFJ4", "FFJ3", "FFJ2", "FFJ1", "MFJ4", "MFJ3", "MFJ2", "MFJ1",
               "RFJ4", "RFJ3", "RFJ2", "RFJ1", "LFJ5", "LFJ4", "LFJ3", "LFJ2", "LFJ1",
               "THJ5", "THJ4", "THJ3", "THJ2", "THJ1"]


def load_ckpt(model, path):
    saved = torch.load(path, map_location="cpu")["model"]
    sd = model.state_dict()
    n = 0
    for key in sd:
        if key in saved:
            sd[key] = saved[key]; n += 1
        elif "module." + key in saved:
            sd[key] = saved["module." + key]; n += 1
    model.load_state_dict(sd)
    print(f"[ckpt] loaded {n}/{len(sd)} tensors from {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opt", action="store_true", help="physics-guided sampling")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0, help="scale applied to the mesh (meters)")
    ap.add_argument("--handle", action="store_true",
                    help="handle-wrap prior: present the handle to the hand (see dga/handle_guidance.py); "
                         "with --opt also adds the handle energy to the guidance")
    ap.add_argument("--rot_jitter", type=float, default=20.0, help="--handle: random rotation jitter [deg]")
    ap.add_argument("--w_attract", type=float, default=1.0, help="--handle --opt: weight of pull-to-handle term")
    ap.add_argument("--w_off", type=float, default=1.0, help="--handle --opt: weight of avoid-non-handle term")
    ap.add_argument("--w_web", type=float, default=0.0, help="--handle --opt: pull thumb-index web under the motor housing")
    ap.add_argument("--w_opp", type=float, default=0.0, help="--handle --opt: thumb opposes the fingers across the handle")
    ap.add_argument("--w_wrap", type=float, default=0.0, help="--handle --opt: contacts wrap around the handle axis")
    ap.add_argument("--w_cnt", type=float, default=0.0, help="--handle --opt: more hand keypoints touching the handle")
    ap.add_argument("--w_palm", type=float, default=0.0, help="--handle --opt: palm surface onto the handle")
    ap.add_argument("--w_thumb", type=float, default=0.0, help="--handle --opt: thumb on the handle, opposite the fingers")
    ap.add_argument("--w_rl", type=float, default=0.0, help="--handle --opt: ring and little fingers on the handle")
    ap.add_argument("--w_torque", type=float, default=0.0, help="--handle --opt: contact normals resist the motor torque")
    ap.add_argument("--generic", action="store_true",
                    help="any object (e.g. a cylinder handle): the whole object is the handle, random object rotations, "
                         "handle centre = mesh centre; enables the guidance terms (w_*) with --opt")
    ap.add_argument("--handle_axis", type=float, nargs=3, default=(0.0, 1.0, 0.0), help="--generic: handle axis (mesh frame)")
    ap.add_argument("--torque_axis", type=float, nargs=3, default=(1.0, 0.0, 0.0), help="--generic: motor torque axis (mesh frame)")
    ap.add_argument("--torque_sign", type=float, default=1.0, help="direction of the torque the E_torque term resists (+1 / -1)")
    args = ap.parse_args()
    if args.handle and args.scale != 1.0:
        ap.error("--handle uses a handle box in meters of the original mesh; keep --scale 1")
    args.mesh, args.ckpt, args.out = (os.path.abspath(os.path.join(_CWD, p)) for p in (args.mesh, args.ckpt, args.out))

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda:0"

    overrides = ["diffuser=ddpm", "diffuser.loss_type=l1", "diffuser.steps=100", "model=unet_grasp",
                 "task=grasp_gen_ur", "task.dataset.normalize_x=true", "task.dataset.normalize_x_trans=true",
                 "dataset.active=DexGraspNet", f"task.test.batch_size={args.k}"]
    if args.opt:
        overrides.append("optimizer=grasp_with_object")
    with initialize_config_dir(version_base=None, config_dir=os.path.join(DGA_ROOT, "configs")):
        cfg = compose(config_name="default", overrides=overrides)
    cfg.model.d_x = compute_model_dim(cfg.task)

    model = create_model(cfg, slurm=False, device=device)
    model.to(device)
    load_ckpt(model, args.ckpt)
    model.eval()
    if (args.handle or args.generic) and args.opt:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from handle_guidance import add_handle_energy
        elog = {}
        add_handle_energy(model.optimizer, w_attract=args.w_attract, w_off=args.w_off, w_web=args.w_web, w_opp=args.w_opp,
                          w_wrap=args.w_wrap, w_cnt=args.w_cnt, w_torque=args.w_torque, log=elog,
                          w_palm=args.w_palm, w_rl=args.w_rl, w_thumb=args.w_thumb)
        print(f"[handle] guidance energy on (w_attract={args.w_attract}, w_off={args.w_off}, "
              f"w_web={args.w_web}, w_opp={args.w_opp})")

    # ---- object point cloud (mesh frame -> centered) ----
    mesh = trimesh.load(args.mesh, force="mesh")
    mesh.apply_scale(args.scale)
    center = (mesh.bounds[0] + mesh.bounds[1]) / 2.0
    pts, fid = trimesh.sample.sample_surface(mesh, 2048, seed=args.seed)
    nor = mesh.face_normals[fid]
    pts = pts - center
    K = args.k
    pc = torch.tensor(pts, device=device, dtype=torch.float64).unsqueeze(0).repeat(K, 1, 1)
    nc = torch.tensor(nor, device=device, dtype=torch.float64).unsqueeze(0).repeat(K, 1, 1)

    if args.handle:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from handle_guidance import handle_rotations, handle_mask, underside_mask, HANDLE_CENTER, HANDLE_AXIS
        gen = torch.Generator().manual_seed(args.seed)
        rots = handle_rotations(K, args.rot_jitter, generator=gen).to(device)
        hmask = handle_mask(pts + center)  # pts were centered; mask is defined in the mesh frame
        umask = underside_mask(pts + center, nor)
        print(f"[handle] {int(hmask.sum())}/{len(hmask)} object points on the handle, {int(umask.sum())} under the motor")
    else:
        rots = torch.stack([random_rot(device) for _ in range(K)]).to(torch.float64)  # object rotation R_k
    pc_r = torch.matmul(rots, pc.transpose(1, 2)).transpose(1, 2)
    nc_r = torch.matmul(rots, nc.transpose(1, 2)).transpose(1, 2)

    if args.generic:   # whole object = handle; torque axis through the mesh centre (a pure couple: only its direction matters)
        hmask = torch.ones(len(pts), dtype=torch.bool); umask = torch.zeros(len(pts), dtype=torch.bool)
    data = {"x": torch.randn(K, 27, device=device),
            "pos": pc_r.float(), "normal": nc_r.float(), "feat": nc_r.float(),
            "scene_rot_mat": rots, "scene_id": ["drill"] * K, "cam_trans": [None] * K,
            "text": None, "sentence_cnt": None}
    if args.handle:
        data["handle_mask"] = hmask.to(device).unsqueeze(0).repeat(K, 1)
        data["underside_mask"] = umask.to(device).unsqueeze(0).repeat(K, 1)
        c_m = torch.tensor(HANDLE_CENTER, dtype=torch.float64, device=device) - torch.tensor(center, device=device)
        a_m = torch.tensor(HANDLE_AXIS, dtype=torch.float64, device=device); a_m = a_m / a_m.norm()
        data["handle_center"] = (rots @ c_m)  # [K,3] model frame (object rotated by R_k)
        data["handle_axis"] = (rots @ a_m)
        from handle_guidance import CHUCK_POINT, CHUCK_AXIS
        p_m = torch.tensor(CHUCK_POINT, dtype=torch.float64, device=device) - torch.tensor(center, device=device)
        data["chuck_point"] = rots @ p_m
        data["chuck_axis"] = rots @ torch.tensor(CHUCK_AXIS, dtype=torch.float64, device=device)
    if args.generic:
        a_m = torch.tensor(args.handle_axis, dtype=torch.float64, device=device); a_m = a_m / a_m.norm()
        t_m = torch.tensor(args.torque_axis, dtype=torch.float64, device=device); t_m = args.torque_sign * t_m / t_m.norm()
        data["handle_mask"] = hmask.to(device).unsqueeze(0).repeat(K, 1)
        data["underside_mask"] = umask.to(device).unsqueeze(0).repeat(K, 1)
        data["handle_center"] = torch.zeros(K, 3, dtype=torch.float64, device=device)
        data["handle_axis"] = rots @ a_m
        data["chuck_point"] = torch.zeros(K, 3, dtype=torch.float64, device=device)
        data["chuck_axis"] = rots @ t_m
    elif args.handle and args.torque_sign != 1.0:
        data["chuck_axis"] = data["chuck_axis"] * args.torque_sign
    offset, c = [], 0
    for item in data["pos"]:
        c += item.shape[0]; offset.append(c)
    data["offset"] = torch.IntTensor(offset).to(device)
    data["pos"] = rearrange(data["pos"], "b n c -> (b n) c")
    data["feat"] = rearrange(data["feat"], "b n c -> (b n) c")

    with torch.no_grad() if not args.opt else torch.enable_grad():
        out = model.sample(data, k=1).squeeze(1)[:, -1, :].detach().to(torch.float64).cpu()

    out[:, 3:] = _denorm_angle(out[:, 3:])
    out[:, :3] = _denorm_trans(out[:, :3])

    # model frame: object rotated by R, hand at (I, t). Back to centered mesh frame: hand (R^T, R^T t)
    R = rots.cpu()
    hand_rot = R.transpose(1, 2)
    hand_pos = torch.bmm(hand_rot, out[:, :3].unsqueeze(-1)).squeeze(-1) + torch.tensor(center)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, hand_pos=hand_pos.numpy(), hand_rot=hand_rot.numpy(), qpos=out[:, 3:].numpy(),
             joint_names=np.array(JOINT_NAMES), center=center, obj_rot_model=R.numpy(),
             trans_model=out[:, :3].numpy(), mesh=args.mesh, scale=args.scale, opt=args.opt, handle=args.handle,
             generic=args.generic, w_torque=args.w_torque, torque_sign=args.torque_sign)
    if (args.handle or args.generic) and args.opt and elog:
        print(f"[energy] last guidance step: " + ", ".join(f"{k} {v:.4f}" for k, v in elog.items()))
    print(f"[done] saved {K} grasps -> {args.out}")


def _denorm_angle(a):
    lo, hi = DexGraspNet._joint_angle_lower.double(), DexGraspNet._joint_angle_upper.double()
    return (a + 1.0) / 2.0 * (hi - lo) + lo


def _denorm_trans(t):
    lo, hi = DexGraspNet._global_trans_lower.double(), DexGraspNet._global_trans_upper.double()
    return (t + 1.0) / 2.0 * (hi - lo) + lo


if __name__ == "__main__":
    main()
