"""Torque-resisting structure score of official-hand grasps around a handle, and selection by it (run in the `dga` env).

The score is computed on the EVALUATION hand's own geometry (official FK, rl/official_fk.py; collision points within
--tol of the object): computed on the generator's hand model it does not predict torque capacity. Four conditions:
  opp     thumb opposition: angle around the handle axis between the mean thumb-contact direction and the mean
          direction of the other fingers' contacts >= 120 deg
  thumb   the thumb touches with a non-distal segment (proximal / middle / hub), not only its tip
  power   the fingers' contacts are mostly non-distal (share of distal-phalanx contact points <= 50 %)
  ring    the ring finger is in contact
Pre-registered rule (2026-12-09, chosen on grip seeds 31-32 and drill seeds 41-42, validated on fresh seeds): all four.
In the pipeline: Dexonomy (or another generator) -> official hand + tools/refine_official.py -> this selection ->
simulation. Drill handle: --axis 0.075 -0.996 0.041 --center -0.007 0.002 0.023 (dga/handle_guidance.py).

usage: python tools/select_torque_grasps.py grasps.npz [--axis 0 1 0 --center 0 0 0] [--min_score 4] [--out selected.npz]
       [--scores scores.npz]
"""
import argparse, os, sys
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(REPO, "rl")); sys.path.insert(0, os.path.join(REPO, "tools"))
from official_fk import OfficialFK
from sdf_grid import load_sdf

COMPONENTS = ("opp", "thumb", "power", "ring")


def structure(path, axis=(0.0, 1.0, 0.0), center=(0.0, 0.0, 0.0), tol=0.0015, dev="cuda"):
    """Returns per grasp: the four conditions [N, 4] (bool), the thumb-opposition angle (deg, NaN if undefined) and the
    distal share of the finger contacts."""
    g = dict(np.load(path, allow_pickle=True)); N = len(g["qpos"]); names = [str(n) for n in g["joint_names"]]
    fk = OfficialFK(dev, max_pts_per_body=300); sdf = load_sdf(str(g["mesh"]), dev)
    bn = [b.replace("robot0_", "") for b in fk.body_names]
    digit = np.array([("palm" if n in ("palm", "lfmetacarpal") else n[:2] if n[:2] in ("th", "ff", "mf", "rf", "lf") else "") for n in bn])
    distal = np.array(["distal" in n for n in bn])
    a = np.asarray(axis, float); a /= np.linalg.norm(a); c = np.asarray(center, float)
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
    q = torch.tensor(g["qpos"][:, [names.index(j) for j in fk.joint_names]], device=dev).float()
    Tr = torch.eye(4, device=dev).repeat(N, 1, 1); Tr[:, :3, :3] = torch.tensor(g["hand_rot"], device=dev).float(); Tr[:, :3, 3] = torch.tensor(g["hand_pos"], device=dev).float()
    cond = np.zeros((N, 4), bool); opp_deg = np.full(N, np.nan); dshare = np.full(N, np.nan)
    for i0 in range(0, N, 128):
        with torch.no_grad():
            P, pb = fk.surface_points(fk.body_poses(Tr[i0:i0 + 128], q[i0:i0 + 128])); s = sdf(P)
        P, s, pb = P.cpu().numpy(), s.cpu().numpy(), pb.cpu().numpy()
        for k in range(len(P)):
            m = s[k] > -tol; b = pb[m]; dg = digit[b]; v = P[k][m] - c
            u = np.c_[v @ e1, v @ e2]; u = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)
            th = dg == "th"; fi = np.isin(dg, ["ff", "mf", "rf", "lf"])
            if th.any() and fi.any():
                d1, d2 = u[th].mean(0), u[fi].mean(0)
                opp_deg[i0 + k] = np.degrees(np.arccos(np.clip(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-9), -1, 1)))
            if fi.any():
                dshare[i0 + k] = distal[b][fi].mean()
            cond[i0 + k] = [np.nan_to_num(opp_deg[i0 + k]) >= 120, (th & ~distal[b]).any(),
                            fi.any() and dshare[i0 + k] <= 0.5, (dg == "rf").any()]
    return cond, opp_deg, dshare


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("grasps")
    ap.add_argument("--axis", type=float, nargs=3, default=(0.0, 1.0, 0.0)); ap.add_argument("--center", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    ap.add_argument("--min_score", type=int, default=4); ap.add_argument("--out", default=""); ap.add_argument("--scores", default="")
    args = ap.parse_args()
    cond, opp_deg, dshare = structure(args.grasps, args.axis, args.center)
    score = cond.sum(1); keep = score >= args.min_score
    print(f"{len(score)} grasps: condition shares " + ", ".join(f"{n} {cond[:, i].mean():.0%}" for i, n in enumerate(COMPONENTS))
          + f"; score >= {args.min_score}: {keep.sum()} ({keep.mean():.0%})")
    if args.scores:
        np.savez(args.scores, cond=cond, score=score, opp_deg=opp_deg, distal_share=dshare)
    if args.out:
        g = dict(np.load(args.grasps, allow_pickle=True)); N = len(g["qpos"]); idx = np.where(keep)[0]
        np.savez(args.out, **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in g.items()},
                 selected_src_idx=idx, structure_score=score[idx])
        print(f"wrote {len(idx)} selected grasps -> {args.out}")
