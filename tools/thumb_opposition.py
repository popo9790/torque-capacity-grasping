"""Thumb opposition of official-hand grasps around a handle axis (run in the `dga` env).

For each grasp: the hand collision points within --tol of the object (official FK, rl/official_fk.py); the angle around
the handle axis between the mean direction of the thumb contacts and that of the other fingers' contacts
(palm / little metacarpal excluded). 180 deg = thumb straight across the handle from the fingers; NaN = no thumb or no
finger contact. Pre-registered selection rule (2026-12-08, chosen on seeds 12-14, validated on fresh seeds): >= 120 deg.

usage: python tools/thumb_opposition.py grasps/dtq/fc_s21_held.npz [--axis 0 1 0] [--center 0 0 0] [--out feats.npz]
"""
import argparse, os, sys
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(REPO, "rl")); sys.path.insert(0, os.path.join(REPO, "tools"))
from official_fk import OfficialFK
from sdf_grid import load_sdf


def thumb_opposition(path, axis=(0.0, 1.0, 0.0), center=(0.0, 0.0, 0.0), tol=0.0015, dev="cuda", digits=False, ovr=False):
    """digits=False: thumb vs the other fingers. digits=True (hand-agnostic): the largest angle between the mean contact
    directions of any two digits (palm / metacarpal / wrist excluded), as the Dexonomy opposition filter.
    ovr=True (hand-agnostic, one-vs-rest): for each digit, the angle between its mean contact direction and the mean
    direction of all other digits' contacts; the largest over digits (the thumb rule without naming the thumb)."""
    g = dict(np.load(path, allow_pickle=True)); N = len(g["qpos"]); names = [str(n) for n in g["joint_names"]]
    fk = OfficialFK(dev, max_pts_per_body=300); sdf = load_sdf(str(g["mesh"]), dev)
    palm = [i for i, b in enumerate(fk.body_names) if b in ("robot0_palm", "robot0_lfmetacarpal", "robot0_forearm", "robot0_wrist")]
    thumb = [i for i, b in enumerate(fk.body_names) if "robot0_th" in b]
    a = np.asarray(axis, float); a /= np.linalg.norm(a); c = np.asarray(center, float)
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
    q = torch.tensor(g["qpos"][:, [names.index(j) for j in fk.joint_names]], device=dev).float()
    Tr = torch.eye(4, device=dev).repeat(N, 1, 1); Tr[:, :3, :3] = torch.tensor(g["hand_rot"], device=dev).float(); Tr[:, :3, 3] = torch.tensor(g["hand_pos"], device=dev).float()
    out = np.full(N, np.nan)
    for i0 in range(0, N, 128):
        with torch.no_grad():
            P, pb = fk.surface_points(fk.body_poses(Tr[i0:i0 + 128], q[i0:i0 + 128])); s = sdf(P)
        P, s, pb = P.cpu().numpy(), s.cpu().numpy(), pb.cpu().numpy()
        for k in range(len(P)):
            m = s[k] > -tol
            v = P[k][m] - c; b = pb[m]; u = np.c_[v @ e1, v @ e2]
            if digits:
                dg = {}
                for uu, bb in zip(u, b):
                    if bb in palm or fk.body_names[bb] in ("robot0_hand_mount",):
                        continue
                    nm = fk.body_names[bb].replace("robot0_", "")[:2]
                    if nm in ("th", "ff", "mf", "rf", "lf"):
                        dg.setdefault(nm, []).append(uu / (np.linalg.norm(uu) + 1e-9))
                if ovr:
                    ks = list(dg); best = np.nan
                    if len(ks) >= 2:
                        angs = []
                        for kk in ks:
                            d1 = np.mean(dg[kk], 0); d2 = np.mean([x for k2 in ks if k2 != kk for x in dg[k2]], 0)
                            angs.append(np.degrees(np.arccos(np.clip(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-9), -1, 1))))
                        best = max(angs)
                    out[i0 + k] = best
                    continue
                dd = [np.mean(v, 0) for v in dg.values()]
                best = np.nan if len(dd) < 2 else max(np.degrees(np.arccos(np.clip(dd[i] @ dd[j] / (np.linalg.norm(dd[i]) * np.linalg.norm(dd[j]) + 1e-9), -1, 1)))
                                                      for i in range(len(dd)) for j in range(i + 1, len(dd)))
                out[i0 + k] = best
                continue
            th = np.isin(b, thumb); fi = ~th & ~np.isin(b, palm)
            if th.any() and fi.any():
                d1 = (u[th] / (np.linalg.norm(u[th], axis=1, keepdims=True) + 1e-9)).mean(0)
                d2 = (u[fi] / (np.linalg.norm(u[fi], axis=1, keepdims=True) + 1e-9)).mean(0)
                out[i0 + k] = np.degrees(np.arccos(np.clip(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-9), -1, 1)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("grasps"); ap.add_argument("--axis", type=float, nargs=3, default=(0.0, 1.0, 0.0))
    ap.add_argument("--center", type=float, nargs=3, default=(0.0, 0.0, 0.0)); ap.add_argument("--out", default="")
    ap.add_argument("--digits", action="store_true", help="hand-agnostic: max opposition between any two digits")
    ap.add_argument("--ovr", action="store_true", help="hand-agnostic: max one-digit-vs-rest opposition (implies --digits)")
    args = ap.parse_args()
    o = thumb_opposition(args.grasps, args.axis, args.center, digits=args.digits or args.ovr, ovr=args.ovr)
    print(f"{len(o)} grasps: thumb opposition median {np.nanmedian(o):.0f} deg; >= 120 deg: {np.mean(o >= 120):.0%}; no thumb/finger contact {np.mean(np.isnan(o)):.0%}")
    if args.out:
        np.savez(args.out, thumb_opp=o)
