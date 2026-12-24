"""Allegro, Exp AA (exploratory, 2026-12-18): which links touch (gap < 1.5 mm, official geometry) in base vs rec, and which
touching links go with the rec grasps' shortfall in Q. Shortfall = Q minus the Q the base arm's fit (Q ~ capacity + S_min +
S_min^2) predicts from the grasp's capacity and S_min; regressed on link-touch indicators within the rec arm.
usage (dga env, repo root): python tools/allegro_links_analysis.py [hand]
"""
import os, sys
import numpy as np, torch
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/tools"); sys.path.insert(0, f"{R}/rl")
from official_fk import OfficialFK
from sdf_grid import load_sdf
from handfree_features import GEOMS
from expAA_analysis import arm, ols
h = sys.argv[1] if len(sys.argv) > 1 else "allegro"


def touch(path):
    g = dict(np.load(path, allow_pickle=True)); names = [str(n) for n in g["joint_names"]]
    fk = OfficialFK("cuda", path=GEOMS[h], max_pts_per_body=1000 if h == "shadow" else 3000); sdf = load_sdf(str(g["mesh"]), "cuda")
    q = torch.tensor(g["qpos"][:, [names.index(j) for j in fk.joint_names]], device="cuda").float(); N = len(q)
    out = np.zeros((N, len(fk.body_names)), bool)
    for i0 in range(0, N, 50):
        T = torch.eye(4, device="cuda").repeat(min(50, N - i0), 1, 1)
        T[:, :3, :3] = torch.tensor(g["hand_rot"][i0:i0 + 50], device="cuda").float(); T[:, :3, 3] = torch.tensor(g["hand_pos"][i0:i0 + 50], device="cuda").float()
        P, pb = fk.surface_points(fk.body_poses(T, q[i0:i0 + 50])); s = sdf(P).detach()
        smax = torch.full((len(T), len(fk.body_names)), -1.0, device="cuda").scatter_reduce(1, pb.expand(len(T), -1), s, "amax")
        out[i0:i0 + 50] = (smax > -0.0015).cpu().numpy()
    return out, [b.replace("robot0_", "") for b in fk.body_names]


if __name__ == "__main__":
    A, B = arm("base", h), arm("rec", h)
    TA, names = touch(f"{R}/grasps/z/base_{h}_test.npz"); TB, _ = touch(f"{R}/grasps/z/rec_{h}_test.npz")
    z = lambda s: (s - A["sm"].mean()) / A["sm"].std()
    X = lambda D: np.c_[D["cap"], np.ones(len(D["q"])), z(D["sm"]), z(D["sm"]) ** 2]
    b, _ = ols(A["q"], X(A)); resB = B["q"] - X(B) @ b; resA = A["q"] - X(A) @ b
    print(f"== {h}: rec shortfall vs the base fit: mean {resB.mean():+.2f} (base {resA.mean():+.2f}); touching links median {np.median(TA.sum(1)):.0f} -> {np.median(TB.sum(1)):.0f}")
    print(f"   {'link':22s} touch base -> rec | rec: Q shortfall with / without this link")
    for k in np.argsort(-(TB.mean(0) - TA.mean(0))):
        if max(TA[:, k].mean(), TB[:, k].mean()) < 0.05:
            continue
        w, wo = resB[TB[:, k]], resB[~TB[:, k]]
        print(f"   {names[k]:22s} {TA[:, k].mean():4.0%} -> {TB[:, k].mean():4.0%} | {w.mean():+.2f} (n {len(w)}) / {wo.mean():+.2f} (n {len(wo)})")
