"""Hand-agnostic structure descriptors of official-hand grasps around a handle (run in the `dga` env). No segment names:
only the kinematic tree (finger chains = paths from the palm to each leaf) and contact geometry (collision points within
--tol of the object, as tools/select_torque_grasps.py).
  gap       largest angular gap (deg) between contact directions around the handle axis (all contacts incl. palm)
  R         length of the mean unit contact direction around the axis (0 = evenly surrounding, 1 = one side)
  opp       generic opposition: max over chains of the angle between that chain's mean contact direction and the mean of
            the other chains' contacts (deg)
  prox      mean position of the chain contacts along their chain (0 = chain root at the palm, 1 = fingertip)
  prox_opp  the same for the opposing chain (the chain that attains `opp`)
  nchain    number of chains in contact
  prox_rest mean chain position of the OTHER chains' contacts (all chains except the opposing one)
  span      extent of the chain contacts along the handle axis, divided by the mean chain length
  span_rest the same for the other chains' contacts only
  leaf_rest share of the other chains' contact points on the LAST link of their chain (kinematic leaf; "distal")
  opp_nonleaf 1 if the opposing chain touches with a link other than its last one
  n_rest    number of other chains in contact
Pre-registered 2026-12-10 00:57, before any Exp F (grip seeds 91/92) torque result, for validation on Exp F:
  HF rule      opp >= 120 deg AND prox_opp <= 0.45   (a chain opposes the others and presses with its root half)
  HF score     0.008 z(R) + 0.182 z(opp) - 0.030 z(prox) - 0.105 z(prox_opp) + 0.073 z(nchain)   (fit on exploration
               data grip 31-32 + drill 41-42; z within the dataset)
  test: Q ~ rule/score + S_min + arm fixed effects; compared with the four-condition rule (tools/select_torque_grasps.py).
Pre-registered 2026-12-10 (second rule, chosen on exploration data only by max of the min t over grip / drill, before
looking at any validation set for these descriptors):
  HF4 rule     opp >= 120 AND opp_nonleaf AND leaf_rest <= 0.4 AND n_rest >= 3
               (a chain opposes the others and touches with a non-last link; the other chains touch mostly with
               non-last links; at least 3 other chains in contact) = the four-condition rule without segment names
Pre-registered 2026-12-10 (third rule, for validation on Exp G, scripts/run_expG.sh):
  HF2+ rule    opp >= 120 AND prox_opp <= 0.45 AND leaf_rest <= 0.4 AND n_rest >= 3
usage: python tools/handfree_features.py grasps.npz [--axis ...] [--center ...] --out feats.npz
"""
import argparse, os, sys
import numpy as np, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(REPO, "rl")); sys.path.insert(0, os.path.join(REPO, "tools"))
from official_fk import OfficialFK
from sdf_grid import load_sdf
NAMES = ("gap", "R", "opp", "prox", "prox_opp", "nchain", "prox_rest", "span", "span_rest", "leaf_rest", "opp_nonleaf", "n_rest")


def chains(fk):
    """chain id per body (-1 = palm / wrist / forearm) and per-chain root body; leaf chains from the palm's children.
    Bodies without collision geometry (e.g. Allegro BioTac tip frames) are not chain links."""
    bn = [b.replace("robot0_", "") for b in fk.body_names]; par = fk.parent; palm = [i for i, b in enumerate(bn) if b in ("palm", "palm_link", "rh_palm") or b.endswith("palm_link")][0]
    kids = {i: [j for j, p in enumerate(par) if p == i] for i in range(len(bn))}
    cid = np.full(len(bn), -1); roots = []
    for r in kids[palm]:
        stack = [r]; c = len(roots); roots.append(r)
        while stack:
            b = stack.pop(); cid[b] = c; stack += kids[b]
    return cid, roots, palm


GEOMS = {"shadow": f"{REPO}/assets/official_hand_geom.npz", "allegro": f"{REPO}/assets/official_hand_geom_allegro.npz",
         "leap": f"{REPO}/assets/official_hand_geom_leap.npz", "dex3": f"{REPO}/assets/official_hand_geom_dex3.npz",
         "mano": f"{REPO}/assets/official_hand_geom_mano.npz"}


def features(path, axis=(0.0, 1.0, 0.0), center=(0.0, 0.0, 0.0), tol=0.0015, dev="cuda", fk=None):
    g = dict(np.load(path, allow_pickle=True)); N = len(g["qpos"]); names = [str(n) for n in g["joint_names"]]
    hand = str(g["hand"]) if "hand" in g and str(g["hand"]) in GEOMS else "shadow"
    fk = fk or OfficialFK(dev, path=GEOMS[hand], max_pts_per_body=300 if hand == "shadow" else 3000); sdf = load_sdf(str(g["mesh"]), dev)
    cid, roots, palm = chains(fk); nc = len(roots)
    npts = np.bincount(fk.pt_body.cpu().numpy(), minlength=len(cid)); kids = {i: [j for j, p in enumerate(fk.parent) if p == i] for i in range(len(cid))}
    desc = lambda i: sum(npts[j] + desc(j) for j in kids[i])
    leaf = np.array([cid[i] >= 0 and npts[i] > 0 and desc(i) == 0 for i in range(len(cid))])
    a = np.asarray(axis, float); a /= np.linalg.norm(a); c = np.asarray(center, float)
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
    q = torch.tensor(g["qpos"][:, [names.index(j) for j in fk.joint_names]], device=dev).float()
    Tr = torch.eye(4, device=dev).repeat(N, 1, 1); Tr[:, :3, :3] = torch.tensor(g["hand_rot"], device=dev).float(); Tr[:, :3, 3] = torch.tensor(g["hand_pos"], device=dev).float()
    # chain length at the zero pose: root origin -> farthest collision point of the chain
    with torch.no_grad():
        T0 = fk.body_poses(torch.eye(4, device=dev)[None], torch.zeros(1, len(fk.joint_names), device=dev)); P0, pb0 = fk.surface_points(T0)
    P0, pb0 = P0[0].cpu().numpy(), pb0.cpu().numpy(); T0 = T0[0].cpu().numpy()
    L = np.array([np.linalg.norm(P0[cid[pb0] == k] - T0[roots[k], :3, 3], axis=1).max() for k in range(nc)])
    F = np.full((N, len(NAMES)), np.nan)
    for i0 in range(0, N, 128):
        with torch.no_grad():
            Tb = fk.body_poses(Tr[i0:i0 + 128], q[i0:i0 + 128]); P, pb = fk.surface_points(Tb); s = sdf(P)
        P, s, pb, Tb = P.cpu().numpy(), s.cpu().numpy(), pb.cpu().numpy(), Tb.cpu().numpy()
        for k in range(len(P)):
            m = s[k] > -tol
            if not m.any():
                continue
            b = pb[m]; ch = cid[b]; v = P[k][m] - c; u = np.c_[v @ e1, v @ e2]; u /= (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)
            ang = np.sort(np.degrees(np.arctan2(u[:, 1], u[:, 0])) % 360); gaps = np.diff(np.r_[ang, ang[0] + 360])
            f = dict(gap=gaps.max(), R=np.linalg.norm(u.mean(0)))
            inch = ch >= 0
            if inch.any():
                pos = np.array([np.linalg.norm(P[k][m][j] - Tb[k, roots[ch[j]], :3, 3]) / L[ch[j]] for j in np.where(inch)[0]])
                f["prox"] = pos.mean(); present = sorted(set(ch[inch])); f["nchain"] = len(present)
                best, bk = 0.0, None
                for kk in present:
                    a1, a2 = u[ch == kk].mean(0), u[inch & (ch != kk)].mean(0) if (inch & (ch != kk)).any() else None
                    if a2 is None:
                        continue
                    ang12 = np.degrees(np.arccos(np.clip(a1 @ a2 / (np.linalg.norm(a1) * np.linalg.norm(a2) + 1e-9), -1, 1)))
                    if ang12 > best:
                        best, bk = ang12, kk
                f["opp"] = best
                f["prox_opp"] = pos[ch[inch] == bk].mean() if bk is not None else np.nan
                ax_c = (P[k][m][inch] - c) @ a; f["span"] = (ax_c.max() - ax_c.min()) / L.mean()
                if bk is not None:
                    rest = ch[inch] != bk; f["prox_rest"] = pos[rest].mean()
                    bi = b[inch]; f["leaf_rest"] = leaf[bi][rest].mean(); f["opp_nonleaf"] = float((~leaf[bi][~rest]).any())
                    f["n_rest"] = len(set(ch[inch][rest]))
                    f["span_rest"] = (ax_c[rest].max() - ax_c[rest].min()) / L.mean()
            F[i0 + k] = [f.get(n, np.nan) for n in NAMES]
    return F


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("grasps"); ap.add_argument("--out", required=True)
    ap.add_argument("--axis", type=float, nargs=3, default=(0.0, 1.0, 0.0)); ap.add_argument("--center", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    a = ap.parse_args(); F = features(a.grasps, a.axis, a.center); np.savez(a.out, F=F, names=np.array(NAMES))
    print(a.grasps, "->", a.out, {n: round(float(np.nanmedian(F[:, i])), 3) for i, n in enumerate(NAMES)})
