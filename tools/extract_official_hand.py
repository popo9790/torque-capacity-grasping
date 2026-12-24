"""Extract the IsaacLab official Shadow Hand's kinematic tree and collision shapes from its USD (run with isaaclab.sh).

Saves assets/official_hand_geom.npz:
  bodies            body names (robot0_*), parent index (-1 = root), joint name / axis (in the joint frame) / frames
                    local0 (in the parent body) and local1 (in the child body) as 4x4 matrices
  surface points    collision-surface points of every body in the body frame (capsules / boxes / meshes), ~2 mm spacing
Body frame convention: the rigid-body prim's frame. Child pose = parent @ local0 @ Rot(axis, q) @ inv(local1).

usage (IsaacLab dir): ./isaaclab.sh -p <repo>/tools/extract_official_hand.py [--hand allegro]   (-> *_allegro.npz)
"""
import argparse, os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from omni.isaac.lab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--hand", default="shadow", choices=["shadow", "allegro", "leap", "dex3", "mano"])
AppLauncher.add_app_launcher_args(ap); args = ap.parse_args(); args.headless = True
app = AppLauncher(args).app
import numpy as np
from omni.isaac.lab.sim import SimulationContext, SimulationCfg
from omni.isaac.lab_assets.shadow_hand import SHADOW_HAND_CFG
from omni.isaac.lab_assets.allegro import ALLEGRO_HAND_CFG
import sys; sys.path.insert(0, os.path.join(R, "rl"))
from common import leap_hand_cfg, dex3_hand_cfg, mano_hand_cfg
HAND_CFG = {"shadow": SHADOW_HAND_CFG, "allegro": ALLEGRO_HAND_CFG, "leap": leap_hand_cfg("/World/Off") if args.hand == "leap" else None,
            "dex3": dex3_hand_cfg("/World/Off") if args.hand == "dex3" else None,
            "mano": mano_hand_cfg("/World/Off") if args.hand == "mano" else None}[args.hand]
SUFFIX = "" if args.hand == "shadow" else f"_{args.hand}"
from pxr import Usd, UsdGeom, UsdPhysics, Gf

sim = SimulationContext(SimulationCfg(dt=0.01))
HAND_CFG.spawn.func("/World/Off", HAND_CFG.spawn)
stage = sim.stage
rng = np.random.default_rng(0)
T0 = Usd.TimeCode.Default()


def M(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(T0)).T


def frame(pos, rot):
    q = rot  # Gf.Quatf
    w, (x, y, z) = q.GetReal(), q.GetImaginary()
    Rm = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4); T[:3, :3] = Rm; T[:3, 3] = np.array(pos); return T


prims = list(Usd.PrimRange(stage.GetPrimAtPath("/World/Off"), Usd.TraverseInstanceProxies()))
bodies = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
bname = [b.GetName() for b in bodies]; bpath = [str(b.GetPath()) for b in bodies]
parent = [-1] * len(bodies); jname = [""] * len(bodies); jaxis = [np.zeros(3)] * len(bodies)
L0 = [np.eye(4)] * len(bodies); L1 = [np.eye(4)] * len(bodies); jlim = [(0.0, 0.0)] * len(bodies)
for p in prims:
    if p.IsA(UsdPhysics.Joint):
        j = UsdPhysics.Joint(p); b0 = j.GetBody0Rel().GetTargets(); b1 = j.GetBody1Rel().GetTargets()
        if not b1 or str(b1[0]) not in bpath:
            continue
        c = bpath.index(str(b1[0])); par = bpath.index(str(b0[0])) if b0 and str(b0[0]) in bpath else -1
        parent[c] = par; jname[c] = p.GetName()
        L0[c] = frame(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get())
        L1[c] = frame(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())
        if p.IsA(UsdPhysics.RevoluteJoint):
            rj = UsdPhysics.RevoluteJoint(p); ax = rj.GetAxisAttr().Get()
            jaxis[c] = np.eye(3)["XYZ".index(ax)]
            jlim[c] = (rj.GetLowerLimitAttr().Get() or 0.0, rj.GetUpperLimitAttr().Get() or 0.0)
        else:
            jname[c] = "fixed:" + p.GetName()


def sample(p):
    t = p.GetTypeName(); n = 0
    if t == "Capsule":
        c = UsdGeom.Capsule(p); r = c.GetRadiusAttr().Get(); h = c.GetHeightAttr().Get(); ax = "XYZ".index(c.GetAxisAttr().Get())
        area = 2 * np.pi * r * h + 4 * np.pi * r * r; n = max(60, int(area / 4e-6))
        u = rng.normal(size=(n, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
        side = rng.random(n) < (2 * np.pi * r * h) / area
        pts = u * r
        cyl = np.stack([np.cos(a := rng.uniform(0, 2 * np.pi, n)), np.sin(a)], 1) * r
        other = [i for i in range(3) if i != ax]
        pts[side, other[0]] = cyl[side, 0]; pts[side, other[1]] = cyl[side, 1]; pts[side, ax] = rng.uniform(-h / 2, h / 2, side.sum())
        pts[~side, ax] += np.sign(pts[~side, ax]) * h / 2
    elif t == "Cube":
        s = UsdGeom.Cube(p).GetSizeAttr().Get(); pts = []
        for f in range(6):
            a, sg = f // 2, (1 if f % 2 else -1)
            q = rng.uniform(-s / 2, s / 2, (200, 3)); q[:, a] = sg * s / 2; pts.append(q)
        pts = np.concatenate(pts)
    elif t == "Sphere":
        r = UsdGeom.Sphere(p).GetRadiusAttr().Get(); u = rng.normal(size=(200, 3)); pts = u / np.linalg.norm(u, axis=1, keepdims=True) * r
    elif t == "Mesh":
        import trimesh
        m = UsdGeom.Mesh(p); v = np.array(m.GetPointsAttr().Get()); fc = np.array(m.GetFaceVertexCountsAttr().Get()); fi = np.array(m.GetFaceVertexIndicesAttr().Get())
        tris = []; k = 0
        for cnt in fc:
            for i in range(1, cnt - 1):
                tris.append([fi[k], fi[k + i], fi[k + i + 1]])
            k += cnt
        tm = trimesh.Trimesh(v, np.array(tris), process=False)
        pts = trimesh.sample.sample_surface_even(tm, max(100, int(tm.area / 4e-6)))[0] if tm.area > 0 else v
    else:
        return None, t
    return pts, t


surf = {i: [] for i in range(len(bodies))}; kinds = {i: set() for i in range(len(bodies))}
for p in prims:
    if p.HasAPI(UsdPhysics.CollisionAPI):
        b = p
        while b and not b.HasAPI(UsdPhysics.RigidBodyAPI):
            b = b.GetParent()
        if not b:
            continue
        i = bpath.index(str(b.GetPath())); pts, t = sample(p)
        if pts is None:
            print("skip shape", t, p.GetPath()); continue
        Tb = np.linalg.inv(M(b)) @ M(p)                      # shape -> body (includes any scale)
        surf[i].append((Tb @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]); kinds[i].add(t)
pts = [np.concatenate(surf[i]) if surf[i] else np.zeros((0, 3)) for i in range(len(bodies))]
Mw = np.stack([M(b) for b in bodies])                         # zero-pose world transforms (for the FK check)
np.savez(f"{R}/assets/official_hand_geom{SUFFIX}.npz", body_names=np.array(bname), parent=np.array(parent), joint_names=np.array(jname),
         joint_axis=np.stack(jaxis), local0=np.stack(L0), local1=np.stack(L1), joint_limits=np.array(jlim), zero_pose_world=Mw,
         points=np.array(pts, dtype=object), kinds=np.array([",".join(sorted(kinds[i])) for i in range(len(bodies))]))
for i, n in enumerate(bname):
    print(f"{n:18s} parent {bname[parent[i]] if parent[i] >= 0 else '-':18s} joint {jname[i]:14s} axis {jaxis[i]} pts {len(pts[i]):5d} {','.join(sorted(kinds[i]))}", flush=True)
app.close()
