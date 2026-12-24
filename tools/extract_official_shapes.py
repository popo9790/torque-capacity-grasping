"""Collision-shape parameters of the IsaacLab official Shadow Hand (run with isaaclab.sh), for building a MuJoCo copy of
its collision geometry (tools/make_dexonomy_official_hand.py). Saves assets/official_hand_shapes.npz: per shape the body
name, type (Capsule / Cube / Sphere / Mesh), parameters (capsule radius, half-length along its axis; cube half-sizes incl.
scale; sphere radius) and the shape->body transform (scale removed); meshes as vertices / triangles in the body frame.

usage (IsaacLab dir): ./isaaclab.sh -p <repo>/tools/extract_official_shapes.py [--hand allegro]   (-> *_allegro.npz)
"""
import argparse, os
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
from pxr import Usd, UsdGeom, UsdPhysics

sim = SimulationContext(SimulationCfg(dt=0.01))
HAND_CFG.spawn.func("/World/Off", HAND_CFG.spawn)
T0 = Usd.TimeCode.Default()
M = lambda p: np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(T0)).T
prims = list(Usd.PrimRange(sim.stage.GetPrimAtPath("/World/Off"), Usd.TraverseInstanceProxies()))
out = dict(body=[], type=[], params=[], T=[], verts=[], faces=[])
for p in prims:
    if not p.HasAPI(UsdPhysics.CollisionAPI):
        continue
    b = p
    while b and not b.HasAPI(UsdPhysics.RigidBodyAPI):
        b = b.GetParent()
    if not b:
        continue
    Tb = np.linalg.inv(M(b)) @ M(p); S = np.linalg.norm(Tb[:3, :3], axis=0); Tn = Tb.copy(); Tn[:3, :3] /= S
    t = p.GetTypeName(); prm, V, F = np.zeros(3), np.zeros((0, 3)), np.zeros((0, 3), int)
    if t == "Capsule":
        c = UsdGeom.Capsule(p); ax = "XYZ".index(c.GetAxisAttr().Get()); oth = [i for i in range(3) if i != ax]
        # capsule along local z in MuJoCo: rotate so that the USD axis maps to z
        Rz = np.eye(3)[:, [oth[0], oth[1], ax]]; Tn[:3, :3] = Tn[:3, :3] @ Rz
        prm = np.array([c.GetRadiusAttr().Get() * S[oth].mean(), c.GetHeightAttr().Get() / 2 * S[ax], 0.0])
    elif t == "Cube":
        prm = UsdGeom.Cube(p).GetSizeAttr().Get() / 2 * S
    elif t == "Sphere":
        prm = np.array([UsdGeom.Sphere(p).GetRadiusAttr().Get() * S.mean(), 0, 0])
    elif t == "Mesh":
        m = UsdGeom.Mesh(p); v = np.array(m.GetPointsAttr().Get()); fc = np.array(m.GetFaceVertexCountsAttr().Get()); fi = np.array(m.GetFaceVertexIndicesAttr().Get())
        tris, k = [], 0
        for cnt in fc:
            tris += [[fi[k], fi[k + i], fi[k + i + 1]] for i in range(1, cnt - 1)]; k += cnt
        V = (Tb @ np.c_[v, np.ones(len(v))].T).T[:, :3]; F = np.array(tris); Tn = np.eye(4)
    else:
        print("skip", t, p.GetPath()); continue
    out["body"].append(b.GetName()); out["type"].append(t); out["params"].append(prm); out["T"].append(Tn); out["verts"].append(V); out["faces"].append(F)
    print(f"{b.GetName():18s} {t:8s} {np.round(prm * 1000, 2)} mm  pos {np.round(Tn[:3, 3] * 1000, 1)}  scale {np.round(S, 3)}", flush=True)
np.savez(f"{R}/assets/official_hand_shapes{SUFFIX}.npz", body=np.array(out["body"]), type=np.array(out["type"]), params=np.stack(out["params"]),
         T=np.stack(out["T"]), verts=np.array(out["verts"], dtype=object), faces=np.array(out["faces"], dtype=object))
app.close()
