"""Make an SDF-collision copy of the drill USD -> assets/usd/drill_sdf/drill.usd (for drill_test.py --collision sdf).

The default drill.usd uses convex decomposition, which fills the gap between the handle and the trigger/body.
Grasps that wrap the handle put fingers in that gap, start inside the collision shape and get the drill
pushed out of the hand. An SDF collider keeps the concave shape.
Run sim/convert_assets.py first.
Usage: ./isaaclab.sh -p sim/convert_drill_sdf.py [--resolution 256]
"""
import argparse, os, shutil
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from omni.isaac.lab.app import AppLauncher
ap = argparse.ArgumentParser()
ap.add_argument("--resolution", type=int, default=256, help="SDF grid resolution")
args = ap.parse_args()
app = AppLauncher(headless=True).app

from pxr import Usd, UsdPhysics, PhysxSchema

src_dir = os.path.join(REPO, "assets", "usd", "drill")
dst_dir = os.path.join(REPO, "assets", "usd", "drill_sdf")
shutil.rmtree(dst_dir, ignore_errors=True)
shutil.copytree(src_dir, dst_dir)
stage = Usd.Stage.Open(os.path.join(dst_dir, "drill.usd"))
n = 0
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
        UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Set("sdf")
        sdf = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim)
        sdf.CreateSdfResolutionAttr().Set(args.resolution)
        if prim.HasAPI(PhysxSchema.PhysxConvexDecompositionCollisionAPI):
            prim.RemoveAPI(PhysxSchema.PhysxConvexDecompositionCollisionAPI)
        n += 1
        print("SDF collision on", prim.GetPath(), flush=True)
stage.GetRootLayer().Save()
for layer in stage.GetUsedLayers():  # converter output may keep collision props in a sublayer / payload
    if layer.dirty:
        layer.Save()
print(f"DRILL_SDF_USD {dst_dir}/drill.usd ({n} collision prims)", flush=True)
app.close()
