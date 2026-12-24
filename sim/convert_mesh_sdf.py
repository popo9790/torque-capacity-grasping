"""Convert an object mesh (.obj) to a USD rigid body with an SDF collider (keeps concave detail such as grip ribs).
Usage: ./isaaclab.sh -p sim/convert_mesh_sdf.py --mesh assets/cylinder/grip_r20_h120.obj --out assets/usd/grip [--resolution 256]"""
import argparse, os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from omni.isaac.lab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--mesh", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--resolution", type=int, default=256)
args = ap.parse_args(); app = AppLauncher(headless=True).app
from omni.isaac.lab.sim.converters import MeshConverter, MeshConverterCfg
import omni.isaac.lab.sim as sim_utils
from pxr import Usd, UsdPhysics, PhysxSchema
mesh, out = os.path.join(REPO, args.mesh), os.path.join(REPO, args.out)
name = os.path.splitext(os.path.basename(mesh))[0]
conv = MeshConverter(MeshConverterCfg(asset_path=mesh, usd_dir=out, usd_file_name=f"{name}.usd", make_instanceable=False,
                                      collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                                      mass_props=sim_utils.MassPropertiesCfg(mass=1.0), rigid_props=sim_utils.RigidBodyPropertiesCfg()))
stage = Usd.Stage.Open(conv.usd_path); n = 0
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
        UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Set("sdf")
        PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim).CreateSdfResolutionAttr().Set(args.resolution)
        if prim.HasAPI(PhysxSchema.PhysxConvexDecompositionCollisionAPI):
            prim.RemoveAPI(PhysxSchema.PhysxConvexDecompositionCollisionAPI)
        n += 1
stage.GetRootLayer().Save()
for layer in stage.GetUsedLayers():
    if layer.dirty:
        layer.Save()
print(f"MESH_SDF_USD {conv.usd_path} ({n} collision prims)", flush=True)
app.close()
