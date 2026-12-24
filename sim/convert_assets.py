"""Convert the DGA ShadowHand URDF and YCB drill mesh to USD for IsaacLab.
Run tools/prepare_hand_urdf.py and setup/download_assets.sh first."""
import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from omni.isaac.lab.app import AppLauncher
app = AppLauncher(headless=True).app

import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.sim.converters import UrdfConverter, UrdfConverterCfg, MeshConverter, MeshConverterCfg

A = os.path.join(REPO, "assets")
hand = UrdfConverter(UrdfConverterCfg(
    asset_path=f"{A}/shadowhand_abs.urdf", usd_dir=f"{A}/usd/shadowhand", usd_file_name="shadowhand.usd",
    fix_base=True, merge_fixed_joints=False, self_collision=False, make_instanceable=False,
    default_drive_type="position", override_joint_dynamics=True,
    default_drive_stiffness=400.0, default_drive_damping=40.0, force_usd_conversion=True))
print("HAND_USD", hand.usd_path, flush=True)

drill = MeshConverter(MeshConverterCfg(
    asset_path=f"{A}/ycb/035_power_drill/google_16k/textured.obj",
    usd_dir=f"{A}/usd/drill", usd_file_name="drill.usd", make_instanceable=False,
    collision_approximation="convexDecomposition",
    mass_props=sim_utils.MassPropertiesCfg(mass=0.895),
    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
    force_usd_conversion=True))
print("DRILL_USD", drill.usd_path, flush=True)
app.close()
