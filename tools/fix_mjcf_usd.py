"""Make a USD produced by IsaacLab's convert_mjcf.py usable as an articulated hand (run with isaaclab.sh). Three fixes
found on the LEAP Hand (menagerie MJCF):
  1. no defaultPrim -> referencing the file spawns nothing: set it to the first root prim;
  2. revolute joints carry a PhysicsDriveAPI:X (a D6 linear-axis drive) instead of PhysicsDriveAPI:angular, so PhysX has
     no drive on them: the joints never move to their targets and the fingers exert no grip force -> replace by an
     angular drive (same stiffness / damping; IsaacLab's actuator config overrides them at runtime);
  3. no physics material on the colliders -> bind one (static / dynamic friction 1.0, average combine), as the IsaacLab
     Shadow / Allegro assets have (the env overrides friction per shape).
  4. optional --mass REGEX=KG ...: set the mass of rigid bodies whose name matches (MANO: the MJCF has 1 g links with
     1e-4 kg m^2 inertia and a massless palm); inertia set to m (8 mm)^2 per axis, centre of mass unchanged.
usage (IsaacLab dir): ./isaaclab.sh -p <repo>/tools/fix_mjcf_usd.py <file.usd> [--mass 'rh_palm=0.4' '.*1x=0.012' ...]
"""
import re, sys
from omni.isaac.lab.app import AppLauncher
path = sys.argv[1]; MASS = [(re.compile(k), float(v)) for k, v in (x.split("=") for x in sys.argv[3:])] if "--mass" in sys.argv else []
sys.argv = sys.argv[:1]
app = AppLauncher(headless=True).app
from pxr import Usd, UsdPhysics, UsdShade, PhysxSchema, Gf
st = Usd.Stage.Open(path); roots = list(st.GetPseudoRoot().GetChildren())
if not st.GetDefaultPrim():
    st.SetDefaultPrim(roots[0])
root = st.GetDefaultPrim(); nd = nc = 0
for q in st.Traverse():
    if q.IsA(UsdPhysics.RevoluteJoint) and q.HasAPI(UsdPhysics.DriveAPI, "X"):
        old = UsdPhysics.DriveAPI(q, "X"); k = old.GetStiffnessAttr().Get() or 0.0; c = old.GetDampingAttr().Get() or 0.0
        q.RemoveAPI(UsdPhysics.DriveAPI, "X")
        for a in [a.GetName() for a in q.GetAttributes() if a.GetName().startswith("drive:X:")]:
            q.RemoveProperty(a)
        d = UsdPhysics.DriveAPI.Apply(q, "angular"); d.CreateTypeAttr("force"); d.CreateStiffnessAttr(k); d.CreateDampingAttr(c)
        d.CreateMaxForceAttr(3.4e38); d.CreateTargetPositionAttr(0.0); nd += 1
mp = root.GetPath().AppendChild("PhysicsMaterial")
if not st.GetPrimAtPath(mp):
    mat = UsdShade.Material.Define(st, mp); m = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    m.CreateStaticFrictionAttr(1.0); m.CreateDynamicFrictionAttr(1.0); m.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr("average")
    for q in st.Traverse():
        if q.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(q).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics"); nc += 1
nm = 0
for q in st.Traverse():
    if q.HasAPI(UsdPhysics.RigidBodyAPI):
        for rx, kg in MASS:
            if rx.fullmatch(q.GetName()):
                mp_ = UsdPhysics.MassAPI.Apply(q); mp_.CreateMassAttr(kg); mp_.CreateDiagonalInertiaAttr(Gf.Vec3f(*[kg * 0.008 ** 2] * 3)); nm += 1; break
st.GetRootLayer().Save()
print(f"[fix_mjcf_usd] default prim {st.GetDefaultPrim().GetPath()}; angular drives on {nd} joints; material on {nc} colliders; mass set on {nm} bodies", flush=True)
app.close()
