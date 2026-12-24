"""Build a Dexonomy object asset for the YCB power drill in the official DGN_5k format (run in the `dexonomy` env).

The official assets are normalised meshes (centred at the origin, ~1-2 units across) scaled by the scene's `scale`.
Here: normalised = (mesh - c) / s with c the bounding-box centre and s chosen so the longest side is 1.8; the scene
scale is s, pose identity. So a point p in Dexonomy's world equals (original mesh frame point) - c.

assets/object/DGN_drill/
  processed_data/drill/mesh/simplified.obj   normalised full mesh
  processed_data/drill/mesh/handle.obj       normalised handle faces only (optional sampling mesh)
  processed_data/drill/urdf/coacd.xml        body "object", CoACD convex pieces as visual + collision geoms
  processed_data/drill/info/simplified.json  gravity centre, obb, scale 1, density 1, mass = normalised volume
  processed_data/drill/info/normalisation.json  c and s, to map back to the original mesh frame
  scene_cfg/drill/floating/full.npy          sampling on the full drill (as the official assets)
  scene_cfg_handle/drill/floating/handle.npy sampling on the handle only

usage: python tools/make_dexonomy_drill.py [--mesh other.obj --name grip]   (other objects: no handle sub-mesh,
       assets/object/DGN_<name>/, object name <name>)
       [--handle_box xlo ylo zlo xhi yhi zhi]  handle faces = face centres inside this box (original mesh frame, inf allowed);
       given -> handle.obj and scene_cfg_handle for any object (e.g. stick blender: -1 0 -1 1 0.19 1; use large values, not -inf)
"""
import argparse, json, os
import numpy as np
import trimesh
import coacd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--mesh", default="assets/ycb/035_power_drill/google_16k/textured.obj"); ap.add_argument("--name", default="drill")
ap.add_argument("--handle_box", type=float, nargs=6, default=None)
args = ap.parse_args(); NAME = args.name
SRC = os.path.join(R, args.mesh)
OUT = f"{R}/third_party/Dexonomy/assets/object/DGN_{NAME}"
P = f"{OUT}/processed_data/{NAME}"
HANDLE_X, HANDLE_Y = (-0.035, 0.02), (-0.04, 0.045)   # same handle box as dga/handle_guidance.py (original frame)
for d in ["mesh", "urdf/meshes", "info"]:
    os.makedirs(f"{P}/{d}", exist_ok=True)
for d in [f"scene_cfg/{NAME}/floating", f"scene_cfg_handle/{NAME}/floating"]:
    os.makedirs(f"{OUT}/{d}", exist_ok=True)

m = trimesh.load(SRC, force="mesh")
c = m.bounds.mean(0); s = float((m.bounds[1] - m.bounds[0]).max() / 1.8)
n = m.copy(); n.apply_translation(-c); n.apply_scale(1 / s); n.export(f"{P}/mesh/simplified.obj")
tc = m.triangles_center
if args.handle_box is None:
    keep = (tc[:, 0] > HANDLE_X[0]) & (tc[:, 0] < HANDLE_X[1]) & (tc[:, 1] >= HANDLE_Y[0]) & (tc[:, 1] < HANDLE_Y[1])
else:
    lo, hi = np.array(args.handle_box[:3]), np.array(args.handle_box[3:]); keep = np.all((tc >= lo) & (tc < hi), axis=1)
n.submesh([np.where(keep)[0]], append=True).export(f"{P}/mesh/handle.obj")
json.dump({"center": c.tolist(), "scale": s, "note": "dexonomy_world = original_mesh_frame - center"}, open(f"{P}/info/normalisation.json", "w"))

parts = coacd.run_coacd(coacd.Mesh(n.vertices, n.faces), threshold=0.04, max_convex_hull=32)
vol = 0.0
xml = ['<mujoco model="MuJoCo Model">', '  <compiler angle="radian" meshdir="."/>', '  <asset>']
geoms = []
for i, (v, f) in enumerate(parts):
    t = trimesh.Trimesh(v, f); t.export(f"{P}/urdf/meshes/convex_piece_{i:03d}.obj"); vol += abs(t.volume)
    xml.append(f'    <mesh name="convex_piece_{i:03d}.obj" file="meshes/convex_piece_{i:03d}.obj"/>')
    geoms += [f'      <geom name="object_visual_{i}" type="mesh" contype="0" conaffinity="0" density="0" mesh="convex_piece_{i:03d}.obj"/>',
              f'      <geom name="object_collision_{i}" type="mesh" mesh="convex_piece_{i:03d}.obj"/>']
xml += ['  </asset>', '  <worldbody>', '    <body name="object">'] + geoms + ['    </body>', '  </worldbody>', '</mujoco>']
open(f"{P}/urdf/coacd.xml", "w").write("\n".join(xml))
obb = trimesh.bounds.oriented_bounds(n)[1]
json.dump({"gravity_center": n.center_mass.tolist(), "obb": obb.tolist(), "scale": 1.0, "density": 1.0, "mass": vol},
          open(f"{P}/info/simplified.json", "w"), indent=1)
for sub, fp, name in [("scene_cfg", "simplified.obj", "full"), ("scene_cfg_handle", "handle.obj", "handle")][: 2 if (NAME == "drill" or args.handle_box is not None) else 1]:
    cfg = {"scene": {NAME: {"type": "rigid_object", "file_path": f"../../../processed_data/{NAME}/mesh/{fp}",
                               "xml_path": f"../../../processed_data/{NAME}/urdf/coacd.xml",
                               "info_path": f"../../../processed_data/{NAME}/info/simplified.json",
                               "scale": np.array([s, s, s]), "pose": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])}},
           "scene_id": f"{NAME}/floating/{name}", "task": {"type": "force_closure", "obj_name": NAME}}
    np.save(f"{OUT}/{sub}/{NAME}/floating/{name}.npy", cfg, allow_pickle=True)
print(f"normalised: centre {np.round(c, 4)}, scale {s:.5f}; {len(parts)} convex pieces; handle {keep.sum()} faces -> {OUT}")
