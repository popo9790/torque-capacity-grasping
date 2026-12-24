"""Corrected IsaacLab copy of DGA's ShadowHand URDF -> assets/shadowhand_fixed.urdf

DGA's sr_grasp_description .obj meshes are Y-up. DGA's own hand model (utils/handmodel.py) rotates every mesh by
+90 deg about x (pts[:, [0, 2, 1]], then negate y) before applying the URDF visual origin, but the URDF itself does
not encode that rotation. Imported as-is into IsaacLab, every finger mesh is turned 90 deg sideways (the fingers look
detached from the palm and the fingertip collision meshes are mis-oriented), and most finger links collide as 8 mm
boxes. This script:
  1. bakes the +90 deg x-rotation into every mesh <visual>/<collision> origin (same as DGA), and
  2. (--mesh_collision) replaces each link's collision geometry by its visual mesh (convex hull in PhysX),
     so physics uses the same hand surface DGA optimized against,
plus the inertia fix of tools/prepare_hand_urdf.py.
Usage: python tools/prepare_hand_urdf_fixed.py [--mesh_collision]
"""
import os, sys, copy
import numpy as np
import xml.etree.ElementTree as ET
from transforms3d.euler import euler2mat, mat2euler

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dga = os.path.join(REPO, "third_party", "DexGrasp-Anything")
src = os.path.join(dga, "assets/urdf/sr_grasp_description/urdf/shadowhand.urdf")
mesh_dir = os.path.join(dga, "assets/urdf/sr_grasp_description/meshes/")
mesh_collision = "--mesh_collision" in sys.argv
R_FIX = euler2mat(np.pi / 2, 0, 0)  # DGA: p' = (x, -z, y)
txt = open(src).read().replace("package://sr_grasp_description/meshes/", mesh_dir)
root = ET.fromstring(txt)

def fix_origin(el):
    o = el.find("origin")
    if o is None:
        o = ET.SubElement(el, "origin"); o.set("xyz", "0 0 0"); o.set("rpy", "0 0 0")
    rpy = [float(v) for v in (o.get("rpy") or "0 0 0").split()]
    r, p, y = mat2euler(euler2mat(*rpy) @ R_FIX)
    o.set("rpy", f"{r:.6f} {p:.6f} {y:.6f}")

for link in root.findall("link"):
    vis = link.find("visual")
    for el in link.findall("visual") + link.findall("collision"):
        g = el.find("geometry")
        if g is not None and g.find("mesh") is not None:
            fix_origin(el)
    if mesh_collision and vis is not None and vis.find("geometry/mesh") is not None:
        for c in link.findall("collision"):
            link.remove(c)
        c = copy.deepcopy(vis); c.tag = "collision"
        for m in c.findall("material"):
            c.remove(m)
        link.append(c)
    i = link.find("inertial")  # inertia fix (as tools/prepare_hand_urdf.py)
    if i is None or link.get("name") == "forearm":
        continue
    m = float(i.find("mass").get("value"))
    if m <= 0:
        i.find("mass").set("value", "0.005"); m = 0.005
    I = max(m * 0.4 * 0.015 ** 2, 1e-7); t = i.find("inertia")
    for k in ("ixx", "iyy", "izz"): t.set(k, f"{I:.3e}")
    for k in ("ixy", "ixz", "iyz"): t.set(k, "0")
name = "shadowhand_fixed_meshcol.urdf" if mesh_collision else "shadowhand_fixed.urdf"
dst = os.path.join(REPO, "assets", name)
ET.ElementTree(root).write(dst)
print("wrote", dst)
