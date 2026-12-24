"""Make an IsaacLab-importable copy of DGA's ShadowHand URDF -> assets/shadowhand_abs.urdf

1. package://sr_grasp_description/meshes/ -> absolute path (URDF importer can't resolve package://)
2. replace the original inertia tensors (0.1 kg m^2 on 10 g finger links, zeros on others -> PhysX errors)
   with a small solid approximation I = 0.4 m r^2, r = 1.5 cm (zero-mass tip links get 5 g).
Usage: python tools/prepare_hand_urdf.py [DGA_ROOT]
"""
import os, sys
import xml.etree.ElementTree as ET
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dga = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "third_party", "DexGrasp-Anything"))
src = os.path.join(dga, "assets/urdf/sr_grasp_description/urdf/shadowhand.urdf")
mesh_dir = os.path.join(dga, "assets/urdf/sr_grasp_description/meshes/")
txt = open(src).read().replace("package://sr_grasp_description/meshes/", mesh_dir)
root = ET.fromstring(txt)
for link in root.findall("link"):
    i = link.find("inertial")
    if i is None or link.get("name") == "forearm":  # forearm is the fixed base
        continue
    m = float(i.find("mass").get("value"))
    if m <= 0:
        i.find("mass").set("value", "0.005"); m = 0.005
    I = max(m * 0.4 * 0.015 ** 2, 1e-7)
    t = i.find("inertia")
    for k in ("ixx", "iyy", "izz"): t.set(k, f"{I:.3e}")
    for k in ("ixy", "ixz", "iyz"): t.set(k, "0")
dst = os.path.join(REPO, "assets", "shadowhand_abs.urdf")
ET.ElementTree(root).write(dst)
print("wrote", dst)
