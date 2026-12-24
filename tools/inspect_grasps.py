"""Geometric check of DGA grasps on the drill (run in the `dga` env; set DGA_ROOT if DGA is not in third_party/).
For each grasp: #hand surface pts within 5mm of drill, max penetration, grasp centroid region.
Writes a PNG with 3 views of the first few grasps."""
import sys, os, numpy as np, torch, trimesh
DGA_ROOT = os.environ.get("DGA_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "DexGrasp-Anything"))
sys.path.insert(0, DGA_ROOT); os.chdir(DGA_ROOT)
from utils.handmodel import get_handmodel
from utils.rot6d import rot_to_orthod6d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

f, png = sys.argv[1], sys.argv[2]
g = np.load(f); K = len(g["qpos"])
mesh = trimesh.load(str(g["mesh"]), force="mesh")
dev = "cuda"
hm = get_handmodel(batch_size=K, device=dev)
R = torch.tensor(g["hand_rot"], device=dev, dtype=torch.float32)
q = torch.cat([torch.tensor(g["hand_pos"], device=dev).float(), rot_to_orthod6d(R).float(),
               torch.tensor(g["qpos"], device=dev).float()], -1)
pts = hm.get_surface_points(q=q).detach().cpu().numpy()  # K x P x 3 (mesh frame)
pq = trimesh.proximity.ProximityQuery(mesh)
rows = []
for k in range(K):
    sd = pq.signed_distance(pts[k])  # >0 inside (trimesh convention)
    contact = np.abs(sd) < 0.005
    pen = max(sd.max(), 0.0)
    c = pts[k][contact].mean(0) if contact.any() else pts[k].mean(0)
    region = ("chuck/front" if c[0] < -0.07 else "top/motor" if c[1] >= 0.045 else "battery/base" if c[1] < -0.04
              else "handle" if -0.035 < c[0] < 0.02 else "other")
    rows.append((k, int(contact.sum()), pen * 1000, region, c))
    print(f"grasp {k:3d}: contacts={contact.sum():4d}  max_pen={pen*1000:6.1f}mm  region={region:12s} centroid={np.round(c,3)}")
np.save(f.replace(".npz", "_geom.npy"), np.array([(r[1], r[2]) for r in rows]))
regions = [r[3] for r in rows]
print("region counts:", {r: regions.count(r) for r in set(regions)})
print("contacts>=20 & pen<10mm:", sum(1 for r in rows if r[1] >= 20 and r[2] < 10), "/", K)

n = min(K, 6); v = mesh.sample(4000)
fig = plt.figure(figsize=(15, 5 * n / 2))
for i in range(n):
    for j, (el, az) in enumerate([(90, -90), (0, -90), (20, 30)]):
        ax = fig.add_subplot(n, 3, i * 3 + j + 1, projection="3d")
        ax.scatter(*v.T, s=0.3, c="gray"); ax.scatter(*pts[i].T, s=0.8, c="tab:blue")
        ax.view_init(el, az); ax.set_box_aspect((1, 1, 1))
        lim = np.r_[v.min(0), v.max(0)]; ctr = v.mean(0)
        for s, a in zip([ax.set_xlim, ax.set_ylim, ax.set_zlim], range(3)): s(ctr[a] - 0.15, ctr[a] + 0.15)
        ax.set_axis_off(); ax.set_title(f"grasp {i} ({rows[i][3]}, c={rows[i][1]})" if j == 0 else "", fontsize=9)
plt.tight_layout(); plt.savefig(png, dpi=80); print("png ->", png)
