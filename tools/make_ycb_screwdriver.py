"""YCB screwdrivers (043_phillips_screwdriver, 044_flat_screwdriver, google_16k scans) aligned for the torque tests: the scan
lies on the table along a diagonal; the long principal axis becomes mesh y, the handle on +y, the origin on the axis at the
handle / shaft junction (first slice from the shaft side whose radius exceeds 2x the shaft radius). Writes
assets/tools/<name>/<name>.obj and prints the handle box for tools/make_dexonomy_drill.py --handle_box and the centre of mass
(uniform density, the scan's open bottom closed by its convex hull for the volume only).
The torque of a screwdriver is about its own long axis (y) = torque_test.py --torque_axis y. YCB masses (Calli et al. 2015):
phillips 97.8 g, flat 98.4 g.
usage: python tools/make_ycb_screwdriver.py <ycb>/043_phillips_screwdriver/google_16k/textured.obj phillips_screwdriver
"""
import os, sys
import numpy as np, trimesh
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src, name = sys.argv[1], sys.argv[2]
m = trimesh.load(src, force="mesh"); v = m.vertices - m.vertices.mean(0)
w, U = np.linalg.eigh(np.cov(v.T)); U = U[:, ::-1]                           # columns: long, mid, short principal axes
B = np.stack([U[:, 1], U[:, 0], np.cross(U[:, 1], U[:, 0])])                  # rows: new x, y (long), z
p = v @ B.T
ys = np.linspace(p[:, 1].min(), p[:, 1].max(), 41); prof = []
for lo, hi in zip(ys[:-1], ys[1:]):
    s = p[(p[:, 1] >= lo) & (p[:, 1] < hi)]; c = s[:, [0, 2]].mean(0) if len(s) else np.zeros(2)
    prof.append(((lo + hi) / 2, np.percentile(np.linalg.norm(s[:, [0, 2]] - c, axis=1), 95) if len(s) > 20 else 0.0))
prof = np.array(prof)
if prof[: len(prof) // 2, 1].mean() > prof[len(prof) // 2:, 1].mean():       # handle (thick end) must be on +y
    p[:, 1] *= -1; p[:, 0] *= -1; prof = prof[::-1] * [-1, 1]
r_shaft = np.median(prof[: len(prof) // 3, 1]); j = int(np.argmax(prof[:, 1] > 2 * r_shaft)); y0 = prof[j, 0] - (ys[1] - ys[0]) / 2
axis_c = np.median(p[p[:, 1] > y0][:, [0, 2]], axis=0)
p -= [axis_c[0], y0, axis_c[1]]
out = trimesh.Trimesh(p, m.faces, process=False); os.makedirs(f"{R}/assets/tools/{name}", exist_ok=True)
out.export(f"{R}/assets/tools/{name}/{name}.obj")
hull = out.convex_hull; ymax = p[:, 1].max()
print(f"{name}: length {ymax - p[:, 1].min():.3f} m, handle y in [0, {ymax:.3f}], shaft radius {r_shaft * 1e3:.1f} mm, "
      f"handle radius (95th pct) max {prof[:, 1].max() * 1e3:.1f} mm; centre of mass (hull, uniform) {np.round(hull.center_mass, 4).tolist()}")
print(f"  --handle_box -1 0 -1 1 {ymax + 0.01:.3f} 1")
for yy, rr in prof: print(f"  y {yy - y0:+.3f}  r {rr * 1e3:5.1f} mm")
