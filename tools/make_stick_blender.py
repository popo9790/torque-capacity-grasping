"""Generate the mesh of a hand-held stick (immersion) blender -> assets/tools/stick_blender/stick_blender.obj

The shape is a body of revolution about the mesh y axis (meters), blade end at -y:
    y in [0, body_len]                 motor body with a rounded top: this is the handle. Its radius grows linearly
                                       from body_r_bottom (grip) to body_r_top
    y in [-neck_len, 0]                neck, tapers from body_r_bottom to shaft_r
    y in [-neck_len - shaft_len, ...]  shaft, a cylinder of radius shaft_r
    below the shaft                    bell-shaped blade guard, flares from shaft_r to bell_r over bell_len
The motor reaction torque acts about the shaft axis (mesh y), which is also the handle axis. A round handle can resist
it only with friction. configs/tools/stick_blender.yaml holds the annotation that matches the default dimensions.

Reference for the default dimensions: Braun MultiQuick 7 hand blenders. Retailer listings give 390 x 68 x 68 mm and
0.86 kg for the MQ7035X / MQ7045X, and about 396 mm high by 57 mm diameter for the MQ777. Used here: total length
0.39 m, blade guard diameter 68 mm, largest body diameter 57 mm. The listings do not give the grip diameter, the shaft
diameter or the length of each part: those values are estimates. The body seams are left out.

Buttons (sizes are estimates; the listings do not give them):
    top button    a low round button in the center of the top face (default). It is on the axis, so the handle stays
                  round and resists the torque only with friction. --top_button_h 0 removes it.
    front button  off by default. --front_button_h 0.003 adds a smooth raised pad on the +z side of the upper body.
                  It breaks the rotational symmetry, so a finger can lock against it: an easier variant whose result
                  depends on the estimated pad height.

No simulator needed: python tools/make_stick_blender.py   (needs numpy and trimesh, e.g. the dga env)
"""
import argparse
import os

import numpy as np
import trimesh

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(REPO, "assets", "tools", "stick_blender", "stick_blender.obj"))
ap.add_argument("--body_r_bottom", type=float, default=0.024, help="handle radius at the grip end [m] (estimate)")
ap.add_argument("--body_r_top", type=float, default=0.0285, help="handle radius at the top [m]")
ap.add_argument("--body_len", type=float, default=0.19, help="handle length [m] (estimate)")
ap.add_argument("--neck_len", type=float, default=0.03)
ap.add_argument("--shaft_r", type=float, default=0.012)
ap.add_argument("--shaft_len", type=float, default=0.13)
ap.add_argument("--bell_r", type=float, default=0.034)
ap.add_argument("--bell_len", type=float, default=0.04)
ap.add_argument("--front_button_h", type=float, default=0.0, help="height of the front button above the body [m]; 0 = no front button")
ap.add_argument("--front_button_y", type=float, default=0.13, help="center of the front button along the body [m]")
ap.add_argument("--front_button_len", type=float, default=0.04, help="size along the body axis [m]")
ap.add_argument("--front_button_w", type=float, default=0.02, help="size around the body [m]")
ap.add_argument("--top_button_h", type=float, default=0.003, help="height of the top button above the top face [m]")
ap.add_argument("--top_button_r", type=float, default=0.008, help="radius of the top button [m]")
ap.add_argument("--sections", type=int, default=96, help="segments around the axis")
ap.add_argument("--ring_step", type=float, default=0.0025, help="spacing of the rings along the axis [m]")
args = ap.parse_args()


def line(p, q):
    """Points from p to q (radius, height), q excluded, about one point per ring_step."""
    n = max(1, int(np.ceil(np.hypot(q[0] - p[0], q[1] - p[1]) / args.ring_step)))
    return [(p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n) for i in range(n)]


y_neck = -args.neck_len
y_shaft = y_neck - args.shaft_len
y_bell = y_shaft - args.bell_len
cap_r = args.body_r_top * 0.6  # radius of the rounded edge at the top of the body
y_cap = args.body_len - cap_r
prof = []
prof += line((0.0, y_bell), (args.bell_r, y_bell))                         # flat bottom of the guard (closed)
for t in np.linspace(0.0, np.pi / 2, 10, endpoint=False):                  # bell: quarter-sine flare, wide at the bottom
    prof.append((args.shaft_r + (args.bell_r - args.shaft_r) * np.cos(t), y_bell + args.bell_len * np.sin(t)))
prof += line((args.shaft_r, y_shaft), (args.shaft_r, y_neck))              # shaft
prof += line((args.shaft_r, y_neck), (args.body_r_bottom, 0.0))            # neck
prof += line((args.body_r_bottom, 0.0), (args.body_r_top, y_cap))          # body = handle (slight taper)
for t in np.linspace(0.0, np.pi / 2, 8, endpoint=False):                   # rounded top edge
    prof.append((args.body_r_top - cap_r + cap_r * np.cos(t), y_cap + cap_r * np.sin(t)))
prof += line((args.body_r_top - cap_r, args.body_len), (0.0, args.body_len))  # flat top
if args.top_button_h > 0:                                                  # round button in the center of the top face
    assert args.top_button_r + 0.002 < args.body_r_top - cap_r, "the top button must fit on the flat top"
    prof = [q for q in prof if not (q[1] == args.body_len and q[0] < args.top_button_r + 0.002)]
    prof += [(args.top_button_r + 0.002, args.body_len), (args.top_button_r, args.body_len + args.top_button_h)]
    prof.append((0.0, args.body_len + args.top_button_h))
else:
    prof.append((0.0, args.body_len))

mesh = trimesh.creation.revolve(np.array(prof), sections=args.sections)    # about z
mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # z -> y
mesh.merge_vertices()
if args.front_button_h > 0:  # push the surface out along the radius inside a smooth window (keeps the mesh closed)
    v = mesh.vertices.copy()
    rad = np.hypot(v[:, 0], v[:, 2])
    edge = 0.005  # width of the sloped rim of the pad [m]

    def plateau(d, half):  # 1 inside |d| < half - edge, smooth fall to 0 at |d| = half
        t = np.clip((half - np.abs(d)) / edge, 0.0, 1.0)
        return t * t * (3 - 2 * t)

    arc = np.arctan2(v[:, 0], v[:, 2]) * rad  # arc length from the +z direction
    on_side = (v[:, 1] > 0.0) & (v[:, 1] < y_cap) & (rad > 0.5 * args.body_r_bottom)
    bump = args.front_button_h * plateau(v[:, 1] - args.front_button_y, args.front_button_len / 2 + edge / 2) \
        * plateau(arc, args.front_button_w / 2 + edge / 2) * on_side
    scale = (rad + bump) / np.maximum(rad, 1e-9)
    v[:, 0] *= scale; v[:, 2] *= scale
    mesh.vertices = v
mesh.fix_normals()
assert mesh.is_watertight, "the revolved mesh must be closed"
os.makedirs(os.path.dirname(args.out), exist_ok=True)
mesh.export(args.out)
print(f"saved {args.out}: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces, volume {mesh.volume * 1e6:.0f} cm^3")
print(f"bounds [m]: {np.round(mesh.bounds, 4).tolist()}")
print(f"center of mass for a uniform density [m]: {np.round(mesh.center_mass, 4).tolist()}")
print(f"handle: y in [0, {args.body_len}], radius {args.body_r_bottom} to {args.body_r_top}; shaft: y in [{y_shaft:.3f}, {y_neck:.3f}]; "
      f"blade guard: y in [{y_bell:.3f}, {y_shaft:.3f}]")
