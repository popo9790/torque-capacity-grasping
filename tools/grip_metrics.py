"""Handle-grip geometry of DGA grasps on the drill (dga env).
Per grasp: web distance to the motor-housing underside, thumb/middle opposition across the handle axis,
thumb-tip distance to the handle. Usage: python tools/grip_metrics.py grasps/a.npz [grasps/b.npz ...]"""
import os, sys, numpy as np, torch, trimesh
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DGA_ROOT = os.environ.get("DGA_ROOT", os.path.join(HERE, "third_party", "DexGrasp-Anything"))
files = [os.path.abspath(f) for f in sys.argv[1:]]
sys.path.insert(0, DGA_ROOT); sys.path.insert(0, os.path.join(HERE, "dga")); os.chdir(DGA_ROOT)
from utils.handmodel import get_handmodel
from utils.rot6d import rot_to_orthod6d
from handle_guidance import handle_mask, underside_mask, HANDLE_CENTER, HANDLE_AXIS

mesh = trimesh.load(os.path.join(HERE, "assets/ycb/035_power_drill/google_16k/textured.obj"), force="mesh")
p, fi = trimesh.sample.sample_surface(mesh, 20000, seed=0)
P = torch.tensor(p, dtype=torch.float32, device="cuda")
H = P[handle_mask(p).cuda()]; U = P[underside_mask(p, mesh.face_normals[fi]).cuda()]
c = torch.tensor(HANDLE_CENTER, device="cuda"); a = torch.tensor(HANDLE_AXIS, device="cuda"); a = a / a.norm()


def origin(hm, n):
    o = hm.current_status[n].get_matrix()[:, :3, 3]
    return torch.bmm(o.unsqueeze(1), hm.global_rotation.transpose(1, 2)).squeeze(1) + hm.global_translation


for f in files:
    g = np.load(f); K = len(g["qpos"])
    hm = get_handmodel(batch_size=K, device="cuda")
    R = torch.tensor(g["hand_rot"], device="cuda", dtype=torch.float32)
    q = torch.cat([torch.tensor(g["hand_pos"], device="cuda").float(), rot_to_orthod6d(R).float(),
                   torch.tensor(g["qpos"], device="cuda").float()], -1)
    hm.update_kinematics(q=q)
    web = 0.5 * (origin(hm, "ffknuckle") + origin(hm, "thbase"))
    th, mf = origin(hm, "thtip"), origin(hm, "mftip")
    d_web = torch.cdist(web, U).min(-1).values * 100
    perp = lambda x: (x - c) - ((x - c) @ a).unsqueeze(-1) * a
    vt, vm = perp(th), perp(mf)
    ang = torch.rad2deg(torch.arccos(((vt * vm).sum(-1) / (vt.norm(dim=-1) * vm.norm(dim=-1))).clamp(-1, 1)))
    d_th = torch.cdist(th, H).min(-1).values * 100
    web_ok = d_web < 3.0; opp_ok = (ang > 110) & (d_th < 2.0)
    print(f"{os.path.basename(f):22s} K={K:3d} | web→underside median {d_web.median():4.1f} cm (<3cm: {int(web_ok.sum()):2d}) "
          f"| thumb–middle angle median {ang.median():5.1f}° | thumb→handle median {d_th.median():4.1f} cm "
          f"| opposed: {int(opp_ok.sum()):2d} | both: {int((web_ok & opp_ok).sum()):2d}")
    np.save(f.replace(".npz", "_grip.npy"), np.stack([d_web.cpu().numpy(), ang.cpu().numpy(), d_th.cpu().numpy()], 1))
